"""PagedAttention KV block sizing and memory-tier break-even (ticket S2.1, Spec 13).

This is the planner's **memory-economics oracle**: given a model architecture and a concrete memory
hierarchy, it converts an abstract configuration into the three quantities the simulator and planner
consume — how much KV fits (``blocks_per_gpu``), how many concurrent sequences that admits
(``max_concurrent_sequences``), and whether moving a tier's worth of KV across the hierarchy is cheaper
than recomputing it (``tier_break_even`` / ``handoff_break_even``).

The arithmetic is pure Python — no vendor SDK, no I/O, no allocation. It is the arithmetic the planner
*prices*, not a runtime (ticket #3, "Explicitly out of scope: implementing the offloader"). Vendor
connectors (LMCache, Dynamo KVBM, NIXL) are translated in :mod:`paretoplanner.runtime.integrations`.

Units live in the names (repository invariant): ``_bytes``, ``_gb``, ``_blocks``, ``_gbps``, ``_tok_s``,
``_ms``, ``_tokens``. Gigabytes are SI (``1 GB = 1e9 B``), matching ``simulate/roofline.py``.

Reference: Kwon et al., *Efficient Memory Management for LLM Serving with PagedAttention*, SOSP 2023
(arXiv:2309.06180) — block granularity, and swap-beats-recompute; see ``specs/13-runtime-middle-layer``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from paretoplanner.workload import ModelArchSpec

#: Fraction of accelerator memory usable for weights + KV cache. The remaining 10% covers
#: activations, CUDA/ROCm graph capture, and allocator fragmentation. This is the single source of
#: truth; ``simulate/roofline.py`` imports it so the two can never drift (Spec 13 §14, open Q3).
USABLE_VRAM_FRACTION = 0.90

#: A tier verdict. ``fits_in_vram`` / ``vram_oom`` come from :func:`blocks_per_gpu`; the rest from the
#: break-even functions. Every rejection is a *named* reason, never a bare ``None`` or a zero.
KVFeasibilityReason = Literal[
    "fits_in_vram",
    "vram_oom",
    "worth_spilling",
    "not_worth_spilling",
    "tier_smaller_than_one_block",
    "incompatible_kv_geometry",
]

#: Provenance tag, matching the repository trust lattice. The oracle is arithmetic, so its default is
#: ``modelled``; a ``measured`` tag is only ever attached by a caller passing a measured input.
Provenance = Literal["unverified", "arch_ready", "modelled", "vendor_claim", "measured"]

_BYTES_PER_GB = 1e9


def _ceil_div(numerator: int, denominator: int) -> int:
    """Integer ceiling division; ``denominator`` must be positive."""
    return -(-numerator // denominator)


@dataclass(frozen=True)
class KVBlockSpec:
    """PagedAttention KV block geometry.

    Mirrors the transformer numbers in :class:`~paretoplanner.workload.ModelArchSpec` but at *block*
    granularity, because a scheduler allocates blocks, not gigabytes. ``block_size`` is the
    PagedAttention page size in tokens; the paper's ablation puts the optimum at 8–16 (we default 16),
    and only *full* blocks are prefix-cacheable and movable between tiers.

    >>> spec = KVBlockSpec(num_layers=32, num_kv_heads=8, head_dim=128)
    >>> spec.kv_bytes_per_token
    131072
    >>> spec.bytes_per_block
    2097152
    """

    num_layers: int
    num_kv_heads: int
    head_dim: int
    kv_bits: int = 16
    block_size: int = 16

    def __post_init__(self) -> None:
        for name in ("num_layers", "num_kv_heads", "head_dim", "kv_bits", "block_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)!r}")
        if self.kv_bits % 8 != 0:
            raise ValueError(f"kv_bits must be a multiple of 8, got {self.kv_bits!r}")

    @classmethod
    def from_arch(cls, arch: ModelArchSpec, *, block_size: int = 16) -> KVBlockSpec:
        """Build from a :class:`ModelArchSpec` (the workload's declared architecture)."""
        return cls(
            num_layers=arch.num_layers,
            num_kv_heads=arch.num_kv_heads,
            head_dim=arch.head_dim,
            kv_bits=arch.kv_bits,
            block_size=block_size,
        )

    @property
    def kv_bytes_per_token(self) -> int:
        """Exact KV bytes per token across all layers (K + V): ``2 * L * H_kv * d_head * kv_bits/8``."""
        return int(2 * self.num_layers * self.num_kv_heads * self.head_dim * (self.kv_bits // 8))

    @property
    def bytes_per_block(self) -> int:
        """Exact bytes per full PagedAttention block: ``kv_bytes_per_token * block_size``."""
        return self.kv_bytes_per_token * self.block_size

    @property
    def gb_per_block(self) -> float:
        """Decimal gigabytes per block (``bytes_per_block / 1e9``)."""
        return self.bytes_per_block / _BYTES_PER_GB

    def blocks_for(self, seq_len: int) -> int:
        """Active (reserved) blocks a sequence of ``seq_len`` tokens occupies: ``ceil(seq_len/block)``."""
        if seq_len < 0:
            raise ValueError(f"seq_len must be >= 0, got {seq_len!r}")
        return _ceil_div(seq_len, self.block_size)

    def kv_geometry_matches(self, other: KVBlockSpec) -> bool:
        """Whether a KV block produced by ``other`` is *structurally* reusable here.

        Raw KV is not portable across architectures: a different ``num_layers``/``num_kv_heads``/
        ``head_dim`` makes the tensors incompatible, and a different ``kv_bits`` makes a reused block
        numerically invalid (the repository's block-reuse invariant). ``block_size`` may differ.
        """
        return (
            self.num_layers == other.num_layers
            and self.num_kv_heads == other.num_kv_heads
            and self.head_dim == other.head_dim
            and self.kv_bits == other.kv_bits
        )


@dataclass(frozen=True)
class TierBreakEven:
    """Verdict for moving one full KV block into a named memory tier.

    ``worth_spilling`` is ``True`` iff the tier holds at least one block **and**
    ``transfer_ms * safety_margin < prefill_saved_ms`` — i.e. the transfer is cheaper than recomputing
    the prefix. Every field carries its unit in the name.

    Attributes:
        tier_name: The tier being priced (for example ``"host-ram"`` or ``"nvme"``).
        tier_capacity_gb: Usable capacity of the tier, in decimal GB.
        tier_capacity_blocks: Whole KV blocks the tier can hold (``0`` = smaller than one block).
        transfer_gbps: Sustained link bandwidth into the tier, in GB/s.
        prefill_tok_s: Prefill rate used to price recompute, in tokens/s.
        transfer_ms_per_block: Time to move one block into the tier, in ms.
        prefill_saved_ms_per_block: Prefill time one reused block avoids, in ms.
        net_savings_ms_per_block: ``prefill_saved_ms_per_block - transfer_ms_per_block``.
        break_even_gbps: Minimum tier bandwidth for spill parity, in GB/s.
        safety_margin: Conservatism applied to the transfer time (``>= 1.0``).
        worth_spilling: ``True`` when the tier holds a block and the transfer beats recompute.
        reason: Named verdict — never a bare ``None`` or a misleading zero.
        provenance: Trust tier of the inputs that produced this verdict.
    """

    tier_name: str
    tier_capacity_gb: float
    tier_capacity_blocks: int
    transfer_gbps: float
    prefill_tok_s: float
    transfer_ms_per_block: float
    prefill_saved_ms_per_block: float
    net_savings_ms_per_block: float
    break_even_gbps: float
    safety_margin: float
    worth_spilling: bool
    reason: KVFeasibilityReason
    provenance: Provenance = "modelled"


@dataclass(frozen=True)
class HandoffBreakEven:
    """Verdict for handing the edge SLM's shared-prefix KV to the server reasoning model.

    Unlike :class:`TierBreakEven`, which prices **one block**, this prices a **whole prefix**: the
    edge sends the SLM's KV for the shared prefix over the WAN, and the server either reuses it
    (skipping prefill) or recomputes from raw tokens. Reuse is legal only when the two KV geometries
    and ``kv_bits`` match. ``worth_handoff`` is ``True`` iff reuse is legal **and**
    ``transfer_ms * safety_margin < server_prefill_saved_ms``.

    Attributes:
        prefix_tokens: Shared-prefix length whose KV would move, in tokens.
        handoff_state_gb: The KV payload that actually moves, in decimal GB (block-rounded).
        wan_transfer_gbps: WAN link bandwidth, in GB/s.
        transfer_ms: Time to move ``handoff_state_gb`` across the WAN, in ms.
        server_prefill_saved_ms: Server prefill time avoided by reuse, in ms.
        net_savings_ms: ``server_prefill_saved_ms - transfer_ms``; positive favours reuse.
        break_even_gbps: Minimum WAN bandwidth for reuse parity, in GB/s.
        safety_margin: Conservatism applied to the transfer time (``>= 1.0``).
        worth_handoff: ``True`` when reuse is legal and the transfer beats re-prefill.
        reason: ``worth_spilling`` / ``not_worth_spilling`` / ``incompatible_kv_geometry``.
        link_name: Human-readable link label, fixed at ``"wan-edge-to-server"``.
        provenance: Trust tier of the inputs that produced this verdict.
    """

    prefix_tokens: int
    handoff_state_gb: float
    wan_transfer_gbps: float
    transfer_ms: float
    server_prefill_saved_ms: float
    net_savings_ms: float
    break_even_gbps: float
    safety_margin: float
    worth_handoff: bool
    reason: KVFeasibilityReason
    link_name: str = "wan-edge-to-server"
    provenance: Provenance = "modelled"


@dataclass(frozen=True)
class KVPlan:
    """The oracle's answer for one (spec, target, workload) tuple.

    Attributes:
        spec: The block geometry the plan was computed for.
        blocks_per_gpu: KV blocks that fit in the usable VRAM budget.
        feasibility: ``fits_in_vram`` or ``vram_oom``.
        kv_footprint_gb: KV footprint for the workload, in decimal GB.
        max_concurrent_sequences: Sequences the budget admits at the workload's context length.
        tiers: One :class:`TierBreakEven` per priced tier (empty when no prefill rate was given).
        provenance: Trust tier forwarded to every tier verdict.
    """

    spec: KVBlockSpec
    blocks_per_gpu: int
    feasibility: KVFeasibilityReason
    kv_footprint_gb: float
    max_concurrent_sequences: int
    tiers: tuple[TierBreakEven, ...] = field(default_factory=tuple)
    provenance: Provenance = "modelled"


def kv_footprint_gb(
    spec: KVBlockSpec,
    seq_len: int,
    batch: int,
    *,
    paged_block_aligned: bool = True,
) -> float:
    """KV footprint in decimal GB for ``batch`` sequences of ``seq_len`` tokens.

    With ``paged_block_aligned=True`` (the default) the footprint is rounded up to whole blocks, which
    is what the allocator actually reserves. ``False`` gives the raw token footprint, for comparison.
    """
    if batch < 0:
        raise ValueError(f"batch must be >= 0, got {batch!r}")
    if seq_len < 0:
        raise ValueError(f"seq_len must be >= 0, got {seq_len!r}")
    if paged_block_aligned:
        return batch * spec.blocks_for(seq_len) * spec.gb_per_block
    return batch * seq_len * spec.kv_bytes_per_token / _BYTES_PER_GB


def blocks_per_gpu(
    spec: KVBlockSpec,
    vram_capacity_gb: float,
    weights_gb: float,
    *,
    usable_vram_fraction: float = USABLE_VRAM_FRACTION,
) -> tuple[int, KVFeasibilityReason]:
    """How many KV blocks fit in the GPU's usable memory after the weights.

    The budget is ``usable_vram_fraction * vram_capacity_gb - weights_gb``. When not even one block
    fits, the result is ``(0, "vram_oom")`` so the caller can name the failure instead of reading a
    zero as a real value.

    Args:
        spec: The KV block geometry.
        vram_capacity_gb: Total accelerator memory, in decimal GB.
        weights_gb: Memory the model weights occupy, in decimal GB.
        usable_vram_fraction: Share of ``vram_capacity_gb`` usable for weights + KV (default 0.90).

    Returns:
        ``(blocks, "fits_in_vram")`` on success, or ``(0, "vram_oom")`` when the weights leave no
        room for a block.

    Raises:
        ValueError: If ``usable_vram_fraction`` is outside ``(0, 1]``, ``vram_capacity_gb`` is not
            positive, or ``weights_gb`` is negative.

    Note:
        The hand-arithmetic check (24 GB card, 16 GB FP16 weights, 0.9 usable, 2 097 152 B/block) is
        2670 blocks.
    """
    if not 0.0 < usable_vram_fraction <= 1.0:
        raise ValueError(f"usable_vram_fraction must be in (0, 1], got {usable_vram_fraction!r}")
    if vram_capacity_gb <= 0:
        raise ValueError(f"vram_capacity_gb must be > 0, got {vram_capacity_gb!r}")
    if weights_gb < 0:
        raise ValueError(f"weights_gb must be >= 0, got {weights_gb!r}")
    budget_bytes = (usable_vram_fraction * vram_capacity_gb - weights_gb) * _BYTES_PER_GB
    if budget_bytes < spec.bytes_per_block:
        return 0, "vram_oom"
    return math.floor(budget_bytes / spec.bytes_per_block), "fits_in_vram"


def max_concurrent_sequences(
    available_vram_blocks: int,
    seq_len: int,
    *,
    block_size: int = 16,
) -> int:
    """How many sequences the KV budget admits at a given context length.

    Each running sequence reserves ``ceil(seq_len / block_size)`` blocks, including its final partial
    block, so the answer is ``available_vram_blocks // blocks_per_sequence``.

    Args:
        available_vram_blocks: Free KV blocks (for example from :func:`blocks_per_gpu`).
        seq_len: Context length per sequence, in tokens.
        block_size: PagedAttention block size, in tokens (default 16).

    Returns:
        The number of concurrent sequences; ``0`` when the budget or context is zero.

    Raises:
        ValueError: If ``available_vram_blocks`` or ``seq_len`` is negative, or ``block_size < 1``.
    """
    if available_vram_blocks < 0:
        raise ValueError(f"available_vram_blocks must be >= 0, got {available_vram_blocks!r}")
    if seq_len < 0:
        raise ValueError(f"seq_len must be >= 0, got {seq_len!r}")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size!r}")
    blocks_per_seq = _ceil_div(seq_len, block_size) if seq_len > 0 else 0
    if blocks_per_seq == 0:
        return 0
    return available_vram_blocks // blocks_per_seq


def tier_break_even(
    spec: KVBlockSpec,
    tier_name: str,
    tier_capacity_gb: float,
    transfer_gbps: float,
    prefill_tok_s: float,
    *,
    safety_margin: float = 1.0,
    provenance: Provenance = "modelled",
) -> TierBreakEven:
    """Price spilling one full KV block into ``tier_name``.

    Spilling is worth it iff the tier holds at least one block **and**
    ``transfer_ms * safety_margin < prefill_saved_ms`` — the transfer is cheaper than recomputing.

    Args:
        spec: The KV block geometry.
        tier_name: Label for the tier being priced (for example ``"host-ram"``).
        tier_capacity_gb: Usable tier capacity, in decimal GB.
        transfer_gbps: Sustained link bandwidth into the tier, in GB/s.
        prefill_tok_s: Prefill rate used to price recompute, in tokens/s.
        safety_margin: Conservatism on the transfer time, ``>= 1.0`` (default 1.0 = pure arithmetic;
            the modelled planning default is 1.15).
        provenance: Trust tier of the inputs (default ``"modelled"``).

    Returns:
        A :class:`TierBreakEven` whose ``reason`` is ``worth_spilling``, ``not_worth_spilling``, or
        ``tier_smaller_than_one_block``.

    Raises:
        ValueError: If ``transfer_gbps`` or ``prefill_tok_s`` is not positive, ``tier_capacity_gb`` is
            negative, or ``safety_margin < 1.0``.
    """
    if transfer_gbps <= 0:
        raise ValueError(f"transfer_gbps must be > 0, got {transfer_gbps!r}")
    if prefill_tok_s <= 0:
        raise ValueError(f"prefill_tok_s must be > 0, got {prefill_tok_s!r}")
    if tier_capacity_gb < 0:
        raise ValueError(f"tier_capacity_gb must be >= 0, got {tier_capacity_gb!r}")
    if safety_margin < 1.0:
        raise ValueError(f"safety_margin must be >= 1.0, got {safety_margin!r}")

    tier_capacity_blocks = math.floor(tier_capacity_gb * _BYTES_PER_GB / spec.bytes_per_block)
    transfer_ms = (spec.gb_per_block / transfer_gbps) * 1000.0
    prefill_saved_ms = (spec.block_size / prefill_tok_s) * 1000.0
    # transfer_gbps must exceed this for the move to pay: gb_per_block*1000*margin / prefill_saved_ms.
    break_even_gbps = spec.gb_per_block * 1000.0 * safety_margin / prefill_saved_ms

    if tier_capacity_blocks < 1:
        worth, reason = False, "tier_smaller_than_one_block"
    elif transfer_ms * safety_margin < prefill_saved_ms:
        worth, reason = True, "worth_spilling"
    else:
        worth, reason = False, "not_worth_spilling"

    return TierBreakEven(
        tier_name=tier_name,
        tier_capacity_gb=tier_capacity_gb,
        tier_capacity_blocks=tier_capacity_blocks,
        transfer_gbps=transfer_gbps,
        prefill_tok_s=prefill_tok_s,
        transfer_ms_per_block=transfer_ms,
        prefill_saved_ms_per_block=prefill_saved_ms,
        net_savings_ms_per_block=prefill_saved_ms - transfer_ms,
        break_even_gbps=break_even_gbps,
        safety_margin=safety_margin,
        worth_spilling=worth,
        reason=reason,
        provenance=provenance,
    )


def handoff_break_even(
    slm_spec: KVBlockSpec,
    reason_spec: KVBlockSpec,
    prefix_tokens: int,
    wan_transfer_gbps: float,
    server_prefill_tok_s: float,
    *,
    safety_margin: float = 1.0,
    provenance: Provenance = "modelled",
) -> HandoffBreakEven:
    """Price handing the edge SLM's shared-prefix KV to the server reasoning model (Spec 13 §2a).

    This is the delegation decision: the edge device is just another memory tier, and the WAN is the
    link between them. The priced quantity is the **whole shared prefix**, not one block — the edge
    sends the SLM's KV for that prefix, and the server either reuses it (skipping prefill) or
    recomputes from raw tokens.

    Reuse is **legal only when the two KV geometries and ``kv_bits`` match** (the repository's
    block-reuse invariant); otherwise the reason is ``incompatible_kv_geometry`` and the server must
    re-prefill. When reuse is legal it pays iff
    ``transfer_ms * safety_margin < server_prefill_saved_ms``.

    Args:
        slm_spec: KV geometry of the edge SLM that produced the prefix.
        reason_spec: KV geometry of the server reasoning model that would reuse it.
        prefix_tokens: Length of the shared prefix whose KV would move, in tokens.
        wan_transfer_gbps: WAN link bandwidth between edge and server, in GB/s.
        server_prefill_tok_s: Server prefill rate used to price recompute, in tokens/s.
        safety_margin: Conservatism on the transfer time, ``>= 1.0`` (default 1.0 = pure arithmetic).
        provenance: Trust tier of the inputs (default ``"modelled"``).

    Returns:
        A :class:`HandoffBreakEven` whose ``reason`` is ``worth_spilling``,
        ``not_worth_spilling``, or ``incompatible_kv_geometry``.

    Raises:
        ValueError: If ``prefix_tokens`` is negative, ``wan_transfer_gbps`` or
            ``server_prefill_tok_s`` is not positive, or ``safety_margin < 1.0``.
    """
    if prefix_tokens < 0:
        raise ValueError(f"prefix_tokens must be >= 0, got {prefix_tokens!r}")
    if wan_transfer_gbps <= 0:
        raise ValueError(f"wan_transfer_gbps must be > 0, got {wan_transfer_gbps!r}")
    if server_prefill_tok_s <= 0:
        raise ValueError(f"server_prefill_tok_s must be > 0, got {server_prefill_tok_s!r}")
    if safety_margin < 1.0:
        raise ValueError(f"safety_margin must be >= 1.0, got {safety_margin!r}")

    # The moved payload is the SLM's KV for the shared prefix, rounded up to whole blocks.
    handoff_blocks = slm_spec.blocks_for(prefix_tokens)
    handoff_state_gb = handoff_blocks * slm_spec.gb_per_block
    transfer_ms = (handoff_state_gb / wan_transfer_gbps) * 1000.0
    server_prefill_saved_ms = prefix_tokens / server_prefill_tok_s * 1000.0
    break_even_gbps = (
        handoff_state_gb * 1000.0 * safety_margin / server_prefill_saved_ms
        if server_prefill_saved_ms > 0
        else 0.0
    )

    if not slm_spec.kv_geometry_matches(reason_spec):
        worth, reason = False, "incompatible_kv_geometry"
    elif transfer_ms * safety_margin < server_prefill_saved_ms:
        worth, reason = True, "worth_spilling"
    else:
        worth, reason = False, "not_worth_spilling"

    return HandoffBreakEven(
        prefix_tokens=prefix_tokens,
        handoff_state_gb=handoff_state_gb,
        wan_transfer_gbps=wan_transfer_gbps,
        transfer_ms=transfer_ms,
        server_prefill_saved_ms=server_prefill_saved_ms,
        net_savings_ms=server_prefill_saved_ms - transfer_ms,
        break_even_gbps=break_even_gbps,
        safety_margin=safety_margin,
        worth_handoff=worth,
        reason=reason,
        provenance=provenance,
    )


def plan_kv(
    spec: KVBlockSpec,
    *,
    vram_capacity_gb: float,
    weights_gb: float,
    seq_len: int,
    batch: int = 1,
    tiers: tuple[tuple[str, float, float], ...] = (),
    prefill_tok_s: float | None = None,
    usable_vram_fraction: float = USABLE_VRAM_FRACTION,
    safety_margin: float = 1.0,
    provenance: Provenance = "modelled",
) -> KVPlan:
    """Assemble the full oracle answer for one configuration.

    This is the single call the simulator and planner make: it fits the blocks, computes the KV
    footprint and the concurrency ceiling, and (when a prefill rate is given) prices every tier.

    Args:
        spec: The KV block geometry.
        vram_capacity_gb: Total accelerator memory, in decimal GB.
        weights_gb: Memory the model weights occupy, in decimal GB.
        seq_len: Context length per sequence, in tokens.
        batch: Number of sequences in the workload (default 1).
        tiers: Priced tiers as ``(name, capacity_gb, transfer_gbps)`` tuples (default none).
        prefill_tok_s: Prefill rate for pricing recompute, in tokens/s. When ``None``, tiers are left
            unpriced and ``KVPlan.tiers`` is empty.
        usable_vram_fraction: Share of VRAM usable for weights + KV (default 0.90).
        safety_margin: Conservatism on transfer times, ``>= 1.0`` (default 1.0).
        provenance: Trust tier forwarded to every tier verdict (default ``"modelled"``).

    Returns:
        A :class:`KVPlan` with the blocks, footprint, concurrency ceiling, and per-tier verdicts.
    """
    blocks, feasibility = blocks_per_gpu(
        spec,
        vram_capacity_gb,
        weights_gb,
        usable_vram_fraction=usable_vram_fraction,
    )
    verdicts: list[TierBreakEven] = []
    if prefill_tok_s is not None:
        verdicts = [
            tier_break_even(
                spec,
                name,
                capacity_gb,
                transfer_gbps,
                prefill_tok_s,
                safety_margin=safety_margin,
                provenance=provenance,
            )
            for name, capacity_gb, transfer_gbps in tiers
        ]
    return KVPlan(
        spec=spec,
        blocks_per_gpu=blocks,
        feasibility=feasibility,
        kv_footprint_gb=kv_footprint_gb(spec, seq_len, batch),
        max_concurrent_sequences=max_concurrent_sequences(
            blocks, seq_len, block_size=spec.block_size
        ),
        tiers=tuple(verdicts),
        provenance=provenance,
    )


__all__ = [
    "USABLE_VRAM_FRACTION",
    "HandoffBreakEven",
    "KVBlockSpec",
    "KVFeasibilityReason",
    "KVPlan",
    "Provenance",
    "TierBreakEven",
    "blocks_per_gpu",
    "handoff_break_even",
    "kv_footprint_gb",
    "max_concurrent_sequences",
    "plan_kv",
    "tier_break_even",
]
