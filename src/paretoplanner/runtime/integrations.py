"""Optional vendor integrations for the KV oracle (Spec 13 §4, seam 4/6).

The oracle in :mod:`paretoplanner.runtime.kv_cache` is pure arithmetic. This module translates its
output into the **configuration surfaces of the KV-tiering / transport libraries** the ecosystem has
converged on, so a deployment can act on the planner's decision:

* **LMCache** — engine-independent KV cache daemon; vLLM/SGLang connectors. Our ``block_size`` and
  tier capacities map to its chunk size and CPU/disk sizes.
* **Dynamo KVBM** — the G1(GPU)→G2(host)→G3(SSD)→G4(object) block manager; configured through
  ``DYN_KVBM_*`` environment variables. Our arithmetic supplies the block-count overrides.
* **NIXL** — the point-to-point KV transport; supplies the ``transfer_gbps`` the break-even consumes.

**Graceful degradation (repository rule).** Every dependency here is optional. A missing library sets
its ``*_AVAILABLE`` flag to ``False`` and the config translators still work — they emit the vendor's
config surface from our arithmetic and never import the vendor at module load. This mirrors
``edge/`` (``QAI_HUB_AVAILABLE``) so a bare wheel installs and imports cleanly.

Config surfaces verified against vendor docs on 2026-12-05; the values are ``vendor_claim``.
"""

from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass
from typing import Any

from paretoplanner.runtime.kv_cache import KVBlockSpec

#: LMCache's default chunk granularity (tokens). Chunk size must be a multiple of the engine block size.
LMCACHE_DEFAULT_CHUNK_TOKENS = 256

#: KVBM's rule of thumb: a host cache smaller than the device cache makes KVBM churn (offload every
#: forward pass). The docs suggest >= 100 GB host and disk >= host.
KVBM_RECOMMENDED_HOST_GB = 100


def _available(module: str) -> bool:
    """Whether ``module`` can be imported, without importing it (no import-time side effects)."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


#: Optional integration availability, evaluated once at import (cheap ``find_spec`` probes).
LMCACHE_AVAILABLE: bool = _available("lmcache")
NIXL_AVAILABLE: bool = _available("nixl")
#: Dynamo KVBM is configured through env vars; there is no Python package to import, so it is always
#: representable. This flag is kept for symmetry with the other two.
KVBM_AVAILABLE: bool = True


def describe_integrations() -> dict[str, bool]:
    """Report which optional KV integrations are importable in this environment."""
    return {
        "lmcache": LMCACHE_AVAILABLE,
        "nixl": NIXL_AVAILABLE,
        "kvbm": KVBM_AVAILABLE,
    }


def lmcache_chunk_tokens(
    spec: KVBlockSpec,
    *,
    default_chunk_tokens: int = LMCACHE_DEFAULT_CHUNK_TOKENS,
) -> int:
    """LMCache chunk size (tokens), rounded up to a whole number of KV blocks.

    LMCache hashes page-aligned chunks, so a chunk that is not a multiple of the engine block size
    loses the trailing partial block on every reuse.
    """
    if default_chunk_tokens < spec.block_size:
        return spec.block_size
    return spec.block_size * math.ceil(default_chunk_tokens / spec.block_size)


def lmcache_connector_config(
    spec: KVBlockSpec,
    *,
    l1_size_gb: float,
    kv_role: str = "kv_both",
    connector: str = "LMCacheConnectorV1",
) -> dict[str, Any]:
    """The vLLM ``--kv-transfer-config`` payload that wires LMCache to the oracle's geometry.

    In-process mode (``LMCacheConnectorV1``). For the multi-process daemon use ``LMCacheMPConnector``
    with an ``lmcache.mp.host``/``lmcache.mp.port`` in ``kv_connector_extra_config``.
    """
    if l1_size_gb <= 0:
        raise ValueError(f"l1_size_gb must be > 0, got {l1_size_gb!r}")
    return {
        "kv_connector": connector,
        "kv_role": kv_role,
        "kv_connector_extra_config": {
            "lmcache.chunk_size": lmcache_chunk_tokens(spec),
            "lmcache.max_local_cpu_size": float(l1_size_gb),
        },
    }


def lmcache_env(spec: KVBlockSpec, *, l1_size_gb: float) -> dict[str, str]:
    """Environment variables for an LMCache deployment, derived from the oracle's geometry.

    Args:
        spec: The KV block geometry (sets ``LMCACHE_CHUNK_SIZE``).
        l1_size_gb: LMCache's local CPU (L1) cache size, in decimal GB.

    Returns:
        The ``LMCACHE_*`` environment variables for the deployment.

    Raises:
        ValueError: If ``l1_size_gb`` is not positive — a non-positive cache size is a config bug,
            not a valid request, so it fails closed rather than emitting a negative env var.
    """
    if l1_size_gb <= 0:
        raise ValueError(f"l1_size_gb must be > 0, got {l1_size_gb!r}")
    return {
        "LMCACHE_CHUNK_SIZE": str(lmcache_chunk_tokens(spec)),
        "LMCACHE_LOCAL_CPU": "True",
        "LMCACHE_MAX_LOCAL_CPU_SIZE": str(float(l1_size_gb)),
    }


def kvbm_env(
    spec: KVBlockSpec,
    *,
    host_gb: float,
    disk_gb: float,
    disk_dir: str | None = None,
    object_enabled: bool = False,
) -> dict[str, str]:
    """``DYN_KVBM_*`` environment for the Dynamo KV block manager, from the oracle's geometry.

    Emits both a size in GB and the equivalent block count (the block-count override wins in KVBM).
    Raises when the host tier is smaller than the recommended floor, because KVBM churns otherwise.
    """
    if host_gb < KVBM_RECOMMENDED_HOST_GB:
        raise ValueError(
            f"host_gb {host_gb} < KVBM recommended floor {KVBM_RECOMMENDED_HOST_GB} GB "
            "(a host cache smaller than the device cache makes KVBM churn)"
        )
    if disk_gb < host_gb:
        raise ValueError(f"disk_gb {disk_gb} < host_gb {host_gb} (KVBM: disk should be >= host)")
    host_blocks = math.floor(host_gb * 1e9 / spec.bytes_per_block)
    env = {
        "DYN_KVBM_CPU_CACHE_GB": str(float(host_gb)),
        "DYN_KVBM_CPU_CACHE_OVERRIDE_NUM_BLOCKS": str(host_blocks),
        "DYN_KVBM_DISK_CACHE_GB": str(float(disk_gb)),
    }
    if disk_dir is not None:
        env["DYN_KVBM_DISK_CACHE_DIR"] = disk_dir
    if object_enabled:
        env["DYN_KVBM_OBJECT_ENABLED"] = "1"
    return env


@dataclass(frozen=True)
class NixlTransport:
    """A NIXL point-to-point transport description for the break-even / handoff arithmetic."""

    transfer_gbps: float
    fabric: str
    available: bool = NIXL_AVAILABLE


def nixl_transport(transfer_gbps: float, *, fabric: str = "rdma") -> NixlTransport:
    """Describe a NIXL transport. ``transfer_gbps`` feeds :func:`tier_break_even` directly.

    This never imports NIXL — the transport's measured bandwidth arrives as a ``measured`` evidence
    row; here we only carry it. ``available`` reports whether the Python binding is importable.
    """
    if transfer_gbps <= 0:
        raise ValueError(f"transfer_gbps must be > 0, got {transfer_gbps!r}")
    return NixlTransport(transfer_gbps=transfer_gbps, fabric=fabric)


__all__ = [
    "KVBM_AVAILABLE",
    "KVBM_RECOMMENDED_HOST_GB",
    "LMCACHE_AVAILABLE",
    "LMCACHE_DEFAULT_CHUNK_TOKENS",
    "NIXL_AVAILABLE",
    "NixlTransport",
    "describe_integrations",
    "kvbm_env",
    "lmcache_chunk_tokens",
    "lmcache_connector_config",
    "lmcache_env",
    "nixl_transport",
]
