"""L1 runtime levers: KV tiering, grammar decoding, speculative decoding, quantisation pipelines.

This package is the planner's **runtime middle layer**. Spec 13 (slice S2) lands the KV-cache module
first: the memory-economics oracle that prices a configuration's KV footprint, concurrency, and
tiering break-even, plus the optional vendor connectors that act on the decision.
"""

from __future__ import annotations

from paretoplanner.runtime.integrations import (
    KVBM_AVAILABLE,
    LMCACHE_AVAILABLE,
    NIXL_AVAILABLE,
    NixlTransport,
    describe_integrations,
    kvbm_env,
    lmcache_chunk_tokens,
    lmcache_connector_config,
    lmcache_env,
    nixl_transport,
)
from paretoplanner.runtime.kv_cache import (
    USABLE_VRAM_FRACTION,
    HandoffBreakEven,
    KVBlockSpec,
    KVFeasibilityReason,
    KVPlan,
    Provenance,
    TierBreakEven,
    blocks_per_gpu,
    handoff_break_even,
    kv_footprint_gb,
    max_concurrent_sequences,
    plan_kv,
    tier_break_even,
)

__all__ = [
    "KVBM_AVAILABLE",
    "LMCACHE_AVAILABLE",
    "NIXL_AVAILABLE",
    "USABLE_VRAM_FRACTION",
    "HandoffBreakEven",
    "KVBlockSpec",
    "KVFeasibilityReason",
    "KVPlan",
    "NixlTransport",
    "Provenance",
    "TierBreakEven",
    "blocks_per_gpu",
    "describe_integrations",
    "handoff_break_even",
    "kv_footprint_gb",
    "kvbm_env",
    "lmcache_chunk_tokens",
    "lmcache_connector_config",
    "lmcache_env",
    "max_concurrent_sequences",
    "nixl_transport",
    "plan_kv",
    "tier_break_even",
]
