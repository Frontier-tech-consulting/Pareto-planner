"""Integration tests for the KV oracle's optional vendor connectors (Spec 13 §4, seam 4/6).

These assert two things: (1) a missing library degrades cleanly — no import-time failure — and
(2) the config translators emit the vendor's config surface from the oracle's arithmetic.
"""

from __future__ import annotations

import pytest

from paretoplanner.runtime import (
    LMCACHE_AVAILABLE,
    NIXL_AVAILABLE,
    KVBlockSpec,
    describe_integrations,
    kvbm_env,
    lmcache_chunk_tokens,
    lmcache_connector_config,
    lmcache_env,
    nixl_transport,
)

pytestmark = pytest.mark.unit

SPEC = KVBlockSpec(num_layers=32, num_kv_heads=8, head_dim=128, kv_bits=16, block_size=16)


def test_availability_flags_are_booleans_and_consistent():
    """The module imports with or without the vendor libs, and reports availability as bools."""
    report = describe_integrations()
    assert set(report) == {"lmcache", "nixl", "kvbm"}
    assert all(isinstance(v, bool) for v in report.values())
    assert report["lmcache"] == LMCACHE_AVAILABLE
    assert report["nixl"] == NIXL_AVAILABLE
    assert report["kvbm"] is True  # KVBM is env-configured; always representable


def test_lmcache_chunk_tokens_is_block_aligned():
    # Default 256 rounds up to a whole number of 16-token blocks -> 256.
    assert lmcache_chunk_tokens(SPEC) == 256
    # A smaller default than the block size floors at one block.
    assert lmcache_chunk_tokens(SPEC, default_chunk_tokens=8) == 16
    # A non-multiple default rounds up to the next block boundary (100 -> 112).
    assert lmcache_chunk_tokens(SPEC, default_chunk_tokens=100) == 112
    # Larger blocks still align.
    big = KVBlockSpec(num_layers=32, num_kv_heads=8, head_dim=128, block_size=32)
    assert lmcache_chunk_tokens(big, default_chunk_tokens=256) == 256


def test_lmcache_connector_config_shape():
    cfg = lmcache_connector_config(SPEC, l1_size_gb=5.0)
    assert cfg["kv_connector"] == "LMCacheConnectorV1"
    assert cfg["kv_role"] == "kv_both"
    assert cfg["kv_connector_extra_config"]["lmcache.chunk_size"] == 256
    assert cfg["kv_connector_extra_config"]["lmcache.max_local_cpu_size"] == pytest.approx(5.0)
    with pytest.raises(ValueError):
        lmcache_connector_config(SPEC, l1_size_gb=0.0)


def test_lmcache_env():
    env = lmcache_env(SPEC, l1_size_gb=5.0)
    assert env == {
        "LMCACHE_CHUNK_SIZE": "256",
        "LMCACHE_LOCAL_CPU": "True",
        "LMCACHE_MAX_LOCAL_CPU_SIZE": "5.0",
    }
    with pytest.raises(ValueError):
        lmcache_env(SPEC, l1_size_gb=0.0)


def test_kvbm_env_emits_sizes_and_block_override():
    env = kvbm_env(SPEC, host_gb=128.0, disk_gb=256.0, disk_dir="/mnt/kvbm")
    # 128 GB / 2097152 B = 61035 blocks (the block-count override wins in KVBM).
    assert env["DYN_KVBM_CPU_CACHE_OVERRIDE_NUM_BLOCKS"] == str(
        int(128.0 * 1e9 // SPEC.bytes_per_block)
    )
    assert env["DYN_KVBM_CPU_CACHE_GB"] == "128.0"
    assert env["DYN_KVBM_DISK_CACHE_GB"] == "256.0"
    assert env["DYN_KVBM_DISK_CACHE_DIR"] == "/mnt/kvbm"


def test_kvbm_env_rejects_churn_configurations():
    with pytest.raises(ValueError, match="recommended floor"):
        kvbm_env(SPEC, host_gb=50.0, disk_gb=256.0)
    with pytest.raises(ValueError, match="disk_gb"):
        kvbm_env(SPEC, host_gb=128.0, disk_gb=64.0)


def test_nixl_transport_feeds_the_break_even():
    transport = nixl_transport(25.0, fabric="rdma")
    assert transport.transfer_gbps == 25.0
    assert transport.fabric == "rdma"
    assert isinstance(transport.available, bool)
    with pytest.raises(ValueError):
        nixl_transport(0.0)
