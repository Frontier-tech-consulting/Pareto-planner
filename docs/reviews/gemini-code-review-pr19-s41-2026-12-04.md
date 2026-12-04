# Gemini code review

- **Generated:** 2026-12-04T16:37:01Z
- **Diff:** `/tmp/pr19.diff` (67,910 chars)
- **Transport:** `ai-studio` (region `global`)
- **Requested model:** `gemini-4-neon`
- **Model used:** `gemini-4-neon`
- **Thinking level:** `medium`
- **Prompt tokens (est.):** ~23,039
- **Usage:** `{"candidatesTokenCount": 3872, "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 3872}], "promptTokenCount": 25468, "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 25468}], "serviceTier": "standard", "thoughtsTokenCount": 10898, "totalTokenCount": 40238}`

---

### Strengths

- **Clean provenance-partitioning architecture** (`src/paretoplanner/planner/core.py:42-66, 294-364`): Separating `measured_frontier` and `modelled_frontier` in `PlanDossier` and enforcing `allow_modelled=False` inside `recommend()` rather than only in the CLI directly addresses the core risk of simulated points leaking into recommendations.
- **Justified schema improvement on `unscored`** (`src/paretoplanner/planner/core.py:56, 319-321`): Storing `unscored` as `list[str]` (record IDs) rather than `list[FrontierPoint]` as originally drafted is cleaner because unscored records lack a `quality` float and should not be given a synthetic score just to instantiate `FrontierPoint`.
- **Strong "presence is not performance" boundary in `probes.py`** (`src/paretoplanner/targets/probes.py:297-305`, `tests/test_probes.py:89-100`): `ProbeResult.evidence` is kept strictly separate from `DeviceInfo.status` (always `VENDOR_CLAIM`), `device_info_from_probe()` is the sole bridge, `probe_npu()` explicitly stays `UNVERIFIED` with `device=None` for remote `qai-hub` workbenches, and the structural test pinning `"EvidenceRecord" not in vars(probes_module)` is a good guardrail.
- **Fail-closed vendor mapping** (`src/paretoplanner/evidence/__init__.py:110`, `src/paretoplanner/simulate/engine.py:71-79`, `tests/test_probes.py:141-155`): Expanding `DeviceInfo.vendor` to cover `intel` and `generic`, raising `ValueError` on unknown vendors instead of silently relabelling them `"cpu"`, and asserting every preset in `TARGETS` is representable closes a real provenance bug.
- **Clean absolute-import refactor**: All 76 relative imports were converted cleanly while preserving existing lazy/deferred imports (`edge/__init__.py`, `evidence/__init__.py`, `planner/core.py`, `planner/cli.py`).

### Declined to judge

- Changing `recommend()`'s pre-existing `pool = feasible or frontier` fallback (`src/paretoplanner/planner/core.py:278`) to return `None` when constraints are unsatisfied — out of scope for S4.1, though the unreachable branch it creates in `build_plan_dossier()` is flagged below.
- Whether `probe_vulkan()` via `wgpu` should reject non-Vulkan adapters (e.g., Metal on macOS or DX12 on Windows) — platform-specific `wgpu` policy is not specified in the plan.
- Whether removing the legacy `"frontier"` key from the CLI JSON output (`src/paretoplanner/planner/cli.py:73-86`) needs a deprecation alias — the plan explicitly calls for replacing the single `frontier` with the partitioned lists.

### Issues

#### Critical (Must Fix)

1. **`probe_vulkan()` fabricates a `MEASURED` device when `wgpu` finds no adapter** (`src/paretoplanner/targets/probes.py:249-260`)
   - **What's wrong:** `wgpu.gpu.request_adapter_sync(power_preference="high-performance")` returns `None` when no suitable adapter exists; it does not raise. Because `adapter is None` is not checked, `info` becomes `None`, `name` defaults to `"vulkan-device"`, and `probe_vulkan()` returns `available=True`, `evidence=EvidenceStatus.MEASURED`, and a fabricated `DeviceInfo(vendor="generic", name="vulkan-device")`.
   - **Why it matters:** Directly violates the provenance-honesty invariant — the probe claims `MEASURED` presence of a device it never read.
   - **How to fix:** Immediately after `request_adapter_sync(...)`, add:
     ```python
     if adapter is None:
         return _unavailable(ISA.VULKAN, "wgpu", "no-device")
     ```

2. **`probe_cpu()` / `PROBES` reports `ISA.AVX` as `available=True` on ARM64 and `ISA.NEON` as `available=True` on x86_64** (`src/paretoplanner/targets/probes.py:226-239, 267-278`)
   - **What's wrong:** `PROBES` maps `ISA.AVX`, `ISA.NEON`, and `ISA.CPU` all to `probe_cpu()`, which unconditionally returns `available=True, evidence=EvidenceStatus.MEASURED` with `isa=ISA.NEON` on `arm64`/`aarch64` and `isa=ISA.AVX` on *every* other architecture (including RISC-V, PowerPC, etc.). Calling `probe_isa(ISA.AVX)` on an Apple Silicon Mac returns `available=True` (with `result.isa == ISA.NEON`), and `probe_all()[ISA.AVX].available` is `True`.
   - **Why it matters:** A caller checking whether AVX or NEON is present on the host gets a false positive with `MEASURED` confidence.
   - **How to fix:** Parameterize the CPU probe by requested ISA (e.g., `probe_cpu(expected_isa: ISA | None = None)` or thin wrappers for `ISA.AVX`, `ISA.NEON`, `ISA.CPU`). Only report `ISA.AVX` on `x86_64`/`amd64` (and ideally check CPU flags rather than assuming AVX on all x86), only report `ISA.NEON` on `arm64`/`aarch64`, and return `_unavailable(expected_isa, "platform", "arch-unsupported")` when the host architecture does not match.

3. **`probe-amd` extra installs `pyrsmi`, but `probe_rocm()` imports `amdsmi`** (`pyproject.toml:59`, `src/paretoplanner/targets/probes.py:122`)
   - **What's wrong:** `pyproject.toml` declares `probe-amd = ["pyrsmi>=0.1"]`, while `probe_rocm()` runs `import amdsmi`. `pyrsmi` is a separate package exposing `pyrsmi.rocml` and does not provide an `amdsmi` module.
   - **Why it matters:** Installing the documented `paretoplanner[probe-amd]` extra leaves `probe_rocm()` permanently returning `"not-installed"`.
   - **How to fix:** Either support `pyrsmi.rocml` as a fallback in `probe_rocm()` or align `pyproject.toml` with `amdsmi` (and document clearly if `amdsmi` must come from the ROCm system install rather than PyPI).

#### Important (Should Fix)

1. **`amdahl_ceiling()` never validates a stated cap; Rule 1 is a tautology tested with `tolerance=-1.0`** (`src/paretoplanner/planner/core.py:165-213`, `tests/test_planner_v01.py:129-137`)
   - **What's wrong:** `infinite_speedup_cap` is computed as `total / (total - c)` and `derived_cap` is computed as `1.0 / (1.0 - c / total)`. These are algebraically identical, so Rule 1 can never fail for any `tolerance >= 0`. There is no `stated_cap: float | None = None` parameter to validate a claimed cap (such as the ohlala document's 1.06× cap against an 11.2% share ⇒ 1.126× implied cap). To force Rule 1 to fire, `test_amdahl_cap_is_always_one_over_one_minus_share()` passes `tolerance=-1.0`, which doesn't test cap validation at all. Additionally, negative component times and `tolerance < 0` are not rejected.
   - **Why it matters:** Misses half of the required Amdahl validation (both the plan subtask and acceptance criterion explicitly require rejecting a stated cap that disagrees with `1/(1-f)` and testing the full ohlala 11.2% / 1.06× / 1.28× triple).
   - **How to fix:** Add `stated_cap: float | None = None` to `amdahl_ceiling()` (and `--amdahl-stated-cap` to CLI if appropriate), validate `tolerance >= 0` and all component times `>= 0`, assert `abs(stated_cap - derived_cap) <= tolerance * derived_cap` when `stated_cap` is provided with a clear arithmetic error message, and replace the `tolerance=-1.0` test with the real ohlala 11.2% / 1.06× contradiction.

2. **`probe_metal()` claims `MEASURED` Metal device presence without querying Metal** (`src/paretoplanner/targets/probes.py:188-205`)
   - **What's wrong:** `probe_metal()` only checks `platform.system() == "Darwin"` and `import mlx.core`, then reads the CPU brand string via `sysctl`. It never asks MLX whether a Metal device is actually available.
   - **Why it matters:** On an Intel Mac or a macOS VM without Metal GPU access, `import mlx.core` can succeed while Metal is unavailable, causing `probe_metal()` to report `available=True, evidence=MEASURED, vendor="apple"` with an Intel CPU name.
   - **How to fix:** Check `mlx.core.metal.is_available()` (returning `_unavailable(ISA.METAL, "mlx", "no-device")` when false), and read device name/memory from `mlx.core.metal.device_info()` where available.

3. **`build_plan_dossier()` admits `unverified`/`arch_ready` records into `modelled_frontier` and has an unreachable branch / blank reason** (`src/paretoplanner/planner/core.py:324, 333-351`)
   - **What's wrong:**
     - Line 324 uses `r.provenance is not EvidenceStatus.MEASURED`, which puts `UNVERIFIED` and `ARCH_READY` records into `modelled_frontier` where `allow_modelled=True` can recommend them. The plan specifies only `modelled` / `vendor_claim` enter `modelled_frontier`.
     - Line 347 (`elif dossier.measured_frontier: dossier.recommendation_reason = "no measured point satisfies the constraints"`) is dead code because `recommend()` falls back to `pool = feasible or frontier` (line 278) and never returns `None` for a non-empty measured frontier.
     - When both `measured_frontier` and `modelled_frontier` are empty, `dossier.recommendation_reason` remains `""`.
   - **Why it matters:** Unverified numbers should not silently become recommendable under `allow_modelled=True`, and callers inspecting `recommendation_reason` should get an accurate explanation when `recommendation is None`.
   - **How to fix:** Filter `modelled` explicitly to `{EvidenceStatus.MODELLED, EvidenceStatus.VENDOR_CLAIM}` (recording `UNVERIFIED`/`ARCH_READY` in `excluded` or a warning), remove or fix the dead `elif` branch, and set `recommendation_reason` when neither frontier has any points.

4. **`probe_oneapi()` hardcodes `vendor="intel"` and `probe_isa(ISA.SYCL)` returns `isa=ISA.ONEAPI`** (`src/paretoplanner/targets/probes.py:167-179, 271`)
   - **What's wrong:** `dpctl.get_devices()` can enumerate non-Intel OpenCL/CUDA/HIP devices or fall back to CPU devices when `gpus` is empty, yet `probe_oneapi()` unconditionally sets `vendor="intel"`. Also, `PROBES[ISA.SYCL]` calls `probe_oneapi()`, which hardcodes `isa=ISA.ONEAPI` in the returned `ProbeResult`.
   - **Why it matters:** A non-Intel GPU or host CPU enumerated via `dpctl` is mislabelled as `vendor="intel"` with `MEASURED` observation status.
   - **How to fix:** Inspect `getattr(chosen, "vendor", "")` (mapping known vendors and falling back to `"generic"`), and pass the requested `ISA` so `probe_isa(ISA.SYCL)` returns `result.isa == ISA.SYCL`.

5. **Incomplete test coverage for live probes** (`tests/test_probes.py`)
   - **What's wrong:** Only `probe_cuda`, `probe_npu`, `probe_cpu`, and the Linux gate of `probe_metal` are tested. `probe_rocm`, `probe_oneapi`, `probe_vulkan`, and the Darwin path of `probe_metal` have zero unit tests (neither live nor `no-device` nor `runtime-error` paths).
   - **Why it matters:** This gap directly allowed the `wgpu` `None`-adapter bug, `probe_cpu` cross-ISA bug, and `probe_metal` missing Metal check to go undetected.
   - **How to fix:** Add fake-module tests (matching the `_FakeNvml` pattern) for `probe_rocm`, `probe_oneapi`, `probe_vulkan` (including `request_adapter_sync` returning `None`), `probe_metal` (Darwin with/without Metal available), and `probe_isa(ISA.AVX)` / `probe_isa(ISA.NEON)` across mocked `arm64` and `x86_64` hosts.

#### Minor (Nice to Have)

1. **`FrontierPoint.provenance` fails open to `MEASURED`** (`src/paretoplanner/planner/core.py:36`): Defaulting `provenance: str = EvidenceStatus.MEASURED.value` means any caller that forgets to pass `provenance` silently creates a `measured` point. Default to `EvidenceStatus.UNVERIFIED.value` or make it a required field (and consider typing it as `EvidenceStatus` per the plan).
2. **`recommend()` comment contradicts its sort key** (`src/paretoplanner/planner/core.py:271, 282-290`): The docstring and comment say measured wins "on a tie / near-tie", but placing `p.provenance != EvidenceStatus.MEASURED.value` first in the tuple means *any* measured point strictly beats *any* modelled point regardless of quality/cost/latency. Strict priority is arguably safer for provenance honesty — update the docstring/comment to state that explicitly.
3. **`probe_cuda()` doesn't decode `bytes` driver version** (`src/paretoplanner/targets/probes.py:107`): Unlike `nvmlDeviceGetName()` on lines 92–93, `nvmlSystemGetDriverVersion()` is passed directly to `str(...)`, producing `"b'550.54.14'"` on NVML bindings that return `bytes`.
4. **Duplicated vendor vocabulary** (`src/paretoplanner/simulate/engine.py:71` vs `src/paretoplanner/evidence/__init__.py:110`): `_DEVICE_VENDORS` manually duplicates `DeviceInfo.vendor`'s `Literal[...]`. Deriving it via `typing.get_args(DeviceInfo.model_fields["vendor"].annotation)` avoids drift.
5. **Minor plan deviations**: `provenance_counts` omits zero-count keys rather than always emitting `measured`, `modelled`, `vendor_claim`, `unscored`; and `build_plan_dossier()`'s `config_diff` baseline (`src/paretoplanner/planner/core.py:358-362`) only searches `measured_frontier`, so `allow_modelled=True` picks always diff against `None`.

### Recommendations

- **Test every probe's `no-device` and `runtime-error` paths alongside the happy path:** The `_FakeNvml` injection pattern in `tests/test_probes.py` is clean and fast; extending it to all 7 probes will lock down the probe invariants across platforms.
- **Avoid negative-tolerance or impossible-input test tricks:** When a test requires an invalid input like `tolerance=-1.0` to trigger a validation branch, treat it as a signal that the branch is unreachable under valid inputs.

### Assessment

**Ready to merge?** No

**Reasoning:** The dossier partitioning, `recommend()` gate, and vendor fail-closed work are well-structured, but there are three concrete probe bugs (`probe_vulkan` fabricating a `MEASURED` device on `None` adapter, `probe_cpu` reporting `AVX`/`NEON` as available on mismatched architectures, and `probe-amd` installing `pyrsmi` while `probe_rocm` imports `amdsmi`) plus a missing stated-cap check in `amdahl_ceiling()` that directly affect the core provenance-honesty promises. Fix the Critical and Important issues above before merging.
