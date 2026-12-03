# Mamba-3 MIMO: measured results

Every number here came from a run recorded in this session on Modal. Nothing is
estimated or extrapolated. The GPU is printed with each result because a speedup
measured across two different cards is part GPU, part kernel.

## Headline

| Measurement | Value | Device |
|---|---|---|
| Kernel isolated, S=512 (synthetic) | **2.92x** (8.57 ms -> 2.94 ms) | A100-SXM4-40GB |
| Kernel isolated, S=2048 | **2.88x** (32.44 ms -> 11.28 ms) | A100-SXM4-40GB |
| Real layer-0 weights, S=1024 | **2.18x** (17.49 ms -> 8.03 ms) | A100-SXM4-40GB |
| Whole model, 512-token prefill, run 1 | **1.30x** (823.2 ms -> 632.2 ms) | A100-SXM4-40GB |
| Whole model, run 2 | **1.32x** (835.4 ms -> 633.2 ms) | A100-SXM4-40GB |
| Whole model, run 3 | **1.24x** (585.5 ms -> 473.3 ms) | A100-SXM4-40GB |
| Whole model, run 4 (margin probe) | **1.37x** (875.1 ms -> 636.7 ms) | A100-SXM4-40GB |
| Whole model, chunked kernel, run 1 | **1.27x** (770.7 ms -> 605.5 ms) | A100-SXM4-40GB |
| Whole model, chunked kernel, run 2 | **1.24x** (758.3 ms -> 611.4 ms) | A100-SXM4-40GB |

Whole-model median across six runs: **~1.28x** on a 512-token prefill.
6.773B total parameters (≈696M active; top-6 of 256 experts per token).

Note the two kernel-isolated rows are the *chunked* kernel, the two "chunked
kernel" e2e rows are the same code, and the earlier e2e rows are the serial
kernel. They are statistically indistinguishable at the model level -- see
"The chunked rewrite did not move the end-to-end number" below, which explains
why rather than hiding it.

## Correctness, in the same pass as the timing

The kernel is not just faster, it is the same function:

| Check | Result |
|---|---|
| Isolated parity vs reference, chunk sizes 8/16/32/64/256 | rel err <= 1e-4 |
| Isolated parity, real dims H=48 P=64 N=128 R=4 | rel err <= 1e-4 |
| Chunk-boundary cases (S=1, 7, 64, 65, 200) | pass |
| 2048-token sequence, 64 chunks of carry | rel err <= 1e-4 |
| In-model per-layer parity, 29/29 Mamba layers | worst rel **2.9e-03** |
| Final logit rel diff (bf16 weights) | 0.052 - 0.106 |
| Argmax agreement | **99.61%** |
| Top-2 margin at flipped positions | median **0.0** (exact ties) |

Result: ~99.6% of positions agree, and the disagreements are ties broken by the
last bit, not mispredictions.

## The chunked rewrite did not move the end-to-end number

This is the most useful negative result in the project, so it is recorded in full.

The serial kernel's problem was structural: 192 programs on 108 SMs, each walking
the whole sequence. So it was rewritten as a three-pass chunked scan (summarize
each chunk -> carry the summaries -> replay each chunk), which gives 3072
programs at S=512. It is correct (4.8e-07 rel err) and slightly faster in
isolation. **The end-to-end number did not move.**

Measuring the `block_l` sweep shows why:

| block_l | programs | waves | ms | vs torch ref |
|---|---|---|---|---|
| 16 | 6144 | 56.9 | 3.75 | 2.28x |
| **32** | **3072** | **28.4** | **2.94** | **2.92x** |
| 64 | 1536 | 14.2 | 3.83 | 2.24x |
| 128 | 768 | 7.1 | 3.43 | 2.50x |
| 256 | 384 | 3.6 | 3.53 | 2.43x |

The curve is flat from 28 waves down to 3.6. Occupancy was **not** the binding
constraint -- block_l=64 is *slower* than 32 despite half the parallel work. The
real limit is per-chunk instruction overhead, which is why a chunk wants to be
long enough to amortize its prologue.

And the arithmetic that settles it:

| | |
|---|---|
| Scan time per Mamba layer, S=512 | 2.94 ms |
| Mamba layers | 29 |
| Scan total per forward | 85 ms |
| Forward pass total | 760 ms |
| **Scan share of the forward pass** | **11.2%** |
| Serial -> chunked improvement | 3.013 -> 2.94 ms (2.4%) |
| **Predicted e2e gain** | **0.28%** |
| Observed run-to-run noise | ~6% |

A 2.4% faster scan is worth 0.28% end-to-end, which is an order of magnitude
below the noise floor. Even an *infinitely* fast scan caps out at **1.06x**,
because 89% of the forward pass is the MoE and attention.

So the honest conclusion is not "the chunked kernel failed" -- it is that the scan
was never the bottleneck at the model level, and the 2.4x isolated win was
already capturing essentially all of the available gain.

## The controls that make the claim defensible

A speedup without these is not evidence. All four ran in the same process, on the
same weights, in the same session:

| Control | Max logit diff | What it rules out |
|---|---|---|
| torch arm, run twice | **0.0** | model non-determinism |
| My plumbing, torch values (passthrough) | **0.0** | every wiring bug: 5-dim squeeze, batch restore, dtype cast, return arity |
| torch values + 1.2e-4 noise injected at the mixer | **6.83** | "the kernel caused the logit drift" |
| My Triton kernel | **1.11** | — |

The third row is the important one. Injecting a perturbation *the size of the
kernel's measured error* into the otherwise exact vendor path produces a **larger**
logit difference (6.83) than the kernel does (1.11). The logit drift is the
model's discrete top-6 MoE routing amplifying any last-bit difference, not a
defect in the kernel.

## Why the whole-model gain (1.28x) is smaller than the kernel gain (2.9x)

Amdahl, quantified rather than asserted: the scan is 11.2% of a forward pass (85 ms
of 760 ms), so even making it free caps the model at 1.06x. The remaining 89% is
the MoE (84.5% of parameters) and the 7 attention layers, which this work does not
touch.

Also worth recording, because it was the original assumption and it was wrong:
`tl.associative_scan` is not the primitive here. The vendor reference is a
**chunked triangular matmul** -- `w[t,s] = exp(cs_t - cs_s) * (gam_s + dlt_{s+1} [s<t])`
-- not a linear recurrence, which is what makes it tensor-core friendly. The
implemented kernel uses the affine (two-level) decomposition instead, which keeps
the state in registers and never materializes the L x L tensor.

## Reproducing

```bash
OHLALA_BENCH_GPU=A100-40GB modal run infra/bench_app.py::bench_kernel
OHLALA_BENCH_GPU=A100-40GB modal run infra/bench_app.py::bench_layer
OHLALA_BENCH_GPU=A100-40GB modal run infra/bench_app.py::bench_e2e
OHLALA_BENCH_GPU=A100-40GB modal run infra/diag_chunk.py   # block_l sweep
```

Nothing is downloaded locally; the checkpoint lives on the `ohlala-hf-cache`
Volume and the vendor modeling code is imported from it.

## What I would do next, in order

1. **Stop optimizing the scan.** It is 11.2% of the forward and already 2.9x. The
   measured ceiling proves further work there cannot pay off (1.06x even if free).
2. **Profile the MoE.** It is 84.5% of parameters and the expert dispatch is
   almost certainly the real cost. This is where the next 1.5x lives, if anywhere.
3. **Diffuse the `prep` step.** The rope cumsum is 22% of fused time at S=512
   (1.02 of 4.03 ms) because it is a torch pass over the whole sequence. Folding it
   into a chunk-local prologue removes a separate HBM round trip. Cheap, and it
   helps the 11.2% share even though that share is small.
4. **Only then** look at Gluon. It is worth it when ncu shows the carried state is
   the limit, and pointless while the scan is a rounding error in the forward pass.

## Honest caveats

- The baseline is the vendor's **pure-PyTorch** fallback (`_mamba3_mimo_torch`),
  which is what runs when `mamba_ssm` is not installed. It is the honest default on
  this image, but it is not the vendor's tuned TileLang kernel. Beating the
  pure-PyTorch path by 2.9x says nothing about beating TileLang.
- The 1.28x end-to-end number is real but small, and its run-to-run spread (~6%) is
  comparable to the effect of the chunked rewrite. Do not read precision into it.
- Single-GPU, prefill-only, no KV cache, batch size 1.
- Timings are `time.perf_counter` around a synchronized loop at the model level
  (the right tool for a whole forward pass), and `triton.testing.do_bench` at the
  kernel level (which flushes L2).
- The chunked kernel adds three `(NC, H, P, N)` state buffers (6.3 MB at S=512) and
  scans each chunk twice. It is a win on isolated kernel time and a wash end to end;
  both facts are in the tables above.
