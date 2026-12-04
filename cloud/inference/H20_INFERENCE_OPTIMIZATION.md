# H20 Inference Acceleration

On an NVIDIA H20 the π0.5 HTTP policy service runs its sampler through a GPU-specific path in `policy/umi_inference/`. The path removes the work that the eager sampler repeats and keeps every rounding point of the eager implementation. Its outputs differ from the eager sampler only by floating-point accumulation order.

On the recorded real observation, with ten candidate actions, the model call falls from 581.6 ms to 84.8 ms p50 (6.85×) and the HTTP round trip from 599.3 ms to 98.4 ms (6.09×). The path is selected automatically on an H20. `H20_OPT=off` restores the eager sampler, and configurations the path does not support fall back to the eager sampler at startup.

## What the eager sampler repeats

The service expands one observation into ten noise candidates and runs the whole network as a batch of ten, although most of that work does not depend on the candidate:

- **The prefix is identical for all ten candidates.** The 18 Gemma-2B prefix layers take 63% of GPU time at batch 10 (352 ms of 556 ms) and compute the same rows ten times.
- **364 of the 968 prefix tokens are masked.** The serving configuration masks the base camera (256 tokens), and the prompt is padded to 200 tokens of which 92 are valid at the measured state. Masked keys receive exactly zero softmax weight and their query outputs are never read.
- **Only the two wrist images affect the output.** SigLIP runs 30 image tensors (three roles for ten candidates, 12% of GPU time, 65 ms), although the ten copies of each wrist image are identical and the base-camera tensors are masked.

The denoise loop (25% of GPU time, 137 ms) is not duplicated in the same way, but it recreates masks and materializes expanded K/V copies on every step.

## How the accelerated path works

- **Prefix reuse.** The prefix runs once per request at batch 1 over the trimmed tokens. Its K/V is written once into per-candidate K/V buffers with a broadcast copy, so the ten candidates read the same values for the whole denoise loop. The last prefix layer computes only K/V; its attention output and MLP are skipped.
- **Masked tokens dropped.** Base-camera tokens and prompt padding are not computed. Valid tokens keep their position ids, so RoPE and the softmax values are unchanged; only GEMM row counts and the attention reduction length change. At the measured state the prefix shrinks from 968 to 604 tokens (512 image tokens plus 92 prompt tokens).
- **Packed SigLIP.** The left and right wrist images are each repeated four times and processed in one batch-8 call. A batch of at least 8 selects the same cuDNN and cuBLAS kernels as the eager batch-10 call, so the image embeddings are bit-identical to the eager path. Fewer copies are faster, but one to three copies per camera (SigLIP batch 2–6) select different kernels and raise the worst error to 1.2e-2; four copies (batch 8) match the eager kernel selection and cost about 12 ms more, so the path keeps the packed form.
- **Precomputed step constants.** The time-conditioning MLP output, the adaRMS modulations (1 + scale, shift, gate) of every expert norm and the suffix RoPE cos/sin are computed once with the eager op sequence and reused across the ten Euler steps.
- **Fused projections.** q, k and v are concatenated into one GEMM per layer, and so are gate and up. The concatenated weights hold the same values; only the GEMM shape changes.
- **Triton kernels.** RoPE with the K/V write, GeGLU, residual add with RMSNorm/adaRMS, and multi-query attention run as Triton kernels in `umi_h20_triton.py`. All are launched with `enable_fp_fusion=False`, so no `a * b + c` is contracted into an FMA and every operator rounds where the eager implementation rounds. The attention kernel makes three passes over the keys so that scores, scaled scores and normalized probabilities are each rounded to bf16 as in the eager attention. A single-pass flash kernel is faster (43.5 µs versus 92 µs) but rounds unnormalized exponentials instead, so the path does not use it.
- **One CUDA graph per prompt length.** The trimmed prefix is 512 + n_lang tokens, and n_lang depends on the discretized state in the prompt. The runner captures one graph per prompt length — 42 lengths for the fixed prompt (55–95 plus the no-state length) — at startup, which takes 22–30 s and about 1 GiB of device memory. Each request then replays one graph covering image normalization, SigLIP, the prefix and the ten Euler steps.
- **Batched output decode.** The per-sample Python loop that decodes actions to body-frame poses and quaternions is replaced by batched NumPy (`decode_chunks_vectorized`), bit-identical to the loop, 11.2 ms → 1.7 ms. This applies to both paths and is disabled with `VEC_DECODE=0`.

With these changes the GPU work per request is dominated by GEMMs. In the profile before the attention change, a request took about 74 ms of GPU time: denoise GEMMs 26.2 ms (about 110 TFLOP/s, 80% of the measured 137.8 TFLOP/s bf16 peak), prefix GEMMs about 16 ms (about 94% of peak), SigLIP about 14 ms, attention about 12 ms and fused element-wise kernels about 3 ms. The shipped two-pass attention costs about 9.5 ms more than the single-pass kernel in that profile (92 versus 45 µs per call over 197 calls), so the shipped path does about 83 ms of GPU work per request.

## Numerical contract

The path keeps every rounding point of the eager implementation. The remaining differences are summation order only: the order in which Triton reduces a row, the accumulation order of the dot products, the reduction length of the trimmed attention, and the implementation of `exp` and division. No intermediate is held in higher precision than eager and no rounding step is skipped; the attention kernel matches eager bit for bit on 99.96% of elements.

Acceptance compares the accelerated output with the baseline on the same inputs, against the spread the baseline itself produces when only its kernel selection changes (batch 1 versus batch 10). Each input is evaluated with two noise seeds. The four inputs are the real observation and three randomised observations (images, poses and gripper values) that change the prompt length. Errors are computed on the 20 real action dimensions.

| Input | Seed | rel L2 | Baseline spread | max abs | Baseline spread |
| --- | --- | --- | --- | --- | --- |
| real | 0 | 1.74e-3 | 1.91e-3 | 0.0117 | 0.0059 |
| real | 1 | 1.81e-3 | 1.93e-3 | 0.0126 | 0.0065 |
| rand0 | 0 | 2.28e-3 | 3.95e-3 | 0.0117 | 0.0135 |
| rand0 | 1 | 2.14e-3 | 3.71e-3 | 0.0097 | 0.0130 |
| rand1 | 0 | 6.04e-3 | 1.91e-2 | 0.0921 | 0.3461 |
| rand1 | 1 | 4.55e-3 | 1.72e-2 | 0.0514 | 0.1795 |
| rand2 | 0 | 3.63e-3 | 7.89e-3 | 0.0119 | 0.0317 |
| rand2 | 1 | 3.73e-3 | 8.39e-3 | 0.0132 | 0.0282 |

In all eight cases the relative L2 error is below that input's own baseline spread. On the real observation the largest absolute difference (0.0126) is about twice that input's absolute B1-versus-B10 spread (0.0065), while its relative L2 stays below.

The committed runner was also compared bit for bit against the development implementation of the same algorithm on the same four inputs and two seeds: 8/8 outputs identical, so the table applies to the committed code.

After decoding, the largest difference is on the gripper dimensions, whose norm-stats span (117.98) is much wider than the pose dimensions (0.24–1.34):

| Quantity | Accelerated | Baseline spread |
| --- | --- | --- |
| xyz (m) | 2.7e-4 – 3.8e-4 | 2.9e-4 – 5.8e-4 |
| quaternion components | 1e-5 – 1.2e-3 | 1e-5 – 1.1e-3 |
| left gripper (mm) | 0.268 | 0.354 |
| right gripper (mm) | 0.202 | 0.202 |

## Enabling and disabling

Two environment variables control the path:

| Variable | Value | Effect |
| --- | --- | --- |
| `H20_OPT` | unset or `approx` (case-insensitive) | Accelerated path on an H20 |
| `H20_OPT` | `off`, `0`, `none` or empty (case-insensitive) | Eager sampler |
| `H20_OPT` | any other value | The service exits with an error |
| `VEC_DECODE` | `0` | Per-sample output decode on both paths |

At startup the path is used only when all of the following hold; otherwise the service logs a message and uses the eager sampler:

- The device name matches `H20` as a whole word, so H200 and GH200 do not match.
- `umi_h20_sampler` and Triton import successfully.
- The training config provides both wrist cameras and no real base camera.
- The denoise steps are 10 and RTC action conditioning is off.
- `N_SAMPLES` is 10.

Each request is checked again: if the image masks are not (base false, both wrists true), that request uses the eager sampler. The batched decode additionally requires the default output chain `Unnormalize` → `UmiOutputs` with rot6d rotation; otherwise the per-sample decode is used.

## Measured results

Measurements use one H20 (78 SMs, 1980 MHz) with Torch 2.7.1+cu126, Triton 3.3.1, cuBLAS 12.6.4, cuDNN 9.5.1 and driver 535.183.06, on `pi05_umi_dual_stack-umi_2000epi_v1_noig` (epoch 10) with 10 candidates, a 50-step horizon, 10 denoise steps and RTC off. Each row is the mean of two runs; each run uses a fresh service process, starts on an idle GPU, and replays the real observation 30 times. `model` is measured around the sampler call; `total` adds input transforms and decoding.

| Sampler | model p50 | model p95 | total p50 | HTTP p50 | model | HTTP |
| --- | --- | --- | --- | --- | --- | --- |
| eager | 581.6 ms | 589.0 ms | 589.6 ms | 599.3 ms | 1.00× | 1.00× |
| accelerated | 84.8 ms | 85.0 ms | 89.0 ms | 98.4 ms | 6.85× | 6.09× |

In one process, alternating between both samplers, the sampler alone measures 580.8 ms eager and 83.8 ms accelerated (6.93×).

For comparison, `torch.compile(mode="max-autotune")` on the same inputs measures 401.9 ms model p50 (1.45×). It is not used: host synchronization in the denoise loop splits the compiled graph, and the first request compiles for 11.8 minutes with a cold kernel cache.

## Reproducing the measurement

Start the service from this directory with the checkpoint and OpenPI tree used by the deployment. The accelerated path needs no extra configuration; it is selected at startup on an H20.

```bash
export VENV_PY=/path/to/model-env/bin/python
export OPENPI_ROOT=/path/to/matching-openpi
export CKPT=/path/to/checkpoint
export NORM_STATS="$CKPT/assets/<asset_id>/norm_stats.json"
export CONFIG=pi05_umi_dual_stack-umi_2000epi_v1_noig
export PROMPT="object-stacking" PROMPT_MODE=fixed
export MODEL_NAME=pi05_umi PORT=18796
export N_SAMPLES=10 NUM_DENOISE_STEPS=10
export STATE_DROPOUT_PROB=0 INCLUDE_INTER_GRIPPER=0 NO_STATE=0
export RTC_ACTION_CONDITIONING=0 RTC_PREFILL_STEPS=0
export CUDA_VISIBLE_DEVICES=0 DEVICE=cuda:0
bash run_service.sh fg
```

`run_service.sh` defaults `RTC_ACTION_CONDITIONING` to 1, which enables RTC action conditioning and disables the accelerated path; the block above sets it to 0.

The startup log shows the pre-capture and the selected mode:

```text
[info] H20: pre-captured 42 graphs for prompt lengths 55..95 in 29.8s
[info] H20 optimisation on: mode=approx device='NVIDIA H20'
[warmup] 0 N=10 model=86 ms
```

With `H20_OPT=off` the same line reads `[info] H20 optimisation off ...` and the service runs the eager sampler. Replay the same observation 30 times with an HTTP client that creates a session, posts the observation, and deletes the session (`REPEAT=30`). A run from a clean checkout of this branch, with other tenants active on the GPU, measured model 85.0/85.4 ms p50/p95, total 89.7/90.8 ms and HTTP 100.3/102.7 ms. The model p50 matches the table above within 0.3%; total and HTTP are 0.8% and 2% higher.

If `PROMPT_MODE` is not `fixed`, the prompt length can change per session; graphs are then captured on first use, which adds about half a second to the first request of a new length.

## Files and dependencies

The change touches these files:

| File | Role |
| --- | --- |
| `policy/pi05_dagger_service.py` | GPU detection, gating and fallback, the H20 sampling branch, batched output decode |
| `policy/umi_inference/umi_h20_sampler.py` | Sampler and CUDA-graph runner |
| `policy/umi_inference/umi_h20_triton.py` | Triton kernels |
| `pyproject.toml`, `uv.lock` | `triton` declared as a direct dependency |

The two modules live next to `umi_pi05_dual_server.py` in `policy/umi_inference/`; `run_service.sh` and `--umi-inference-dir` put that directory on `PYTHONPATH`.

`triton` resolves to 3.3.1, the version Torch 2.7.1 installs, so no package version changes. Triton compiles its launcher with the system C compiler on first use; `gcc` is available in the deployment environment. The path does not change model weights or require a different OpenPI tree; it imports OpenPI through the same `OPENPI_ROOT` as the eager path.

## Limitations

- The path is specific to the served inference shape: both wrist cameras as model inputs, masked base camera, 10 candidates, 10 denoise steps and RTC off. Other shapes use the eager sampler.
- The attention kernel is latency-bound at this shape: 70 CTAs for 78 SMs, with 6.25% occupancy. Split-KV adds more combine work than it saves; a CUTLASS Hopper FMHA kernel reaches about 56 µs but only on a folded query view and does not support query lengths outside its tile multiples.
- Graph capture costs 22–30 s and about 1 GiB at startup for the fixed prompt.
- All numbers are for this checkpoint and observation on a shared H20. On an idle GPU expect the table; with other tenants expect variation of a few percent.
