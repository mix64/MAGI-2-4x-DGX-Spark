# MAGI-2-4x-DGX-Spark

Quantization and 4-node memory-resident inference recipe for running **Sand AI MAGI-2 (482B)** with synchronized video + 44.1 kHz stereo audio on **4× NVIDIA DGX Spark** (GB10, `sm_121a`, 128 GB unified memory per node).

> **Model Weights:** Pre-quantized checkpoint available on Hugging Face at [`alpha-x-ai/MAGI-2-EXL3-6.13bpw`](https://huggingface.co/alpha-x-ai/MAGI-2-EXL3-6.13bpw).
> **Use restrictions:** Parts of this repository are adapted from [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2) and are subject to the [MAGI Model Community License Agreement v1.0](LICENSE-MAGI) (non-commercial use only; commercial use including internal evaluation by for-profit organizations requires a separate written license from Sand AI; using the model or its outputs to train, fine-tune, or distill other AI models requires prior written authorization, except non-commercial derivatives based on MAGI-2; all use is subject to Annex 1 Acceptable Use Policy). Unofficial project, not affiliated with or endorsed by Sand AI.

---

## Highlights

- **40-Layer Memory Residency (≈96.1 GiB/node, peak ≈98.1 GiB/node at 540p 5 s)**: Avoids disk-streaming during denoising; loads in **40.3–42.0 s** via direct CUDA `safetensors` reads.
- **Mixed-Bit EXL3 MoE (`MAGI-2-EXL3-6.13bpw`, 368 GiB total vs. 899 GiB BF16)**:
  - All 36 MoE layers (`L2–L37`) profiled by sampling 16 of 4,096 experts per layer across `K ∈ {5, 6, 7, 8}` (`configs/sensitivity_all_36_layers.json`).
  - Protects high-outlier layers (`L11, L12, L33, L34` both `W_gate_up`/`W_down`) and boundary `W_down` (`L2, L37`) at **`K=7` (≈40.55 dB SQNR)** while keeping remaining routed MoE weights at **`K=6` (≈34.90 dB SQNR)** — zero `K=5` layers (`configs/quant_plan_6.13bpw.json`, `actual_avg_bpw=6.1296`).
  - `mm_layers` (`0, 1, 38, 39`), Dense/Attention weights (BF16 layer-sharded across 4 nodes), FP32 sensitive params (routers, norms, mHC, adapters, `sinks`), and VAEs remain **unquantized**.
- **GB10 Fused Kernels & Collective Communication (`nccl` default / optional `spark_ring`)**:
  - Pre-allocated MoE scratch buffers (≈672 MiB shared across 36 layers) + ExLlamaV3 batched Hadamard reconstruction (`reconstruct_had_batch`) + ragged FP16 Tensor Core GEMM (`hgemm_ragged`) + fused Triton kernels (`swiglu7`, weighted scatter-add, 3-modality RMSNorm, tiled `(s/rms)@W^T` mHC proj, Q/K norm+RoPE+pack, attention/sinks gates, 4×4 Sinkhorn, in-place `mHC` post).
  - Works out of the box with standard PyTorch `torch.distributed` (**NCCL**) on any 4-rank cluster; optionally supports an external zero-copy `libibverbs` RoCE ring (`SPARK_RING_DIR`) with overlapped 2-way head-split MoE RDMA pipelining (`MAGI2_MOE_PIPELINE=1`) and double-buffered async `dense_ag` prefetch (`MAGI2_ASYNC_DENSE_AG=1`, up to 96% GPU SM util on 200GbE switchless DGX Spark ring).
- **Optional Variable-Step 2nd-Order Adams-Bashforth (`MAGI2_SOLVER=ab2`)**: Opt-in 2nd-order ODE solver respecting MAGI-2's separate shifted video/audio schedules with zero extra NFE (`MAGI2_STEPS=12` or `10`; default remains official `euler` 16 steps).
- **3-Stage Process Isolation (UMA-Safe)**:
  - **Stage A**: `Qwen3.5-27B` text encoder (+ optional image/video/audio reference encoders) via direct CUDA `safetensors` loader (**14.9 s cold / 5.5 s warm** on local NVMe vs. 195–231 s with `from_pretrained`, bit-exact `max_diff=0`) → writes compact `.pt` and exits.
  - **Stage B**: 4-node DiT denoising → writes latents `.pt` and exits.
  - **Stage C**: `TurboVAED` (or `Wan2.2 VAE`) + `EAR_VAE` decode → H.264 + 44.1 kHz stereo AAC `.mp4`.
- **Per-Run Runtime Switching** via environment variables: `MAGI2_ATTN_BACKEND=sage2++|flash` (`flash` = no attention acceleration) and optional `MAGI2_SOLVER=ab2`, `MAGI2_STEPS=12|10`.

---

## Verified Benchmarks (4× DGX Spark GB10, `sm_121a`)

> **Scope note:** End-to-end tested at **540p, 12.5 fps, 5.0 s (T2V, 2 high-motion prompts: live-action & anime, `seed=42`)** on PyTorch `2.14.1+cu130`, Triton `3.8.0`, SageAttention `2.2.0` using a switchless 200GbE RoCE ring (`spark_ring`). Longer sequence lengths in Section 2 are **attention-kernel microbenchmarks only**; end-to-end 720p generation has not been benchmarked.

### 1. 540p 12.5 fps 5 s T2V (`896×512`, `seed=42`, `MAGI-2-EXL3-6.13bpw`)

Model load: **40.3–42.0 s** (96.12 GiB allocated/node); Stage C decode: **≈10.1 s** (standard-length high-motion prompts, `≈30.8k` tokens).

| Configuration | Steps | Denoising (Live / Anime) | Steady Step | Stage B + C\* | Peak Alloc | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `flash` + Euler (no attention accel) | 16 | 362.0 s\*\* / 388.8 s | 21.2–27.7 s | ≈6m 54s–7m 21s | 98.08 GiB | Exact Flash SDPA + learned sinks |
| **`sage2++` + Euler (default)** | **16** | **338.9 s\*\* / 339.8 s** | **19.0–23.7 s** | **≈6m 30s** | **98.08 GiB** | **Default via `cluster.env`; INT8/FP8 approx with `return_lse=True` + learned sinks** |
| `sage2++` + AB2 (optional) | 12 | 247.7 s / 248.9 s | 19.4–21.8 s | ≈5m 00s (warm) | 98.08 GiB | Optional 2nd-order ODE solver (`MAGI2_SOLVER=ab2`) |
| `sage2++` + AB2 (optional) | 10 | 204.7 s / 203.6 s | 19.6–21.2 s | ≈4m 15s (warm) | 98.08 GiB | Optional 10-step AB2 |

\*Stage A (`Qwen3.5-27B` condition encoding) runs separately beforehand and is excluded from **Stage B + C**. With direct CUDA `safetensors` loading from local NVMe (`UMASafeJointTextEncoder`), Stage A takes **14.9 s cold / 5.5 s warm** + **≈1.3 s** encode (bit-exact `max_diff=0` vs. `from_pretrained`, down from ≈195 s on NVMe / ≈231 s on shared storage).
\*\*Includes first-step Triton JIT warm-up on the first run of the session.

### 2. Attention Kernel Microbenchmarks on GB10 (`Hq=16, Hkv=2, D=128`, BF16)

| Sequence Length | Approx. Workload | Flash SDPA | `sage2++` (`return_lse=True`) |
| ---: | --- | ---: | ---: |
| `32,768` | 540p 12.5 fps 5 s | 119.6 ms | 56.9 ms (2.10×) |
| `114,688` | 540p 25 fps 10 s | 1,355.9 ms | 668.8 ms (2.03×) |
| `227,328` | 720p 25 fps 10 s | 5,290.3 ms | 2,599.5 ms (2.04×) |

> **Backend note:** `sage2++` is an INT8 QK + FP8 PV approximation with `return_lse=True`, preserving MAGI-2's learned `sinks` gating across all layers; fine details and motion can differ slightly from `flash`. Set `MAGI2_ATTN_BACKEND=flash` for unaccelerated Flash SDPA. No end-to-end comparison against the BF16 original has been run.

### 3. Optional Switchless 4-Node 200GbE RoCE Ring (`spark_ring`)

- Layer-wise BF16 All-Gather (`730 MiB`): `24.38 ms` (**23.5 GB/s**)
- Diagonal-inclusive All-to-All (`480 MiB/rank`): `21.30 ms` (**17.7 GB/s**)

---

## Runtime Environment Variables

All runtime knobs can be overridden per invocation without restarting or rebuilding:

| Variable | Default | Description |
| --- | --- | --- |
| `MAGI2_COMM_BACKEND` | `auto` | `auto` (`spark_ring` if `SPARK_RING_DIR` exists, else `nccl`) \| `nccl` \| `spark_ring` |
| `MAGI2_ATTN_BACKEND` | `sage2++` (via `cluster.env` / `run_magi2.sh`) | `sage2++` (default) \| `flash` (no attention acceleration / reference) |
| `MAGI2_ATTN_FULL_PREC_LAYERS` | `0,1,38,39` | Comma-separated layers forced to exact `flash` + sinks (empty string allowed) |
| `MAGI2_ATTN_Q_CHUNK` | `32768` | Query chunk size to cap peak attention workspace |
| `MAGI2_SOLVER` | `euler` | `euler` (default 1st-order) \| `ab2` (optional variable-step 2nd-order Adams-Bashforth) |
| `MAGI2_STEPS` | `16` | Denoising step count (`16` default with Euler; `12` or `10` with optional AB2; `--steps` overrides) |
| `MAGI2_ASYNC_DENSE_AG` | `1` | Double-buffered async `dense_ag` prefetch on `spark_ring` (`0` saves ≈760 MiB; auto-disabled on `nccl`) |
| `MAGI2_MOE_PIPELINE` | `1` | 2-way head-split MoE RDMA pipeline on `spark_ring` (auto-disabled on `nccl`) |
| `MAGI2_LOG_MIN_LSE` | `0` | Set `1` with `flash` to report worst-case `min_lse` and `min_sink_gate` across 40 layers |
| `MAGI2_PROFILE` | `0` | Set `1` to print per-component 40-layer breakdown timings on rank 0 |

---

## Setup & Usage

### 1. Prerequisites (All 4 Nodes)

Place this repository at the **same filesystem path** on all 4 nodes with passwordless SSH from rank 0 to ranks 0–3.

1. **Tested software stack (DiT venv, e.g., `./.venv-dit`)**:
   - Python 3.12, PyTorch `2.14.1+cu130`, Triton `3.8.0`, `safetensors`, `diffusers`, `einops`, `pydantic`, `imageio[ffmpeg]`, `soundfile`
   - [ExLlamaV3 (`turboderp-org/exllamav3`)](https://github.com/turboderp-org/exllamav3) built for `sm_121a`
   - [SageAttention 2++ (`thu-ml/SageAttention`)](https://github.com/thu-ml/SageAttention) built for `sm_121a` from a `sm121`-enabled commit (commit [`eed55afe`](https://github.com/thu-ml/SageAttention/commit/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5) or later — note that tag `v2.2.0` predates `sm121` support; on PyTorch 2.14 headers, switch `-std=c++17` to `-std=c++20`):
     ```bash
     git clone https://github.com/thu-ml/SageAttention && cd SageAttention
     git checkout eed55afe8c3213a2e32a7d6aec150fd79d6e49f5
     sed -i 's/-std=c++17/-std=c++20/g' setup.py
     TORCH_CUDA_ARCH_LIST=12.1 EXT_PARALLEL=4 NVCC_APPEND_FLAGS="--threads 8" MAX_JOBS=8 \
       ../.venv-dit/bin/python -m pip wheel --no-build-isolation --no-deps -w wheels .
     ../.venv-dit/bin/python -m pip install --no-deps wheels/sageattention-*.whl
     ```
   - [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2) cloned to `$MAGI2_SRC` (e.g., `./third_party/MAGI-2`)
2. **Collective communication backend**:
   - **Default (`nccl`)**: Uses standard PyTorch `torch.distributed` (NCCL) out of the box when `SPARK_RING_DIR` is unset.
   - **Optional (`spark_ring`)**: On switchless 200GbE DGX Spark clusters, point `SPARK_RING_DIR` to an external `native.SparkRing` (`libibverbs`) module to enable zero-copy RoCE ring collectives (`all_gather`, `all_to_all`, `barrier`, `broadcast_from_rank0`) and overlapped RDMA pipelining.
3. **Isolated Text Encoder venv (rank 0 only, e.g., `./.venv-te`)**:
   - PyTorch `2.14.1+cu130`, `transformers==5.17.0` (matches upstream `MAGI-2`'s `TRANSFORMERS_VERSION`), `huggingface-hub>=1.5,<2.0`, `safetensors`, `diffusers`, `einops`, `pydantic`, `httpx`, `pillow`, `soundfile`, `imageio[ffmpeg]`.
4. **Download model weights**:
   ```bash
   pip install huggingface_hub
   # Pre-quantized EXL3 6.13 bpw checkpoint (or quantize from sand-ai/MAGI-2 in Step 2 below)
   hf download alpha-x-ai/MAGI-2-EXL3-6.13bpw --local-dir ./models/MAGI-2-EXL3-6.13bpw
   # Required companion models (keep Qwen3.5-27B on rank 0 local NVMe for ≈15 s cold load)
   hf download sand-ai/MAGI-2-TurboVAED --local-dir ./models/MAGI-2-TurboVAED
   hf download Qwen/Qwen3.5-27B --local-dir ./models/Qwen3.5-27B
   hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir ./models/Wan2.2-TI2V-5B
   hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir ./models/EAR_VAE
   ```
5. **Configure and load cluster settings (git-ignored)**:
   ```bash
   cp configs/cluster.env.example cluster.env
   # Edit MASTER_ADDR, CLUSTER_NODES, and model/venv paths in cluster.env
   source ./cluster.env
   ```

### 2. Optional: Quantize Original MAGI-2 → `MAGI-2-EXL3-6.13bpw` (4-Node Parallel, ≈4.6 h)

Download the original BF16 weights (`sand-ai/MAGI-2`) once to shared storage, then run on each node `r ∈ {0, 1, 2, 3}` (writes to local NVMe first to avoid shared-storage contention):

```bash
# Once (shared storage or rank 0)
hf download sand-ai/MAGI-2 --local-dir ./models/MAGI-2

# On each node r in {0, 1, 2, 3}
"$DIT_PY" scripts/quantize_magi2_exl3.py \
  --src-dir ./models/MAGI-2 \
  --dst-dir "$CKPT_DIR" \
  --plan configs/quant_plan_6.13bpw.json \
  --rank "$r" --world-size 4 --layers 2-37 --batch-size 64
```

Then from rank 0 only, distribute shared metadata/dense shards to ranks 1–3 and aggregate into `$AGGREGATE_DIR`:

```bash
bash scripts/aggregate_and_sync_ckpt.sh
```

### 3. Generate Video + Audio

```bash
# Default: SageAttention 2++ + Euler 16 steps (configured via cluster.env)
bash scripts/run_magi2.sh \
  --prompt-file "$MAGI2_SRC/assets/sample_000.txt" \
  --resolution 540p --fps 12.5 --seconds 5.0 --seed 42 \
  --output ./work/demo_sage2pp_16s.mp4

# No attention acceleration (exact Flash SDPA + Euler 16 steps)
MAGI2_ATTN_BACKEND=flash MAGI2_SOLVER=euler MAGI2_STEPS=16 bash scripts/run_magi2.sh \
  --prompt-file "$MAGI2_SRC/assets/sample_000.txt" \
  --resolution 540p --fps 12.5 --seconds 5.0 --seed 42 \
  --output ./work/demo_flash_16s.mp4

# Optional AB2 acceleration (12 steps)
MAGI2_ATTN_BACKEND=sage2++ MAGI2_SOLVER=ab2 MAGI2_STEPS=12 bash scripts/run_magi2.sh \
  --prompt-file "$MAGI2_SRC/assets/sample_000.txt" \
  --resolution 540p --fps 12.5 --seconds 5.0 --seed 42 \
  --output ./work/demo_sage2pp_ab2_12s.mp4

# Optional AB2 acceleration (10 steps)
MAGI2_ATTN_BACKEND=sage2++ MAGI2_SOLVER=ab2 MAGI2_STEPS=10 bash scripts/run_magi2.sh \
  --prompt "A cinematic drone shot over neon-lit Tokyo streets in gentle rain." \
  --resolution 540p --fps 12.5 --seconds 5.0 \
  --output ./work/tokyo_ab2_10s.mp4
```

---

## Repository Structure

- `magi2_spark/`: Core 4-node transformer, mixed-bit EXL3 MoE, layer-wise BF16 dense sharding, collective communication wrapper (`nccl` + optional `spark_ring`), fused Triton kernels, runtime attention dispatcher.
- `scripts/`: Sensitivity profiler (`measure_layer_sensitivity.py`), 4-node EXL3 converter (`quantize_magi2_exl3.py`), single-writer aggregator (`aggregate_and_sync_ckpt.sh`), and Stage A/B/C isolated runners (`stage_a_encode.py`, `stage_b_denoise.py`, `stage_c_decode.py`, `run_magi2.sh`).
- `configs/`: 36-layer sensitivity profile (`sensitivity_all_36_layers.json`), mixed-bit allocation plan (`quant_plan_6.13bpw.json`), cluster template (`cluster.env.example`).
- `benchmarks/`: RoCE ring, Layer 2 EXL3, and Triton/mHC parity benchmarks.

---

## License & Acknowledgements

- **Original code in this repository** (quantization scripts, communication wrapper, attention dispatcher, configs, benchmarks, documentation, and original Triton kernels) is licensed under the **Apache License 2.0** (see [LICENSE](LICENSE)).
- **Files containing portions adapted from [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2)** (marked with `Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved. Modified.` in the headers of `magi2_spark/model.py`, `magi2_spark/chunked_ops.py`, `magi2_spark/exl3_moe.py`, `scripts/stage_a_encode.py`, `scripts/stage_b_denoise.py`, `scripts/stage_c_decode.py`) remain governed by the **[MAGI Model Community License Agreement v1.0](LICENSE-MAGI)** (see also [NOTICE](NOTICE)) with respect to all adapted portions — non-commercial use only; commercial use (including internal evaluation by for-profit organizations) requires a separate written license from Sand AI (`opensource@sand.ai`); using the model or its outputs to develop, train, fine-tune, or distill other AI models is prohibited without prior written authorization (except non-commercial derivatives based on MAGI-2 weights); all use is subject to Annex 1 (Acceptable Use Policy).
- Built with [ExLlamaV3](https://github.com/turboderp-org/exllamav3) and [SageAttention 2++](https://github.com/thu-ml/SageAttention).
