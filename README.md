# MAGI-2-4x-DGX-Spark

4-node memory-resident inference recipe for running **Sand AI MAGI-2 (482B)** with synchronized video + 44.1 kHz stereo audio on **4× NVIDIA DGX Spark** (GB10, `sm_121a`, 128 GB unified memory per node), co-locating **`DAGroup-PKU/RBA-MAGI-2-NVFP4`** and **Tensor-Parallel (TP=4) `Qwen3.5-27B`** in unified memory.

> **Model Weights:** Uses [`DAGroup-PKU/RBA-MAGI-2-NVFP4`](https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4) (278 GiB NVFP4 MoE + unquantized BF16/FP32 non-expert weights) and [`Qwen/Qwen3.5-27B`](https://huggingface.co/Qwen/Qwen3.5-27B) (BF16, sharded TP=4 across 4 nodes).
> **Use restrictions:** Parts of this repository are adapted from [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2) and are subject to the [MAGI Model Community License Agreement v1.0](LICENSE-MAGI) (non-commercial use only; commercial use including internal evaluation by for-profit organizations requires a separate written license from Sand AI; using the model or its outputs to train, fine-tune, or distill other AI models requires prior written authorization, except non-commercial derivatives based on MAGI-2; all use is subject to Annex 1 Acceptable Use Policy). Unofficial project, not affiliated with or endorsed by Sand AI.

---

## Highlights

- **Co-Resident DiT + Text Encoder (86.33 GiB/node, peak 88.17 GiB/node at 540p 5 s)**:
  - **MAGI-2 NVFP4 DiT (`≈73.4 GiB/node`)**: Loads in **20.3 s** from pre-sharded per-rank local NVMe (or directly from the raw 37-shard `RBA-MAGI-2-NVFP4` directory).
  - **Qwen3.5-27B TP=4 (`12.94 GiB/node`, BF16 weights)**: Loads in **5.1 s** across 4 nodes; encodes T2V / Ref2VA prompts in **0.9–2.8 s** (cosine `0.99992` vs. single-GPU BF16 baseline).
  - Both models remain co-resident with **≈10.9–11.0 GiB/node** OS `MemAvailable` headroom throughout denoising.
- **Native PyTorch + Triton NVFP4 W4A16 MoE (Zero ExLlamaV3 Dependency)**:
  - Bit-exact (`max_diff=0`) Triton batched NVFP4 dequantization (`E2M1` + `E4M3FN` CuTe 32×4×4 swizzled block-16 scales, `global_gain=1024.0`) directly into BF16 + PyTorch native `torch._grouped_mm` (≈96 ms/layer on GB10, zero activation quantization error).
  - `mm_layers` (`0, 1, 38, 39`), Dense/Attention weights (BF16 layer-sharded across 4 nodes), FP32 sensitive params (routers, norms, mHC, adapters, `sinks`), and VAEs remain **unquantized**.
- **GB10 Fused Kernels & Collective Communication (`nccl` default / optional `spark_ring`)**:
  - Pre-allocated BF16 MoE scratch buffers (≈352 MiB shared across 36 layers) + fused Triton kernels (`swiglu7`, weighted scatter-add, 3-modality RMSNorm, tiled `(s/rms)@W^T` mHC proj, Q/K norm+RoPE+pack, attention/sinks gates, 4×4 Sinkhorn, in-place `mHC` post).
  - Works out of the box with standard PyTorch `torch.distributed` (**NCCL**) on any 4-rank cluster; optionally supports an external zero-copy `libibverbs` RoCE ring (`SPARK_RING_DIR`) with overlapped 2-way head-split MoE RDMA pipelining (`MAGI2_MOE_PIPELINE=1`) and double-buffered async `dense_ag` prefetch (`MAGI2_ASYNC_DENSE_AG=1`).
- **2-Stage UMA-Safe Execution (Single Unified Python Venv)**:
  - **Stage 1/2 (`generate_magi2.py`, 4 nodes)**: Encodes optional I2V/Ref2VA media before model load, loads `Qwen3.5-27B` TP=4 + `MAGI-2 NVFP4` co-resident, encodes prompt/refs via TP=4, runs 4-node DiT denoising, saves compact latents `.pt`, and exits to return unified memory to the OS.
  - **Stage 2/2 (`stage_c_decode.py`, rank 0)**: Decodes video (`TurboVAED` or `Wan2.2 VAE`) + 44.1 kHz stereo audio (`EAR_VAE`) → H.264 + AAC `.mp4` in **≈9.9 s** with full memory headroom.
- **Per-Run Runtime Switching** via environment variables: `MAGI2_ATTN_BACKEND=sage2++|flash` (`flash` = no attention acceleration) and optional `MAGI2_SOLVER=ab2`, `MAGI2_STEPS=12|10` (default remains official `euler` 16 steps).

---

## Verified Benchmarks (4× DGX Spark GB10, `sm_121a`)

> **Scope note:** End-to-end tested at **540p, 12.5 fps, 5.0 s (T2V, `seed=42`, high-motion live-action prompt)** on PyTorch `2.14.1+cu130`, Triton `3.8.0`, Transformers `5.22.2`, SageAttention (`eed55afe`) using a switchless 200GbE RoCE ring (`spark_ring`). Longer sequence lengths in Section 2 are **attention-kernel microbenchmarks only**; end-to-end 720p generation has not been benchmarked.

### 1. 540p 12.5 fps 5 s T2V (`896×512`, `seed=42`, `RBA-MAGI-2-NVFP4` + `Qwen3.5-27B TP=4`)

| Metric | Measured (4× DGX Spark, `sage2++` + Euler 16 steps) |
| --- | --- |
| `Qwen3.5-27B` TP=4 load (local NVMe) | **5.1 s** (`12.94 GiB` CUDA alloc/node) |
| `MAGI-2 NVFP4` DiT load (local NVMe) | **20.3 s** (co-resident total **`86.33 GiB/node`**, `MemAvail 15.3 GiB`) |
| `Qwen3.5-27B` TP=4 prompt encode (134 tokens) | **2.81 s** (short T2V: `0.93 s`, Ref2VA image: `1.05 s`) |
| 4-node DiT denoising (16 steps, `sage2++` + Euler) | **313.5 s** (step 1 JIT: `24.47 s`, steady steps 2–16: **`19.22–19.37 s/step`**) |
| Peak CUDA allocation / OS `MemAvailable` | **`88.17 GiB/node`** / **`10.9–11.0 GiB/node`** |
| Stage 2/2 VAE decode (`TurboVAED` + `EAR_VAE`) | **9.9 s** (`TurboVAED 8.1 s` + `EAR_VAE 1.2 s`) |
| **Total cold end-to-end time (start → `.mp4`)** | **5m 58s (357.5 s)** |

### 2. `Qwen3.5-27B` TP=4 Parity vs. Single-GPU BF16

| Test Case | TP=4 Encode Time | Cosine Similarity | SQNR |
| --- | ---: | ---: | ---: |
| T2V prompt (23 tokens) | `0.93 s` | `0.9999204` | `39.05 dB` |
| Ref2VA image + prompt (16 tokens) | `1.05 s` | `0.9997340` | `32.93 dB` |

### 3. Attention Kernel Microbenchmarks on GB10 (`Hq=16, Hkv=2, D=128`, BF16)

| Sequence Length | Approx. Workload | Flash SDPA | `sage2++` (`return_lse=True`) |
| ---: | --- | ---: | ---: |
| `32,768` | 540p 12.5 fps 5 s | 119.6 ms | 56.9 ms (2.10×) |
| `114,688` | 540p 25 fps 10 s | 1,355.9 ms | 668.8 ms (2.03×) |
| `227,328` | 720p 25 fps 10 s | 5,290.3 ms | 2,599.5 ms (2.04×) |

> **Backend note:** `sage2++` is an INT8 QK + FP8 PV approximation with `return_lse=True`, preserving MAGI-2's learned `sinks` gating across all layers; fine details and motion can differ slightly from `flash`. Set `MAGI2_ATTN_BACKEND=flash` for unaccelerated Flash SDPA.

### 4. Optional Switchless 4-Node 200GbE RoCE Ring (`spark_ring`)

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

Place this repository at the **same absolute path** on all 4 nodes with passwordless SSH from rank 0 to ranks 0–3.

1. **Single unified Python venv (all 4 nodes, e.g., `./.venv-dit`)**:
   - Python 3.12, PyTorch `2.14.1+cu130`, Triton `3.8.0`, `transformers` (`5.22.2` tested; note that `TP4JointTextEncoder` bypasses upstream's `==5.17.0` pin and was verified bit-exact against `5.17.0`), `safetensors`, `diffusers`, `einops`, `pydantic`, `huggingface-hub`, `httpx`, `pillow`, `imageio[ffmpeg]`, `soundfile`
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
3. **Download model weights (once on shared storage or rank 0)**:
   ```bash
   pip install huggingface_hub
   hf download DAGroup-PKU/RBA-MAGI-2-NVFP4 --local-dir ./models/RBA-MAGI-2-NVFP4
   hf download Qwen/Qwen3.5-27B --local-dir ./models/Qwen3.5-27B
   hf download sand-ai/MAGI-2-TurboVAED --local-dir ./models/MAGI-2-TurboVAED
   hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir ./models/Wan2.2-TI2V-5B
   hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir ./models/EAR_VAE
   ```
4. **Configure and load cluster settings (git-ignored)**:
   ```bash
   cp configs/cluster.env.example cluster.env
   # Edit MASTER_ADDR, CLUSTER_NODES, and model/venv paths in cluster.env
   source ./cluster.env
   ```

### 2. Recommended: Pre-Shard onto Each Node's Local NVMe (≈70 s, 4-Node Parallel)

Pre-sharding extracts only each node's slice (`≈70.0 GiB` MAGI-2 NVFP4 + `12.79 GiB` Qwen3.5-27B TP=4) onto local NVMe for **≈25 s total cold load** with zero shared-storage contention. (You may skip this step and point `CKPT_DIR` / `TXT_MODEL_PATH` directly at the raw downloaded directories if you prefer slower on-the-fly slicing.)

Run on each node `r ∈ {0, 1, 2, 3}`:

```bash
"$DIT_PY" scripts/prepare_nvfp4_cluster.py \
  --magi2-src ./models/RBA-MAGI-2-NVFP4 \
  --magi2-dst "$CKPT_DIR" \
  --qwen-src ./models/Qwen3.5-27B \
  --qwen-dst "$TXT_MODEL_PATH" \
  --rank "$r" --world-size 4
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

- `magi2_spark/`: Core 4-node transformer (`model.py`), Triton W4A16 NVFP4 MoE (`nvfp4_moe.py`), TP=4 `Qwen3.5-27B` text/media encoder (`qwen35_tp.py`), layer-wise BF16 dense sharding (`sharded_dense.py`), collective communication wrapper (`roce_parallel.py`, `nccl` + optional `spark_ring`), fused Triton kernels (`chunked_ops.py`), runtime attention dispatcher (`attention.py`).
- `scripts/`: Per-rank local NVMe pre-sharder (`prepare_nvfp4_cluster.py`), unified 4-node co-resident generator (`generate_magi2.py`), isolated rank-0 VAE decoder (`stage_c_decode.py`), and end-to-end launcher (`run_magi2.sh`).
- `configs/`: Cluster environment template (`cluster.env.example`).
- `benchmarks/`: Direct RoCE ring benchmark (`roce_ring_bench.py`).

---

## License & Acknowledgements

- **Original standalone files in this repository** (`scripts/prepare_nvfp4_cluster.py`, `scripts/run_magi2.sh`, `magi2_spark/roce_parallel.py`, `magi2_spark/sharded_dense.py`, `magi2_spark/attention.py`, `magi2_spark/flash_attn_shim.py`, `configs/`, `benchmarks/`, documentation) are licensed under the **Apache License 2.0** (see [LICENSE](LICENSE)).
- **Files containing portions adapted from [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2)** (`magi2_spark/model.py`, `magi2_spark/chunked_ops.py`, `magi2_spark/nvfp4_moe.py`, `magi2_spark/qwen35_tp.py`, `scripts/generate_magi2.py`, `scripts/stage_c_decode.py`, each marked with `Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved. Modified.`) remain governed by the **[MAGI Model Community License Agreement v1.0](LICENSE-MAGI)** (see also [NOTICE](NOTICE)) — non-commercial use only; commercial use (including internal evaluation by for-profit organizations) requires a separate written license from Sand AI (`opensource@sand.ai`); using the model or its outputs to develop, train, fine-tune, or distill other AI models is prohibited without prior written authorization (except non-commercial derivatives based on MAGI-2 weights); all use is subject to Annex 1 (Acceptable Use Policy).
- Built for [`DAGroup-PKU/RBA-MAGI-2-NVFP4`](https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4) with [SageAttention 2++](https://github.com/thu-ml/SageAttention).
