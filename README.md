# MAGI-2-4x-DGX-Spark

4-node inference recipe for running **MAGI-2 (482B)** video + 44.1 kHz stereo audio generation on **4× NVIDIA DGX Spark** (GB10, `sm_121a`, 128 GB unified memory per node).

Uses [`DAGroup-PKU/RBA-MAGI-2-NVFP4`](https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4) and tensor-parallel (TP=4) [`Qwen/Qwen3.5-27B`](https://huggingface.co/Qwen/Qwen3.5-27B) kept co-resident in unified memory (~86 GiB/node).

> Unofficial project, not affiliated with Sand AI. Parts of this repository are adapted from [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2) and are subject to the non-commercial [MAGI Model Community License Agreement v1.0](LICENSE-MAGI) (see [License](#license)).

## Overview

- **Co-resident DiT + Text Encoder**: Keeps MAGI-2 NVFP4 DiT (~73.4 GiB/node) and BF16 Qwen3.5-27B TP=4 (~12.9 GiB/node) loaded together across all 4 nodes (peak ~88.2 GiB/node at 540p 5 s). After denoising finishes and releases memory, VAE decoding runs in a separate rank-0 process (`TurboVAED` or `Wan2.2 VAE` + `EAR_VAE`).
- **PyTorch + Triton NVFP4 W4A16 MoE**: Dequantizes NVFP4 MoE weights to BF16 on the fly and runs `torch._grouped_mm`. Non-expert weights (layers 0, 1, 38, 39, Dense/Attention, routers, norms, adapters, sinks, VAEs) remain unquantized in BF16/FP32.
- **Collectives**: Works out of the box with standard PyTorch NCCL (`MAGI2_COMM_BACKEND=nccl`). Optionally supports an external `libibverbs` RoCE ring (`SPARK_RING_DIR`) on switchless 200GbE DGX Spark setups.
- **Switchable attention & solver**: Supports SageAttention 2++ (`sage2++`, default) or PyTorch Flash SDPA (`flash`), and Euler 16 steps (default) or 2nd-order Adams-Bashforth (`ab2`, 10–12 steps).

## Setup

Place this repository at the **same absolute path** on all 4 nodes, with passwordless SSH from rank 0 to ranks 0–3.

### 1. Python environment (all 4 nodes)

Tested with Python 3.12, PyTorch `2.14.1+cu130`, Triton `3.8.0`, and `transformers` `5.22.2`.

Install dependencies into a venv (default path `./.venv-dit`):

```bash
pip install safetensors transformers diffusers einops pydantic \
  huggingface-hub httpx pillow "imageio[ffmpeg]" soundfile
```

Build [SageAttention 2++](https://github.com/thu-ml/SageAttention) for `sm_121a` (requires commit `eed55afe` or newer; PyTorch 2.14 headers require `-std=c++20`):

```bash
git clone https://github.com/thu-ml/SageAttention && cd SageAttention
git checkout eed55afe8c3213a2e32a7d6aec150fd79d6e49f5
sed -i 's/-std=c++17/-std=c++20/g' setup.py
TORCH_CUDA_ARCH_LIST=12.1 EXT_PARALLEL=4 NVCC_APPEND_FLAGS="--threads 8" MAX_JOBS=8 \
  ../.venv-dit/bin/python -m pip wheel --no-build-isolation --no-deps -w wheels .
../.venv-dit/bin/python -m pip install --no-deps wheels/sageattention-*.whl
```

Clone upstream [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2) to `./third_party/MAGI-2` (or set `MAGI2_SRC` in `cluster.env`).

### 2. Download weights

```bash
hf download DAGroup-PKU/RBA-MAGI-2-NVFP4 --local-dir ./models/RBA-MAGI-2-NVFP4
hf download Qwen/Qwen3.5-27B --local-dir ./models/Qwen3.5-27B
hf download sand-ai/MAGI-2-TurboVAED --local-dir ./models/MAGI-2-TurboVAED
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir ./models/Wan2.2-TI2V-5B
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir ./models/EAR_VAE
```

### 3. Configure cluster

```bash
cp configs/cluster.env.example cluster.env
# Edit MASTER_ADDR, CLUSTER_NODES, and paths as needed
source ./cluster.env
```

### 4. Pre-shard weights to local NVMe (recommended)

Extracts only each node's slice (~70 GiB MAGI-2 + ~12.8 GiB Qwen3.5-27B) so all 4 nodes load in ~25 s without shared-storage contention. Run on each node with `r` in `0..3`:

```bash
"$DIT_PY" scripts/prepare_nvfp4_cluster.py \
  --magi2-src ./models/RBA-MAGI-2-NVFP4 \
  --magi2-dst "$CKPT_DIR" \
  --qwen-src ./models/Qwen3.5-27B \
  --qwen-dst "$TXT_MODEL_PATH" \
  --rank "$r" --world-size 4
```

You can skip this step and point `CKPT_DIR` / `TXT_MODEL_PATH` directly to the raw downloaded directories if slower loading is acceptable.

## Usage

```bash
# Default: SageAttention 2++ + Euler 16 steps
bash scripts/run_magi2.sh \
  --prompt "A cinematic drone shot over neon-lit Tokyo streets in gentle rain." \
  --resolution 540p --fps 12.5 --seconds 5.0 --seed 42 \
  --output ./work/output.mp4
```

You can also pass `--prompt-file`, `--image` (I2V), `--reference-groups` (Ref2VA), `--aspect-ratio`, `--steps`, and `--decoder turbo|wan`.

Override attention backend or ODE solver per run with environment variables:

```bash
# Exact Flash SDPA (no attention quantization)
MAGI2_ATTN_BACKEND=flash bash scripts/run_magi2.sh --prompt-file "$MAGI2_SRC/assets/sample_000.txt" --output ./work/flash.mp4

# Faster 2nd-order Adams-Bashforth solver (10–12 steps)
MAGI2_SOLVER=ab2 MAGI2_STEPS=12 bash scripts/run_magi2.sh --prompt-file "$MAGI2_SRC/assets/sample_000.txt" --output ./work/ab2_12s.mp4
```

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `MAGI2_COMM_BACKEND` | `auto` | `auto` (`spark_ring` if `SPARK_RING_DIR` is available, else `nccl`), `nccl`, or `spark_ring` |
| `SPARK_RING_DIR` | *(unset)* | Path to external `native.SparkRing` RoCE module (optional) |
| `MAGI2_ATTN_BACKEND` | `sage2++` | `sage2++` (INT8 QK + FP8 PV with `return_lse`) or `flash` (PyTorch Flash SDPA) |
| `MAGI2_ATTN_FULL_PREC_LAYERS` | `0,1,38,39` | Comma-separated layer indices forced to exact `flash` |
| `MAGI2_ATTN_Q_CHUNK` | `32768` | Query chunk size to bound peak attention workspace |
| `MAGI2_SOLVER` | `euler` | `euler` or `ab2` (variable-step 2nd-order Adams-Bashforth) |
| `MAGI2_STEPS` | `16` | Denoising steps (`--steps` overrides) |
| `MAGI2_ASYNC_DENSE_AG` | `1` | Async weight all-gather prefetch on `spark_ring` (`0` saves ~760 MiB; ignored on `nccl`) |
| `MAGI2_MOE_PIPELINE` | `1` | 2-way MoE RDMA pipeline on `spark_ring` (ignored on `nccl`) |
| `MAGI2_PROFILE` | `0` | Print per-component 40-layer timings on rank 0 |
| `MAGI2_LOG_MIN_LSE` | `0` | Log worst-case `min_lse` / `min_sink_gate` with `flash` |

## Benchmark

Measured on 4× DGX Spark (GB10, `sm_121a`) with PyTorch `2.14.1+cu130`, Triton `3.8.0`, SageAttention (`eed55afe`), and a 200GbE RoCE ring (`spark_ring`).

**540p (`896×512`), 12.5 fps, 5.0 s T2V** (`sage2++`, Euler 16 steps, `seed=42`, local NVMe shards):

| Stage | Time / Memory |
| --- | --- |
| Qwen3.5-27B TP=4 load | 5.1 s (12.94 GiB/node) |
| MAGI-2 NVFP4 DiT load | 20.3 s (86.33 GiB/node total) |
| Prompt encode (134 tokens) | 2.8 s |
| 4-node DiT denoising (16 steps) | 313.5 s (step 1: 24.5 s, steady: 19.2–19.4 s/step) |
| Peak CUDA alloc / OS `MemAvailable` | 88.17 GiB/node / 10.9–11.0 GiB/node |
| VAE decode (`TurboVAED` + `EAR_VAE`) | 9.9 s |
| **Total cold end-to-end** | **5m 58s (357.5 s)** |

Note: `sage2++` uses INT8/FP8 quantization (preserving MAGI-2's learned `sinks` gating via `return_lse=True`), so fine details and motion can differ slightly from `flash`.

## Repository Layout

- `magi2_spark/`: 4-node transformer (`model.py`), Triton NVFP4 MoE (`nvfp4_moe.py`), TP=4 Qwen3.5 encoder (`qwen35_tp.py`), BF16 dense sharding (`sharded_dense.py`), collectives (`roce_parallel.py`), fused Triton ops (`chunked_ops.py`), attention dispatch (`attention.py`), FlashAttention shim (`flash_attn_shim.py`).
- `scripts/`: Pre-sharder (`prepare_nvfp4_cluster.py`), 4-node generator (`generate_magi2.py`), rank-0 VAE decoder (`stage_c_decode.py`), end-to-end launcher (`run_magi2.sh`).
- `configs/`: Cluster config template (`cluster.env.example`).
- `benchmarks/`: RoCE ring collective benchmark (`roce_ring_bench.py`).

## License

- **Original files in this repository** (`scripts/prepare_nvfp4_cluster.py`, `scripts/run_magi2.sh`, `magi2_spark/roce_parallel.py`, `magi2_spark/sharded_dense.py`, `magi2_spark/attention.py`, `magi2_spark/flash_attn_shim.py`, `configs/`, `benchmarks/`, documentation): **Apache License 2.0** ([LICENSE](LICENSE)).
- **Files adapted from [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2)** (`magi2_spark/model.py`, `magi2_spark/chunked_ops.py`, `magi2_spark/nvfp4_moe.py`, `magi2_spark/qwen35_tp.py`, `scripts/generate_magi2.py`, `scripts/stage_c_decode.py`): **[MAGI Model Community License Agreement v1.0](LICENSE-MAGI)** (see also [NOTICE](NOTICE)). Non-commercial use only; commercial use (including internal evaluation by for-profit organizations) requires a separate written license from Sand AI (`opensource@sand.ai`); using the model or its outputs to train, fine-tune, or distill other AI models is prohibited without prior written authorization (except non-commercial derivatives based on MAGI-2); subject to Annex 1 Acceptable Use Policy.
