#!/usr/bin/env bash
# End-to-end 3-stage MAGI-2 runner on 4x DGX Spark (UMA-safe process isolation):
#   Stage A (rank 0, magi2-te-venv)  : Qwen3.5-27B + optional VAE/EAR_VAE condition encoding -> exits
#   Stage B (4 nodes, magi2-venv)    : 4-node RoCE + EXL3 mixed-bit + layer-sharded BF16 DiT -> exits
#   Stage C (rank 0, magi2-venv)     : TurboVAED + EAR_VAE decode -> output .mp4 -> exits
#
# Runtime Attention & Solver env vars (all configurable per run):
#   MAGI2_ATTN_BACKEND=sage2++|flash               (default: sage2++; flash = no attention acceleration)
#   MAGI2_ATTN_FULL_PREC_LAYERS=0,1,38,39          (default: 0,1,38,39)
#   MAGI2_SOLVER=euler|ab2                         (default: euler; ab2 = optional 2nd-order Adams-Bashforth)
#   MAGI2_STEPS=16|12|10                           (default: 16; use 12 or 10 with optional ab2; --steps overrides)
#   MAGI2_ATTN_Q_CHUNK=32768                       (default: 32768)
#   MAGI2_ASYNC_DENSE_AG=1|0                       (default: 1)
#   MAGI2_MOE_PIPELINE=1|0                         (default: 1)
#   MAGI2_LOG_MIN_LSE=0|1                          (default: 0)
#   MAGI2_PROFILE=0|1                              (default: 0)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
if [[ -f "${REPO_DIR}/cluster.env" ]]; then
  # shellcheck disable=SC1091
  source "${REPO_DIR}/cluster.env"
fi

_abs_path() {
  local p="$1"
  [[ -z "$p" ]] && { printf ''; return; }
  [[ "$p" = /* ]] && printf '%s' "$p" || printf '%s/%s' "$REPO_DIR" "${p#./}"
}

CKPT_DIR="$(_abs_path "${CKPT_DIR:-${REPO_DIR}/models/MAGI-2-EXL3-6.13bpw}")"
WORK_DIR="$(_abs_path "${WORK_DIR:-${REPO_DIR}/work}")"
TXT_MODEL_PATH="$(_abs_path "${TXT_MODEL_PATH:-${REPO_DIR}/models/Qwen3.5-27B}")"
TURBO_VAE_PATH="$(_abs_path "${TURBO_VAE_PATH:-${REPO_DIR}/models/MAGI-2-TurboVAED}")"
VAE_MODEL_PATH="$(_abs_path "${VAE_MODEL_PATH:-${REPO_DIR}/models/Wan2.2-TI2V-5B/Wan2.2_VAE.pth}")"
AUDIO_VAE_PATH="$(_abs_path "${AUDIO_VAE_PATH:-${REPO_DIR}/models/EAR_VAE}")"
AUDIO_STATS_PATH="$(_abs_path "${AUDIO_STATS_PATH:-${CKPT_DIR}/audio_latent_stats.safetensors}")"
export MAGI2_SRC="$(_abs_path "${MAGI2_SRC:-${REPO_DIR}/third_party/MAGI-2}")"
export MAGI2_COMM_BACKEND="${MAGI2_COMM_BACKEND:-auto}"
export SPARK_RING_DIR="$(_abs_path "${SPARK_RING_DIR:-}")"
TE_PY="$(_abs_path "${TE_PY:-${REPO_DIR}/.venv-te/bin/python}")"
DIT_PY="$(_abs_path "${DIT_PY:-${REPO_DIR}/.venv-dit/bin/python}")"
MASTER_ADDR="${MASTER_ADDR:?Set MASTER_ADDR in cluster.env or environment (rank 0 bootstrap IP)}"
if [[ "$MASTER_ADDR" == "YOUR_RANK0_IP" ]]; then
  echo "ERROR: Set MASTER_ADDR to your actual rank 0 IP/hostname in cluster.env" >&2
  exit 2
fi
MASTER_PORT="${MASTER_PORT:-29580}"
read -r -a NODES <<< "${CLUSTER_NODES:-node-1 node-2 node-3 node-4}"
if [[ "${#NODES[@]}" -lt 4 ]]; then
  echo "ERROR: CLUSTER_NODES must contain 4 hostnames (got ${#NODES[@]})" >&2
  exit 2
fi

PROMPT=""
PROMPT_FILE=""
IMAGE=""
REF_GROUPS="[]"
SECONDS_LEN="5.0"
RESOLUTION="540p"
ASPECT_RATIO="16:9"
FPS="12.5"
SEED="42"
OUTPUT="${WORK_DIR}/output.mp4"
STEPS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prompt) PROMPT="$2"; shift 2 ;;
    --prompt-file) PROMPT_FILE="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --reference-groups) REF_GROUPS="$2"; shift 2 ;;
    --seconds) SECONDS_LEN="$2"; shift 2 ;;
    --resolution) RESOLUTION="$2"; shift 2 ;;
    --aspect-ratio) ASPECT_RATIO="$2"; shift 2 ;;
    --fps) FPS="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

EFFECTIVE_STEPS="${STEPS:-${MAGI2_STEPS:-16}}"
if [[ ! "$EFFECTIVE_STEPS" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: steps (--steps / MAGI2_STEPS) must be a positive integer (got: ${EFFECTIVE_STEPS})" >&2
  exit 2
fi
if [[ ! "$SEED" =~ ^-?[0-9]+$ ]]; then
  echo "ERROR: --seed must be an integer (got: ${SEED})" >&2
  exit 2
fi
if [[ ! "$SECONDS_LEN" =~ ^[0-9]+([.][0-9]+)?$ ]] || [[ "$SECONDS_LEN" =~ ^0+([.]0+)?$ ]]; then
  echo "ERROR: --seconds must be a positive number (got: ${SECONDS_LEN})" >&2
  exit 2
fi
EXTRA_B=""
[[ -n "$STEPS" ]] && EXTRA_B="--steps $(printf '%q' "$STEPS")"

mkdir -p "$WORK_DIR"
RUN_ID="$(date +%Y%m%d_%H%M%S)_$$_s${SEED}"
COND_PT="${WORK_DIR}/cond_${RUN_ID}.pt"
LATENT_PT="${WORK_DIR}/latent_${RUN_ID}.pt"

echo "=== [Stage A] Encoding conditions (rank 0, isolated process) ==="
STAGE_A_ARGS=(
  --seconds "$SECONDS_LEN"
  --resolution "$RESOLUTION"
  --aspect-ratio "$ASPECT_RATIO"
  --fps "$FPS"
  --seed "$SEED"
  --reference-groups "$REF_GROUPS"
  --txt-model-path "$TXT_MODEL_PATH"
  --vae-model-path "$VAE_MODEL_PATH"
  --audio-vae-path "$AUDIO_VAE_PATH"
  --audio-stats-path "$AUDIO_STATS_PATH"
  --output "$COND_PT"
)
[[ -n "$PROMPT" ]] && STAGE_A_ARGS+=(--prompt "$PROMPT")
[[ -n "$PROMPT_FILE" ]] && STAGE_A_ARGS+=(--prompt-file "$PROMPT_FILE")
[[ -n "$IMAGE" ]] && STAGE_A_ARGS+=(--image "$IMAGE")
"$TE_PY" "${REPO_DIR}/scripts/stage_a_encode.py" "${STAGE_A_ARGS[@]}"

echo "=== [Stage B] 4-node DiT denoising (backend=${MAGI2_ATTN_BACKEND:-sage2++}, solver=${MAGI2_SOLVER:-euler}, steps=${STEPS:-${MAGI2_STEPS:-16}}) ==="
ENV_FWD=(
  "MASTER_ADDR=${MASTER_ADDR}"
  "MASTER_PORT=${MASTER_PORT}"
  "MAGI2_SRC=${MAGI2_SRC}"
  "MAGI2_COMM_BACKEND=${MAGI2_COMM_BACKEND}"
  "SPARK_RING_DIR=${SPARK_RING_DIR}"
  "MAGI2_ATTN_BACKEND=${MAGI2_ATTN_BACKEND:-sage2++}"
  "MAGI2_ATTN_FULL_PREC_LAYERS=${MAGI2_ATTN_FULL_PREC_LAYERS-0,1,38,39}"
  "MAGI2_ATTN_Q_CHUNK=${MAGI2_ATTN_Q_CHUNK:-32768}"
  "MAGI2_SOLVER=${MAGI2_SOLVER:-euler}"
  "MAGI2_STEPS=${MAGI2_STEPS:-16}"
  "MAGI2_LOG_MIN_LSE=${MAGI2_LOG_MIN_LSE:-0}"
  "MAGI2_PROFILE=${MAGI2_PROFILE:-0}"
  "MAGI2_ASYNC_DENSE_AG=${MAGI2_ASYNC_DENSE_AG:-1}"
  "MAGI2_MOE_PIPELINE=${MAGI2_MOE_PIPELINE:-1}"
)

ENV_CMD=""
for kv in "${ENV_FWD[@]}"; do
  ENV_CMD+=" $(printf '%q' "$kv")"
done

pids=()
for i in 0 1 2 3; do
  node="${NODES[$i]}"
  ssh "$node" "cd $(printf '%q' "$REPO_DIR") && env RANK=$i${ENV_CMD} $(printf '%q' "$DIT_PY") $(printf '%q' "${REPO_DIR}/scripts/stage_b_denoise.py") --ckpt-dir $(printf '%q' "$CKPT_DIR") --cond $(printf '%q' "$COND_PT") --output $(printf '%q' "$LATENT_PT") ${EXTRA_B}" &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

echo "=== [Stage C] Decoding video + audio (rank 0, isolated process) ==="
"$DIT_PY" "${REPO_DIR}/scripts/stage_c_decode.py" \
  --latents "$LATENT_PT" \
  --turbo-vae-path "$TURBO_VAE_PATH" \
  --vae-model-path "$VAE_MODEL_PATH" \
  --audio-vae-path "$AUDIO_VAE_PATH" \
  --audio-stats-path "$AUDIO_STATS_PATH" \
  --output "$OUTPUT"

echo "=== Done: ${OUTPUT} ==="
