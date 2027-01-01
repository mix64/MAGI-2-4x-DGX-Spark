#!/usr/bin/env bash
# Unified 4-node MAGI-2 NVFP4 + Qwen3.5-27B (TP=4) runner on 4x DGX Spark:
#   Co-locates Qwen3.5-27B (TP=4, ~12.8 GiB/node) + MAGI-2 NVFP4 DiT (~72.4 GiB/node) across 4 nodes
#   and runs Text/Ref Encode -> 4-node DiT Denoising -> TurboVAED + EAR_VAE Decode in one launch.
#
# Runtime Attention & Solver env vars (all configurable per run):
#   MAGI2_COMM_BACKEND=auto|nccl|spark_ring                (default: auto)
#   MAGI2_RESOLUTION=720p|540p|480p                        (default: 720p; --resolution overrides)
#   MAGI2_ATTN_BACKEND=spark_attn|sage2++|sol_attn2|flash  (default: spark_attn)
#   MAGI2_ATTN_FULL_PREC_LAYERS=0,1,38,39                  (default: 0,1,38,39)
#   MAGI2_MOE_W4A4=1|0                                     (default: 1; native sm_121a W4A4 NVFP4 MoE)
#   MAGI2_MOE_W4A4_WARMUP_STEPS=2                          (default: 2; initial W4A16 steps)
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

CKPT_DIR="$(_abs_path "${CKPT_DIR:-${REPO_DIR}/models/MAGI-2-NVFP4-local}")"
WORK_DIR="$(_abs_path "${WORK_DIR:-${REPO_DIR}/work}")"
TXT_MODEL_PATH="$(_abs_path "${TXT_MODEL_PATH:-${REPO_DIR}/models/Qwen3.5-27B-TP4}")"
TURBO_VAE_PATH="$(_abs_path "${TURBO_VAE_PATH:-${REPO_DIR}/models/MAGI-2-TurboVAED}")"
VAE_MODEL_PATH="$(_abs_path "${VAE_MODEL_PATH:-${REPO_DIR}/models/Wan2.2-TI2V-5B/Wan2.2_VAE.pth}")"
AUDIO_VAE_PATH="$(_abs_path "${AUDIO_VAE_PATH:-${REPO_DIR}/models/EAR_VAE}")"
AUDIO_STATS_PATH="$(_abs_path "${AUDIO_STATS_PATH:-${CKPT_DIR}/audio_latent_stats.safetensors}")"
export MAGI2_SRC="$(_abs_path "${MAGI2_SRC:-${REPO_DIR}/third_party/MAGI-2}")"
export MAGI2_COMM_BACKEND="${MAGI2_COMM_BACKEND:-auto}"
export SPARK_RING_DIR="$(_abs_path "${SPARK_RING_DIR:-}")"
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
RESOLUTION="${MAGI2_RESOLUTION:-720p}"
ASPECT_RATIO="16:9"
FPS="12.5"
SEED="42"
OUTPUT="${WORK_DIR}/output.mp4"
STEPS=""
DECODER="turbo"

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
    --decoder) DECODER="$2"; shift 2 ;;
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
if [[ "$DECODER" != "turbo" && "$DECODER" != "wan" ]]; then
  echo "ERROR: --decoder must be 'turbo' or 'wan' (got: ${DECODER})" >&2
  exit 2
fi
if [[ -z "$PROMPT" && -z "$PROMPT_FILE" ]]; then
  echo "ERROR: Provide --prompt or --prompt-file" >&2
  exit 2
fi

OUTPUT="$(_abs_path "$OUTPUT")"
if [[ -n "$PROMPT_FILE" ]]; then
  PROMPT_FILE="$(_abs_path "$PROMPT_FILE")"
  if [[ ! -f "$PROMPT_FILE" ]]; then
    echo "ERROR: --prompt-file not found: ${PROMPT_FILE}" >&2
    exit 2
  fi
fi
if [[ -n "$IMAGE" ]]; then
  IMAGE="$(_abs_path "$IMAGE")"
  if [[ ! -f "$IMAGE" ]]; then
    echo "ERROR: --image not found: ${IMAGE}" >&2
    exit 2
  fi
fi
if [[ "$REF_GROUPS" != "[]" && "$REF_GROUPS" != "["* ]]; then
  REF_GROUPS="$(_abs_path "$REF_GROUPS")"
  if [[ ! -f "$REF_GROUPS" ]]; then
    echo "ERROR: --reference-groups file not found: ${REF_GROUPS}" >&2
    exit 2
  fi
fi
mkdir -p "$(dirname "$OUTPUT")" "$WORK_DIR"
RUN_ID="$(date +%Y%m%d_%H%M%S)_$$_s${SEED}"
LATENT_PT="${WORK_DIR}/latent_${RUN_ID}.pt"
trap 'rm -f "$LATENT_PT"' EXIT

echo "=== [Stage 1/2: 4-Node MAGI-2 NVFP4 + Qwen3.5-27B TP=4] res=${RESOLUTION}, attn=${MAGI2_ATTN_BACKEND:-spark_attn}, moe_w4a4=${MAGI2_MOE_W4A4:-1}(w=${MAGI2_MOE_W4A4_WARMUP_STEPS:-2}), solver=${MAGI2_SOLVER:-euler}, steps=${EFFECTIVE_STEPS} ==="
ENV_FWD=(
  "MASTER_ADDR=${MASTER_ADDR}"
  "MASTER_PORT=${MASTER_PORT}"
  "MAGI2_SRC=${MAGI2_SRC}"
  "MAGI2_COMM_BACKEND=${MAGI2_COMM_BACKEND}"
  "SPARK_RING_DIR=${SPARK_RING_DIR}"
  "MAGI2_RESOLUTION=${RESOLUTION}"
  "MAGI2_ATTN_BACKEND=${MAGI2_ATTN_BACKEND:-spark_attn}"
  "MAGI2_ATTN_FULL_PREC_LAYERS=${MAGI2_ATTN_FULL_PREC_LAYERS-0,1,38,39}"
  "MAGI2_ATTN_Q_CHUNK=${MAGI2_ATTN_Q_CHUNK:-32768}"
  "MAGI2_ATTN_WARMUP_STEPS=${MAGI2_ATTN_WARMUP_STEPS-}"
  "MAGI2_ATTN_WARMUP_BACKEND=${MAGI2_ATTN_WARMUP_BACKEND:-flash}"
  "MAGI2_SOL1_TAU=${MAGI2_SOL1_TAU:-1.0}"
  "MAGI2_SOL2_BETA=${MAGI2_SOL2_BETA:-1.2}"
  "MAGI2_SOL2_LSE_OFFSET=${MAGI2_SOL2_LSE_OFFSET:-1.18}"
  "MAGI2_SOL2_LIB_DIR=${MAGI2_SOL2_LIB_DIR-}"
  "MAGI2_SPARK_MODE=${MAGI2_SPARK_MODE:-reweight_only}"
  "MAGI2_SPARK_TOPK=${MAGI2_SPARK_TOPK:-0.20}"
  "MAGI2_ATTN_EXTRA_PYTHONPATH=${MAGI2_ATTN_EXTRA_PYTHONPATH-}"
  "MAGI2_MOE_W4A4=${MAGI2_MOE_W4A4:-1}"
  "MAGI2_MOE_W4A4_WARMUP_STEPS=${MAGI2_MOE_W4A4_WARMUP_STEPS:-2}"
  "MAGI2_MOE_W4A4_SKIP_LAYERS=${MAGI2_MOE_W4A4_SKIP_LAYERS-}"
  "MAGI2_MOE_W4A4_LIB=${MAGI2_MOE_W4A4_LIB-}"
  "MAGI2_SOLVER=${MAGI2_SOLVER:-euler}"
  "MAGI2_STEPS=${EFFECTIVE_STEPS}"
  "MAGI2_LOG_MIN_LSE=${MAGI2_LOG_MIN_LSE:-0}"
  "MAGI2_PROFILE=${MAGI2_PROFILE:-0}"
  "MAGI2_ASYNC_DENSE_AG=${MAGI2_ASYNC_DENSE_AG:-1}"
  "MAGI2_MOE_PIPELINE=${MAGI2_MOE_PIPELINE:-1}"
)

ENV_CMD=""
for kv in "${ENV_FWD[@]}"; do
  ENV_CMD+=" $(printf '%q' "$kv")"
done

COMMON_ARGS=(
  --ckpt-dir "$CKPT_DIR"
  --txt-model-path "$TXT_MODEL_PATH"
  --turbo-vae-path "$TURBO_VAE_PATH"
  --vae-model-path "$VAE_MODEL_PATH"
  --audio-vae-path "$AUDIO_VAE_PATH"
  --audio-stats-path "$AUDIO_STATS_PATH"
  --seconds "$SECONDS_LEN"
  --resolution "$RESOLUTION"
  --aspect-ratio "$ASPECT_RATIO"
  --fps "$FPS"
  --seed "$SEED"
  --steps "$EFFECTIVE_STEPS"
  --solver "${MAGI2_SOLVER:-euler}"
  --save-latents "$LATENT_PT"
)

RANK0_EXTRA=()
[[ -n "$PROMPT" ]] && RANK0_EXTRA+=(--prompt "$PROMPT")
[[ -n "$PROMPT_FILE" ]] && RANK0_EXTRA+=(--prompt-file "$PROMPT_FILE")
[[ -n "$IMAGE" ]] && RANK0_EXTRA+=(--image "$IMAGE")
[[ "$REF_GROUPS" != "[]" ]] && RANK0_EXTRA+=(--reference-groups "$REF_GROUPS")

_join_quoted() {
  local out="" a
  for a in "$@"; do out+=" $(printf '%q' "$a")"; done
  printf '%s' "$out"
}

COMMON_STR="$(_join_quoted "${COMMON_ARGS[@]}")"
RANK0_STR="$(_join_quoted "${RANK0_EXTRA[@]}")"

pids=()
for i in 0 1 2 3; do
  node="${NODES[$i]}"
  extra=""
  [[ "$i" -eq 0 ]] && extra="$RANK0_STR"
  ssh "$node" "cd $(printf '%q' "$REPO_DIR") && env RANK=$i${ENV_CMD} $(printf '%q' "$DIT_PY") $(printf '%q' "${REPO_DIR}/scripts/generate_magi2.py")${COMMON_STR}${extra}" &
  pids+=($!)
done

FAIL=0
remaining=("${pids[@]}")
while [[ "${#remaining[@]}" -gt 0 ]]; do
  if ! wait -n "${remaining[@]}"; then
    FAIL=1
    for p in "${pids[@]}"; do
      kill "$p" 2>/dev/null || true
    done
    for p in "${pids[@]}"; do
      wait "$p" 2>/dev/null || true
    done
    break
  fi
  next_rem=()
  for p in "${remaining[@]}"; do
    if kill -0 "$p" 2>/dev/null; then
      next_rem+=("$p")
    fi
  done
  remaining=("${next_rem[@]}")
done
if [[ "$FAIL" -ne 0 ]]; then
  exit "$FAIL"
fi

echo "=== [Stage 2/2: Isolated VAE Decode on rank 0 (UMA-safe)] ==="
"$DIT_PY" "${REPO_DIR}/scripts/stage_c_decode.py" \
  --latents "$LATENT_PT" \
  --decoder "$DECODER" \
  --turbo-vae-path "$TURBO_VAE_PATH" \
  --vae-model-path "$VAE_MODEL_PATH" \
  --audio-vae-path "$AUDIO_VAE_PATH" \
  --audio-stats-path "$AUDIO_STATS_PATH" \
  --output "$OUTPUT"

echo "=== Done: ${OUTPUT} ==="
