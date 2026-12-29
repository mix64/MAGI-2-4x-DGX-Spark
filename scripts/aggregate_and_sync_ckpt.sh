#!/usr/bin/env bash
# Aggregate per-node EXL3 shards into shared storage from rank 0 ONLY (single-writer pattern)
# AND sync shared metadata/dense/static files to ranks 1..3 local NVMe directories so Stage B
# can run entirely from local NVMe on all 4 nodes.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
if [[ -f "${REPO_DIR}/cluster.env" ]]; then
  # shellcheck disable=SC1091
  source "${REPO_DIR}/cluster.env"
fi

_abs_path() {
  local p="$1"
  [[ "$p" = /* ]] && printf '%s' "$p" || printf '%s/%s' "$REPO_DIR" "${p#./}"
}

LOCAL_DIR="$(_abs_path "${LOCAL_DIR:-${CKPT_DIR:-${REPO_DIR}/models/MAGI-2-EXL3-6.13bpw}}")"
POOL_DIR="$(_abs_path "${POOL_DIR:-${AGGREGATE_DIR:-${REPO_DIR}/shared_models/MAGI-2-EXL3-6.13bpw}}")"
read -r -a NODES <<< "${CLUSTER_NODES:-node-1 node-2 node-3 node-4}"
if [[ "${#NODES[@]}" -lt 4 ]]; then
  echo "ERROR: CLUSTER_NODES must contain 4 hostnames (got ${#NODES[@]})" >&2
  exit 2
fi

echo "=== [1/3] Syncing shared metadata/static/dense files from rank 0 -> ranks 1..3 local NVMe ==="
for i in 1 2 3; do
  node="${NODES[$i]}"
  echo "  -> ${node}:${LOCAL_DIR}"
  ssh "$node" "mkdir -p $(printf '%q' "$LOCAL_DIR")"
  rsync -av --include="quant_plan.json" \
            --include="LICENSE" \
            --include="NOTICE" \
            --include="README.md" \
            --include="assets/***" \
            --include="audio_latent_stats.safetensors" \
            --include="model-00001-of-00041.safetensors" \
            --include="model-00002-of-00041.safetensors" \
            --include="model-00003-of-00041.safetensors" \
            --include="model-00040-of-00041.safetensors" \
            --include="model-00041-of-00041.safetensors" \
            --include="dense_layer_*.safetensors" \
            --exclude="*" \
            "${LOCAL_DIR}/" "${node}:${LOCAL_DIR}/"
done

echo "=== [2/3] Aggregating complete checkpoint into ${POOL_DIR} from ${NODES[0]} (single writer) ==="
mkdir -p "$POOL_DIR"
# Rank 0 local files (plan, static, dense, moe_*_rank0)
rsync -av "${LOCAL_DIR}/" "${POOL_DIR}/"
# Pull ranks 1..3 MoE shards via rank 0 so only one node writes to shared storage
for i in 1 2 3; do
  node="${NODES[$i]}"
  echo "  <- pulling rank${i} MoE shards from ${node} into ${POOL_DIR}"
  rsync -av --include="moe_layer_*_rank${i}.safetensors" --exclude="*" \
        "${node}:${LOCAL_DIR}/" "${POOL_DIR}/"
done

echo "=== [3/3] Verifying checkpoint completeness ==="
du -sh --apparent-size "$POOL_DIR"
MISSING=0
for f in LICENSE NOTICE quant_plan.json audio_latent_stats.safetensors \
         model-00001-of-00041.safetensors model-00002-of-00041.safetensors \
         model-00003-of-00041.safetensors model-00040-of-00041.safetensors \
         model-00041-of-00041.safetensors; do
  if [[ ! -f "${POOL_DIR}/${f}" ]]; then
    echo "MISSING static file: ${f}" >&2
    MISSING=$((MISSING + 1))
  fi
done
for L in $(seq -w 2 37); do
  if [[ ! -f "${POOL_DIR}/dense_layer_${L}.safetensors" ]]; then
    echo "MISSING dense shard: dense_layer_${L}.safetensors" >&2
    MISSING=$((MISSING + 1))
  fi
  for r in 0 1 2 3; do
    if [[ ! -f "${POOL_DIR}/moe_layer_${L}_rank${r}.safetensors" ]]; then
      echo "MISSING MoE shard: moe_layer_${L}_rank${r}.safetensors" >&2
      MISSING=$((MISSING + 1))
    fi
  done
done
if [[ "$MISSING" -ne 0 ]]; then
  echo "ERROR: Incomplete checkpoint aggregation (${MISSING} expected files missing)" >&2
  exit 1
fi
echo "Verified all 144 MoE shards, 36 dense shards, and 9 required static/metadata files."
