#!/usr/bin/env bash
# Qwen4-35B-A3B-FP8 on one DGX Spark with the official vLLM image and Qwen's own FP8 weights.
#
#   PROFILE=tuned      (default) best latency/throughput balance: knee 128 streams, 786 tok/s, 46-48 tok/s single
#   PROFILE=throughput MTP off: knee 256 streams, 829 tok/s, but 32 tok/s single stream
#   PROFILE=recipe     recipes.vllm.ai GB10 settings (gmu 0.75, MTP 3), for comparison: knee 16, ~190 tok/s
#
# Serves an OpenAI-compatible API on :8888 as "Qwen4-35B-A3B", 1,048,576-token context.
set -euo pipefail
PROFILE=${PROFILE:-tuned}
NAME=${NAME:-vllm-qwen4}
PORT=${PORT:-8888}
IMAGE=vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286  # tag :qwen4, vLLM 0.1.dev26393+gf247de72b
MODEL=Qwen/Qwen4-35B-A3B-FP8
REV=4d35041fcd017a5608bd83bb65388757919d029c

mtp() { echo "{\"method\":\"mtp\",\"num_speculative_tokens\":$1,\"index_share_for_mtp_iteration\":true}"; }

case "$PROFILE" in
  tuned)      EXTRA=(--gpu-memory-utilization 0.75 --engram-config '{"disk_offload":true}' --moe-backend marlin
                     --async-scheduling-depth 3 --speculative-config "$(mtp 1)") ;;
  throughput) EXTRA=(--gpu-memory-utilization 0.75 --engram-config '{"disk_offload":true}' --moe-backend marlin
                     --async-scheduling-depth 3) ;;
  recipe)     EXTRA=(--gpu-memory-utilization 0.75 --speculative-config "$(mtp 3)") ;;
  *) echo "PROFILE must be tuned|throughput|recipe" >&2; exit 1 ;;
esac

# weights must be on local NVMe: with disk_offload the PLE n-gram table is read from disk every step
# pin: fetch the exact revision, then make sure the offline cache resolves "main" to it
hf download "$MODEL" --revision "$REV" >/dev/null
REF="$HOME/.cache/huggingface/hub/models--${MODEL/\//--}/refs/main"
[ "$(cat "$REF" 2>/dev/null)" = "$REV" ] || { mkdir -p "$(dirname "$REF")"; printf %s "$REV" > "$REF"; }

docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --gpus all --ipc=host --network host --ulimit memlock=-1 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" -v "$HOME/.cache/vllm-qwen4:/root/.cache/vllm" \
  -e HF_HUB_OFFLINE=1 -e VLLM_USE_RUST_FRONTEND=1 \
  "$IMAGE" "$MODEL" --served-model-name Qwen4-35B-A3B --host 0.0.0.0 --port "$PORT" \
  --trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 --max-model-len auto \
  --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  "${EXTRA[@]}"

echo "waiting for :$PORT ..."
until curl -sf "localhost:$PORT/v1/models" >/dev/null; do
  docker ps -q -f name="^$NAME$" | grep -q . || { docker logs --tail 40 "$NAME"; exit 1; }
  sleep 10
done
docker logs "$NAME" 2>&1 | grep -E "GPU KV cache size" | tail -1
echo "ready: PROFILE=$PROFILE on :$PORT"
