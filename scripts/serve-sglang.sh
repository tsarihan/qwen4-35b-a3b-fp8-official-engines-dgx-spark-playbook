#!/usr/bin/env bash
# Qwen4-35B-A3B-FP8 on one DGX Spark with the official SGLang image and Qwen's own FP8 weights.
#
#   PROFILE=mtp1    (default) knee 32 streams, 407 tok/s, 47.6 tok/s single stream
#   PROFILE=mtp0    MTP off: knee 64 streams, 528 tok/s, 33 tok/s single stream
#   PROFILE=recipe  SGLang cookbook DGX Spark FP8 settings (mem 0.60, NEXTN 3/1/4): knee 8, ~160 tok/s
#
# Keep prompts <= ~245K tokens: a 1M-token prefill ran the host out of memory at every setting we tried.
set -euo pipefail
PROFILE=${PROFILE:-mtp1}
NAME=${NAME:-sglang-qwen4}
PORT=${PORT:-8888}
IMAGE=lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd  # tag :qwen4, SGLang 0.5.24.dev1+gcd1dc28
MODEL=Qwen/Qwen4-35B-A3B-FP8
REV=4d35041fcd017a5608bd83bb65388757919d029c

case "$PROFILE" in
  mtp1)   EXTRA=(--mem-fraction-static 0.75 --max-running-requests 64
                 --speculative-algorithm NEXTN --speculative-num-steps 1 --speculative-eagle-topk 1 --speculative-num-draft-tokens 2) ;;
  mtp0)   EXTRA=(--mem-fraction-static 0.75 --max-running-requests 64) ;;
  recipe) EXTRA=(--mem-fraction-static 0.60
                 --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4) ;;
  *) echo "PROFILE must be mtp1|mtp0|recipe" >&2; exit 1 ;;
esac

# pin: fetch the exact revision, then make sure the offline cache resolves "main" to it
hf download "$MODEL" --revision "$REV" >/dev/null
REF="$HOME/.cache/huggingface/hub/models--${MODEL/\//--}/refs/main"
[ "$(cat "$REF" 2>/dev/null)" = "$REV" ] || { mkdir -p "$(dirname "$REF")"; printf %s "$REV" > "$REF"; }

docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --gpus all --ipc=host --network host --shm-size 32g --ulimit memlock=-1 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" -e HF_HUB_OFFLINE=1 \
  "$IMAGE" sglang serve --model-path "$MODEL" --served-model-name Qwen4-35B-A3B \
  --host 0.0.0.0 --port "$PORT" --trust-remote-code --tp-size 1 \
  --qsa-indexer-dtype fp8_e4m3 --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 --reasoning-parser auto --tool-call-parser auto \
  "${EXTRA[@]}"

echo "waiting for :$PORT ..."
until curl -sf "localhost:$PORT/v1/models" >/dev/null; do
  docker ps -q -f name="^$NAME$" | grep -q . || { docker logs --tail 40 "$NAME"; exit 1; }
  sleep 10
done
docker logs "$NAME" 2>&1 | grep -oE "max_total_num_tokens=[0-9]+|max_running_requests=[0-9]+" | tail -2
echo "ready: PROFILE=$PROFILE on :$PORT"
