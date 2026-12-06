#!/usr/bin/env bash
# Qwen4-35B-A3B on one DGX Spark with the official llama.cpp CUDA image and ggml-org's Q8_0 GGUF
# (converted by ggml-org from Qwen/Qwen4-35B-A3B bf16).
#
#   MODE=chat  (default) 262K shared KV, 64 slots, MTP 1 draft: 58 tok/s single stream (fastest of all engines),
#              but host memory grows with concurrent MTP slots: keep <= 16 concurrent requests.
#   MODE=batch 262K shared KV, 64 slots, MTP off: knee ~64 streams, ~204 tok/s, 49 tok/s single stream.
#   MODE=1m    1,048,576-token context, 1 slot, MTP 1 draft (1M needle cold prefill: 1,660 s).
set -euo pipefail
MODE=${MODE:-chat}
NAME=${NAME:-llamacpp-qwen4}
PORT=${PORT:-8888}
IMAGE=ghcr.io/ggml-org/llama.cpp@sha256:17fc3f82732424c3c12f015838fdfa1ddf3b61340e11c15872a8685364362df8  # :server-cuda, build b13004 (a105b1924)
REPO=ggml-org/Qwen4-35B-A3B-GGUF
REV=d41263c4956a3c8eaec6b6f3b7139b0f82fb7f2e
G=/root/.cache/huggingface/hub/models--ggml-org--Qwen4-35B-A3B-GGUF/snapshots/$REV

hf download "$REPO" --revision "$REV" \
  Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf \
  Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf mtp-Qwen4-35B-A3B-Q8_0.gguf >/dev/null

MTP=(--spec-type draft-mtp -md "$G/mtp-Qwen4-35B-A3B-Q8_0.gguf" --spec-draft-n-max 1)
case "$MODE" in
  chat)  EXTRA=(-c 262144 -np 64 --kv-unified "${MTP[@]}") ;;
  batch) EXTRA=(-c 262144 -np 64 --kv-unified) ;;
  1m)    EXTRA=(-c 1048576 -np 1 "${MTP[@]}") ;;   # -np 64 at 1M asks for a 58 GB compute buffer and fails
  *) echo "MODE must be chat|batch|1m" >&2; exit 1 ;;
esac

docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --gpus all --ipc=host --network host --ulimit memlock=-1 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  "$IMAGE" -m "$G/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf" --alias Qwen4-35B-A3B \
  --host 0.0.0.0 --port "$PORT" --jinja "${EXTRA[@]}"

echo "waiting for :$PORT ..."
until curl -sf "localhost:$PORT/v1/models" >/dev/null; do
  docker ps -q -f name="^$NAME$" | grep -q . || { docker logs --tail 40 "$NAME"; exit 1; }
  sleep 5
done
echo "ready: MODE=$MODE on :$PORT"
