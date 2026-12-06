#!/bin/bash
# Community-informed tuning matrix for Qwen4-35B-A3B-FP8 on one GB10. Official images + official weights only.
cd "$(dirname "$0")/.."   # = scripts/
VIMG=vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
SIMG=lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd
mkdir -p $HOME/.cache/ple-offload
DOCK=(--gpus all --ipc=host --network host --ulimit memlock=-1 -v $HOME/.cache/huggingface:/root/.cache/huggingface -e HF_HUB_OFFLINE=1)
VBASE=(${DOCK[@]} -v $HOME/.cache/vllm-qwen4:/root/.cache/vllm -e VLLM_USE_RUST_FRONTEND=1 $VIMG
  Qwen/Qwen4-35B-A3B-FP8 --served-model-name Qwen4-35B-A3B --host 0.0.0.0 --port 8888
  --trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 --max-model-len auto
  --gpu-memory-utilization 0.75 --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8
  --engram-config '{"disk_offload":true}' --async-scheduling-depth 3
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4)
MTP1='{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}'
MTP2='{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}'
SBASE=(${DOCK[@]} --shm-size 32g -v $HOME/.cache/ple-offload:/ple $SIMG
  sglang serve --model-path Qwen/Qwen4-35B-A3B-FP8 --served-model-name Qwen4-35B-A3B --host 0.0.0.0 --port 8888
  --trust-remote-code --tp-size 1 --mem-fraction-static 0.75 --max-running-requests 64
  --qsa-indexer-dtype fp8_e4m3 --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer
  --mamba-ssm-dtype bfloat16 --reasoning-parser auto --tool-call-parser auto)

LIMG=ghcr.io/ggml-org/llama.cpp@sha256:17fc3f82732424c3c12f015838fdfa1ddf3b61340e11c15872a8685364362df8   # b13004 (a105b1924)
G=/root/.cache/huggingface/hub/models--ggml-org--Qwen4-35B-A3B-GGUF/snapshots/d41263c4956a3c8eaec6b6f3b7139b0f82fb7f2e
LBASE=(${DOCK[@]} $LIMG -m $G/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf --alias Qwen4-35B-A3B --host 0.0.0.0 --port 8888
  -c 262144 -np 64 --kv-unified --jinja)
LMTP=(--spec-type draft-mtp -md $G/mtp-Qwen4-35B-A3B-Q8_0.gguf)

run() { echo "=== $1 $(date +%T)"; harness/bench.sh "$@"; }
LADDER=1,2,4,8,16,32,64,128,256,512 run vt-marlin-mtp1-x512 "${VBASE[@]}" --moe-backend marlin --speculative-config "$MTP1"
LADDER=128,256,512 run vt-marlin-mtp0-x512 "${VBASE[@]}" --moe-backend marlin
run st-mtp1 "${SBASE[@]}" --speculative-algorithm NEXTN --speculative-num-steps 1 --speculative-eagle-topk 1 --speculative-num-draft-tokens 2
run st-mtp0 "${SBASE[@]}"
echo MATRIXDONE
