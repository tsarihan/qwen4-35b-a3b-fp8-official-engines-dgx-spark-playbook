# How this was measured, in order (2026-12-05 / 06, one DGX Spark)

1. **vLLM, official GB10 recipe** (`vllm/vllm-openai:qwen4`, gmu 0.75, fp8 KV, MTP 3). Ladder knee at
   16 streams, 190 tok/s: the KV pool was only 0.74M tokens, so ~20 requests filled it.
   Raising gmu to 0.82 doubled the pool (1.52M) and moved the knee to 32 (287 tok/s). NIAH 5/5 to 245K,
   1M needle cold 403 s.
2. **SGLang, official cookbook** (`lmsysorg/sglang:qwen4`, mem 0.60, NEXTN 3/1/4). Knee at 8 streams
   (`max_running_requests=11`). mem 0.75 moved it to 32 (347 tok/s). NIAH 5/5 to 245K.
3. **SGLang 1M needle, three attempts, all host OOM:** mem 0.75 (stalled ~70 min after ~420K tokens,
   then kernel OOM kill), mem 0.67 + 4K chunks (watchdog at ~370K), mem 0.67 + `--disable-radix-cache`
   (31 GiB -> 4 GiB available in two minutes, watchdog). mem 0.60 cannot hold 1M tokens.
4. **Community research.** Six Spark write-ups pointed at the same levers: MTP 1 instead of 3, Marlin
   MoE for the FP8 checkpoint, async scheduling depth 3, PLE table on disk. See README credits.
5. **llama.cpp** (`ghcr.io/ggml-org/llama.cpp:server-cuda` b13004, ggml-org Q8_0 + MTP sidecar).
   First boot at `-c 1048576 -np 64` failed (58 GB compute buffer); 262K x 64 slots booted.
   With MTP on, the memory watchdog stopped it at 32 (MTP 3) and 64 (MTP 1) streams.
6. **Tuning matrix** (scripts/harness/matrix-ladder*.sh): 4 vLLM variants, 3 SGLang variants with
   `--ple-offload-backend file` (rejected on GB10), then SGLang MTP 1 / MTP off, then vLLM tuned to 512 streams.
   vLLM tuned: knee 128 streams, 786-795 tok/s.
7. **Long context on the winners** (scripts/harness/matrix-long.sh): vLLM tuned NIAH 5/5 to 245K, 1M cold
   370 s; llama.cpp 1-slot NIAH 5/5, 1M cold 1,660 s.
8. **TensorRT-LLM**: no released support (draft PR #23389); official image tried, see README Finding 6.

Not done: SWE-bench Pro 40 (needs the x86 scoring box), a separate ablation of
`--async-scheduling-depth` and `engram disk_offload` (they were always applied together).
