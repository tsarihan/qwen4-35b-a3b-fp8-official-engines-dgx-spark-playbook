# Results

- `raw/results-vllm/`: vLLM recipe runs (gmu 0.75 and 0.82, MTP 3): ladders, NIAH, 1M needle, decode, the exact command (`vllm-cmd.json`).
- `raw/results-sglang/`: SGLang cookbook (mem 0.60) and mem 0.75 MTP 3 ladders, NIAH, decode.
- `raw/results-tune/`: the tuning matrix, tag = engine-config:
  - `vt-*` vLLM tuned variants (`marlin`/`auto` MoE backend, `mtp0/1/2`, `-x512` = ladder to 512)
  - `st-*` SGLang mem 0.75 MTP 0/1
  - `lc-*` llama.cpp Q8_0 MTP 0/1/3. The MTP 1/3 ladders were cut by the memory watchdog, so only
    `results/logs/results-tune-matrix.log` has their numbers; their `decode-*.json` record the failed request.
- `raw/results-long/`: NIAH 4K-245K and the 1M needle for vLLM tuned (`vt-marlin-mtp1`) and llama.cpp (`lc-q8-mtp1-262k`, `lc-q8-mtp1-1m`).
- `logs/`: the harness output for every matrix, watchdog stops, SGLang 1M OOM traces
  (`Prefill batch` lines up to the stall), the SGLang `--ple-offload-backend file` boot failure, TensorRT-LLM attempt.

Ladder rows: `concurrency`, `ttft_p50/max`, `per_stream_tps`, `aggregate_tps`, one unique prompt per stream, 512 output tokens.
