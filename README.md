# Qwen4-35B-A3B on one DGX Spark (GB10): vLLM vs SGLang vs llama.cpp vs TensorRT-LLM

Serving Qwen's own `Qwen/Qwen4-35B-A3B-FP8` on a **single** DGX Spark (GB10, `sm_121`) with
**official engine images only**, finding each engine's concurrency knee, and tuning past the
published recipes with the community's Spark findings. Same harness and test shapes as the
other playbooks in this series.

**Companion repos (same hardware, same test shapes):**
- https://github.com/tsarihan/qwen4-35b-a3b-fp8-dgx-spark-gb10-playbook (same model on the third-party TensorFold engine)
- https://github.com/tsarihan/qwen3.8-27b-dgx-spark-gb10-playbook
- https://github.com/tsarihan/qwen3.8-flash-next-fp8-2x-dgx-spark-playbook
- https://github.com/tsarihan/glm-5.3-flash-fp4-local-1m-2x-dgx-spark-playbook

© 2026 Tom Sarihan, Desnet AI LLC. Apache-2.0 (see `LICENSE`, `NOTICE`).

*Author accounts: GitHub [@tsarihan](https://github.com/tsarihan), Hugging Face [@tomsarihan](https://huggingface.co/tomsarihan). The Hugging Face account `tsarihan` is a different person and is unrelated to this work.*

> **Status:** throughput ladders, NIAH and the 1M needle are measured on all engines that run.
> **SWE-bench Pro (40) is pending** until the x86 scoring box is back (it cannot be run on the
> ARM Spark under QEMU 8.2, see the [TensorFold playbook, Finding 4](https://github.com/tsarihan/qwen4-35b-a3b-fp8-dgx-spark-gb10-playbook#4-swe-bench-pro-cannot-be-run-on-the-spark-under-qemu-82)).

---

## The short version

| | **vLLM tuned** | vLLM throughput | SGLang MTP1 | llama.cpp Q8_0 | *TensorFold (ref.)* |
|---|---|---|---|---|---|
| script | `serve-vllm.sh` | `PROFILE=throughput` | `serve-sglang.sh` | `serve-llamacpp.sh` | [other repo](https://github.com/tsarihan/qwen4-35b-a3b-fp8-dgx-spark-gb10-playbook) |
| provenance | official image + Qwen FP8 | same | official image + Qwen FP8 | official image + ggml-org GGUF | ⚠️ third-party engine |
| single stream (512 tok) | 46–48 tok/s | 32 tok/s | 47.6 tok/s | **58 tok/s** (MTP1) | 79 tok/s |
| **knee** (TTFT p50 still < 5 s) | **128 streams → 786 tok/s** | **256 → 829 tok/s** | 32 → 407 tok/s | 16 → 118 tok/s (MTP1)<br>64 → 204 tok/s (MTP off) | 5 slots → 184 tok/s |
| peak aggregate (queueing) | 872 tok/s @512 | 833 @512 | 470 @128 | 207 @128 (MTP off) | — |
| prefill to 245K | 3.5–3.8k tok/s | — | 3.2–3.9k tok/s ¹ | 1.0–1.2k tok/s | 3.4–4.1k tok/s |
| NIAH 5/5 at 4K/32K/131K/245K | ✅ | — | ✅ ¹ | ✅ | ✅ |
| **1M needle** (1,043,900 tok), cold | ✅ **370 s** | — | ❌ host OOM | ✅ 1,660 s | ✅ 545 s |
| 1M needle, cached prefix | 0.5 s | — | — | 0.5 s | 0.8 s |

¹ measured on the `mem 0.75 + MTP 3` SGLang config (same memory pool as MTP1).
TensorRT-LLM: **no Qwen4-35B-A3B support yet** (see [Finding 6](#6-tensorrt-llm-not-supported-yet)).

**The one thing to take away:** the published GB10 recipes leave **2.6×** on the table. Three
flags that the Spark community found, all in the official vLLM image, take the same weights from
a knee of 287 tok/s @32 to **786 tok/s @128**, raise single-stream from 36 to 47 tok/s, and cut
the cold 1M prefill from 403 s to 370 s:

```
--moe-backend marlin                                   # FP8 block-scaled experts: +20% at 128 streams vs auto
--speculative-config '{"method":"mtp","num_speculative_tokens":1,...}'   # recipe default is 3
--engram-config '{"disk_offload":true}'                # PLE n-gram table from NVMe: KV 1.5M -> 3.65M tokens
--async-scheduling-depth 3
```

---

## Reproducibility — everything is pinned

| component | pin |
|---|---|
| Model (vLLM, SGLang) | [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) @ `4d35041f` (57 GiB) |
| Model (llama.cpp) | [`ggml-org/Qwen4-35B-A3B-GGUF`](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) @ `d41263c4`, `Q8_0` (3 shards, 49 GB) + `mtp-Qwen4-35B-A3B-Q8_0.gguf`; converted from `Qwen/Qwen4-35B-A3B` @ `849378c8` (`.src_sha`) |
| vLLM | `vllm/vllm-openai:qwen4` = `sha256:63a160da…d286`, vLLM `0.1.dev26393+gf247de72b`, torch 2.14.0+cu132 |
| SGLang | `lmsysorg/sglang:qwen4` = `sha256:a574b8c4…cbd`, SGLang `0.5.24.dev1+gcd1dc28`, torch 2.14.1+cu130 |
| llama.cpp | `ghcr.io/ggml-org/llama.cpp:server-cuda` = `sha256:17fc3f82…df8`, build `b13004` (`a105b1924`, 35 commits after the `qwen4_moe` support [PR #33626](https://github.com/ggml-org/llama.cpp/pull/33626)) |
| TensorRT-LLM | `nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc5` = `sha256:f3b53b04…8c61` (latest at test time; does not load the model) |
| KV cache | fp8 (vLLM: also `indexer_kv_dtype fp8`; SGLang: `--qsa-indexer-dtype fp8_e4m3`); llama.cpp default f16 |
| Host | DGX Spark GB10 (121 GiB unified), driver `580.173.02`, kernel `6.17.0-1032-nvidia` |

Full digests are in the scripts. **Tags are not pins**: `:qwen4` and `:server-cuda` move.

## Sources and provenance

| component | source | first-party? |
|---|---|---|
| FP8 weights | [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | ✅ Qwen |
| GGUF | [`ggml-org/Qwen4-35B-A3B-GGUF`](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) (automatic conversion by ggml-org) | ✅ llama.cpp maintainers, from Qwen's bf16 |
| vLLM image + GB10 recipe | Docker Hub `vllm/vllm-openai`, [recipes.vllm.ai](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) | ✅ vLLM project |
| SGLang image + cookbook | Docker Hub `lmsysorg/sglang`, [SGLang cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.md) | ✅ SGLang project |
| llama.cpp image | `ghcr.io/ggml-org/llama.cpp` | ✅ ggml-org |
| TensorRT-LLM image | NGC `nvcr.io/nvidia/tensorrt-llm/release` | ✅ NVIDIA |
| Tests | `scripts/qwen4_tests.py`; 1M needle document from the [GLM 1M playbook](https://github.com/tsarihan/glm-5.3-flash-fp4-local-1m-2x-dgx-spark-playbook) | ✅ this series |

No patches, no custom builds, no third-party quantizations. Every flag used is a stock flag of
the pinned image.

---

## Quick start

```bash
git clone https://github.com/tsarihan/qwen4-35b-a3b-fp8-official-engines-dgx-spark-playbook
cd qwen4-35b-a3b-fp8-official-engines-dgx-spark-playbook/scripts

./serve-vllm.sh                       # recommended: PROFILE=tuned, :8888, 1,048,576 context
# PROFILE=throughput ./serve-vllm.sh  # MTP off: best above ~128 concurrent streams
# PROFILE=recipe ./serve-vllm.sh      # the published GB10 recipe, for comparison
# ./serve-sglang.sh                   # PROFILE=mtp1|mtp0|recipe
# ./serve-llamacpp.sh                 # MODE=chat|batch|1m

python3 qwen4_tests.py sweep 1,2,4,8,16,32,64,128      # the ladder
python3 qwen4_tests.py niah 4096,32768,131072,245000
git clone https://github.com/tsarihan/glm-5.3-flash-fp4-local-1m-2x-dgx-spark-playbook
python3 glm-5.3-flash-fp4-local-1m-2x-dgx-spark-playbook/scripts/needle.py gen 16120   # 1,043,900 Qwen4 tokens, sha256 7af81140…
python3 qwen4_tests.py needle1m needle-1m.txt
```

All ladders: unique prompt per stream, 512 output tokens, temperature 0, streaming, thinking on
(the model's default). Aggregate = total output tokens / wall time of the batch.

**Before you start:** keep ≥ 10 GB disk free, have the weights on the Spark's own NVMe (the PLE
table is read from disk on every step with `disk_offload`), and run a memory watchdog. GB10 tends
to freeze rather than OOM-kill under memory pressure; every harness script here stops its
container below 6 GiB `MemAvailable`, and that watchdog fired four times during this work.

---

## Results

### vLLM: the knee moves from 16 to 128 streams

Aggregate tok/s by concurrent streams. All tuned rows: gmu 0.75, `engram disk_offload`,
`async-scheduling-depth 3`.

| config | KV pool | 1 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | decode |
|---|---|---|---|---|---|---|---|---|---|---|
| recipe, gmu 0.75, MTP 3 | 0.74M | 36.1 | 119.9 | **189.7** | 188.4 | 197.3 | 205.3 | | | — |
| recipe, gmu 0.82, MTP 3 | 1.52M | 36.5 | 123.0 | 191.3 | **286.8** | 288.4 | 301.3 | | | 38.8 |
| auto MoE, MTP 1 | 3.65M | 42.0 | 147.2 | 196.7 | 306.3 | 457.9 | 660.4 | | | 42.1 |
| marlin, MTP 2 | 3.58M | 42.5 | 188.6 | 258.5 | 390.0 | 549.8 | 636.5 | | | 44.4 |
| **marlin, MTP 1 (tuned)** | 3.65M | **47.5** | **196.8** | **294.9** | **397.6** | **583.4** | **795.2** | | | **47.1** |
| marlin, MTP 1 (repeat run) | 3.65M | 46.1 | 193.8 | 287.7 | 403.4 | 580.1 | **786.4** | 795.7 | 871.7 | 46.1 |
| marlin, MTP off (throughput) | 4.26M | 32.2 | 151.8 | 230.0 | 346.2 | 464.9 | 645.3 / 622.3 | **829.2** | 832.7 | 32.2 |

TTFT p50 (short prompts) for the tuned config: 0.17 s @1, 0.67 s @32, 2.2 s @128, 3.7 s @256
(but max 104 s: requests start queueing), 104 s @512. MTP off at 256: p50 3.3 s, max 5.4 s.

Knee = the last step before aggregate flattens or TTFT jumps to queueing. Run-to-run spread on
the repeated config was 1–3%.

### SGLang

`--max-running-requests 64` on the MTP 1 / MTP off rows, 48 on the MTP 3 row; the scheduler
caps it lower from the Mamba/GDN state pool (54 with MTP 1, 41 with MTP 3).

| config | KV pool | 1 | 8 | 16 | 32 | 64 | 128 | decode |
|---|---|---|---|---|---|---|---|---|
| cookbook, mem 0.60, MTP 3 | 0.57M | 29.1 | **160.6** | 160.7 | 188.4 | 185.7 | 188.1 | — |
| mem 0.75, MTP 3 | 2.12M | 39.3 | 159.1 | 231.3 | **347.3** | 347.7 | 360.5 | 40.5 |
| **mem 0.75, MTP 1** | 2.09M | **47.6** | 185.6 | 271.5 | **406.7** | 428.7 | 470.4 | **45.0** |
| mem 0.75, MTP off | 2.51M | 33.0 | 159.4 | 244.0 | 359.8 | **527.5** | 534.4 | 32.8 |

### llama.cpp (Q8_0 GGUF, 262K unified KV, 64 slots)

| config | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | decode |
|---|---|---|---|---|---|---|---|---|---|
| MTP 3 drafts (default) | 49.9 | 61.2 | 51.0 | 69.6 | 114.5 | watchdog stop | | | — |
| **MTP 1 draft** | **58.1** | 79.0 | 98.7 | 77.7 | 117.5 | 177.5 | watchdog stop | | — |
| MTP off | 49.2 | 66.7 | 91.8 | 128.4 | 98.9 | 139.1 | **204.2** | 206.5 | 49.7 |

TTFT p50 is 0.36 s for one stream but 1.5–7 s as soon as several requests arrive together.

### Long context

| engine / config | 4K | 32K | 131K | 245K | 1M cold | 1M cached |
|---|---|---|---|---|---|---|
| vLLM tuned | 5/5 · 1.2 s | 5/5 · 8.7 s | 5/5 · 35.1 s | 5/5 · 67.2 s (3,642 tok/s) | ✅ 369.9 s (2,822 tok/s) | 0.5 s |
| vLLM recipe (gmu 0.82) | 5/5 · 1.1 s | 5/5 · 9.8 s | 5/5 · 39.2 s | 5/5 · 75.4 s (3,247 tok/s) | ✅ 403.2 s (2,589 tok/s) | 0.8 s |
| SGLang mem 0.75 MTP 3 | 5/5 · 1.1 s | 5/5 · 10.4 s | 5/5 · 36.2 s | 5/5 · 64.8 s (3,780 tok/s) | ❌ host OOM (3 attempts) | — |
| llama.cpp MTP 1, 1 slot | 5/5 · 22.0 s ² | 5/5 · 28.1 s | 5/5 · 118.8 s | 5/5 · 243.9 s (1,004 tok/s) | ✅ 1,660.5 s (629 tok/s) | 0.5 s |

5/5 = all five needles (10/30/50/70/90% depth) recovered. Times are TTFT. ² first request after
boot includes warm-up. Both 1M passes recovered both passphrases (at 3% and 96% depth).

Raw JSON for every row is in `results/raw/`, cleaned run logs in `results/logs/`.

---

## Findings

### 1. The published GB10 recipes cap concurrency through memory, not compute

Both recipes size the KV pool conservatively for GB10's unified memory. vLLM's gmu 0.75 leaves a
0.74M-token pool, knee at 16 streams; SGLang's mem 0.60 leaves 0.57M tokens and
`max_running_requests=11`, knee at 8. Raising the fraction (0.82 / 0.75) moves both knees to 32.
Moving the ~20 GB PLE n-gram table out of memory (vLLM `--engram-config '{"disk_offload":true}'`)
does more than any fraction change: 3.65M tokens of KV at gmu 0.75. Others measured its decode
cost at ~1.5%; it was not ablated separately here.

### 2. MTP depth: 1 draft for latency, none for peak throughput, never the default 3

Both recipes default to 3 draft tokens. On this model the second and third drafts are rarely
accepted (mean acceptance length 1.7 with one draft, 2.0 with two, ~2.15 with three), and the
verify cost grows with each:

- vLLM: MTP 1 beats MTP 2 at every concurrency and MTP off up to 128 streams.
- Above ~128 streams MTP off wins (829 vs 796 tok/s at 256, with a much lower TTFT tail):
  the GPU is busy anyway and drafts only add verify work.
- SGLang shows the same order: MTP 1 best to 32 streams, MTP off best at 64+.
- llama.cpp: 1 draft is 16% faster single-stream than 3.

### 3. `--moe-backend marlin` for Qwen's FP8 checkpoint

The official FP8 checkpoint uses 128×128 block-scaled expert weights. vLLM's `auto` choice is
markedly slower on GB10 than Marlin: 660 vs 795 tok/s at 128 streams, 42.0 vs 47.5 tok/s single.
(`flashinfer_cutlass` rejects the block-scaled weights, per LowKey88's notes; not re-tested here.)

### 4. SGLang cannot prefill a 1M-token prompt on one Spark

NIAH to 245K is clean, but every 1M attempt ran the host out of memory part-way through the
prefill, after ~370–420K tokens: mem 0.75 (kernel OOM kill after a 70-minute stall), mem 0.67
with 4K chunks, and mem 0.67 with the radix cache disabled (`MemAvailable` fell from 31 GiB to
4 GiB in two minutes; watchdog stop). mem 0.60 cannot hold 1M tokens at all (0.57M-token pool).
SGLang's own fix for unified memory, `--ple-offload-backend file`, refuses to start on GB10:

```
ValueError: --ple-offload-backend file needs a device that reads pageable host memory (GB10, or a
discrete GPU with HMM on the open kernel modules). This device reports it does not; use
--ple-offload-backend pinned.
```

(The help text names GB10 as a supported device; inside the container the device attribute
reads as unsupported.) For 1M context on one Spark, use vLLM.

### 5. llama.cpp: fastest single stream, weakest batching

- **Single stream:** 58 tok/s with one MTP draft, the best single-stream number of any official
  engine here (vLLM tuned: 47.5).
- **Batching:** aggregate tops out near 200 tok/s, and TTFT jumps to seconds as soon as requests
  overlap.
- **Memory grows with concurrent MTP slots:** with MTP on, host memory fell to 5 GiB at 32
  streams (MTP 3) and 1 GiB at 64 streams (MTP 1) before the watchdog stopped it. MTP off
  survived 128.
- **Context sizing:** `-c 1048576 -np 64` fails to start (it asks for a 58 GB compute buffer);
  serve 1M with `-np 1`.
- **Prefill:** about 1.0–1.2k tok/s, a third of vLLM's, so the cold 1M needle takes 28 minutes.

### 6. TensorRT-LLM: not supported yet

TensorRT-LLM v1.4.0rc5 (latest at test time) registers only the Qwen4 Flash Next architecture
(`Qwen4ExpFor*`); `Qwen4MoeForConditionalGeneration` support exists only as a draft PR,
[NVIDIA/TensorRT-LLM#23389](https://github.com/NVIDIA/TensorRT-LLM/pull/23389) (opened
2026-12-04), which targets GB300 and RTX PRO 6000. Tried anyway with the official image
(`nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc5` = `sha256:f3b53b04…8c61`, `trtllm-serve
Qwen/Qwen4-35B-A3B-FP8`); it downloads the checkpoint and fails at executor creation:

```
ValueError: The checkpoint you are trying to load has model type `qwen4_moe` but Transformers does not recognize this architecture.
[TRT-LLM] [E] [executor] Failed to initialize executor on rank 0 during executor_creation: KeyError: 'qwen4_moe'
```

Full log: `results/logs/trtllm-1.4.0rc5.log`. Re-test when #23389 lands in a release.

### 7. Which engine for what

| need | use |
|---|---|
| agents / many users on one Spark | **vLLM tuned** (knee 128, TTFT < 2.5 s) |
| batch jobs, > 128 concurrent | vLLM `PROFILE=throughput` |
| 1M-token documents | vLLM tuned (370 s cold, 0.5 s cached) |
| one user, lowest latency | llama.cpp `MODE=chat` (58 tok/s), or TensorFold if third-party engines are OK (79 tok/s) |
| SGLang shops | `serve-sglang.sh` MTP 1, prompts ≤ 245K |

---

## Credits: community tuning this builds on

The tuning came from other Spark owners' published work, re-measured here on official bits:

- [tonyd2wild/Qwen4-35B-A3B-DGX-Spark](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark): MTP 0/1/3 sweep (MTP 1 best), `engram disk_offload`.
- [LowKey88/Qwen4-35B-A3B-NVFP4-DGX-Spark](https://github.com/LowKey88/Qwen4-35B-A3B-NVFP4-DGX-Spark): `--moe-backend marlin` for the official FP8 checkpoint, `--async-scheduling-depth 3`.
- [Classmethod: SGLang on DGX Spark](https://dev.classmethod.jp/en/articles/dgx-spark-qwen4-35b-a3b-first-touch/): SGLang MTP on/off at concurrency, 1M OOM at 0.65.
- [allsmartllm](https://allsmartllm.com/en/engineering/qwen4-35b-a3b-dgx-spark/) and [smfworks/qwen4-dgx-spark](https://github.com/smfworks/qwen4-dgx-spark): memory watchdogs, MTP 1, GB10 freeze behaviour.
- vLLM [GB10 recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) and the SGLang [cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.md): the baselines.

## Repository layout

```
scripts/serve-vllm.sh        PROFILE=tuned|throughput|recipe
scripts/serve-sglang.sh      PROFILE=mtp1|mtp0|recipe
scripts/serve-llamacpp.sh    MODE=chat|batch|1m
scripts/qwen4_tests.py       decode | prefix | sweep | niah | needle1m (works against all three engines)
scripts/harness/             the exact unattended runners used (bench.sh, long.sh, matrix-*.sh)
scripts/litellm-route.yaml   gateway route
results/raw/                 every JSON result
results/logs/                cleaned run logs, OOM traces, boot failures
docs/JOURNEY.md              what was tried, in order, including the dead ends
```
