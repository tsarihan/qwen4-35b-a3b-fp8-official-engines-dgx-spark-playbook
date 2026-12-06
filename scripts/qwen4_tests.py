"""Playbook tests (same shapes as tsarihan's *-dgx-spark-playbook repos) against one OpenAI-compatible server.

usage:
  python3 qwen4_tests.py decode                     # probe.py decode: long answer, short prompt
  python3 qwen4_tests.py prefix [TARGET_TOKENS]     # probe.py bigtxt + prefix: same big prompt twice, TTFT A/B
  python3 qwen4_tests.py sweep 1,2,4,5              # concurrency ladder, unique prompt per stream, 512 out, temp 0
  python3 qwen4_tests.py niah 4096,32768,131072,245000   # 5 needles at 10/30/50/70/90% depth
  python3 qwen4_tests.py needle1m FILE              # tsarihan's scripts/needle.py document (2 passphrases), cold + cached

env: API (default http://localhost:8888), MODEL (default Qwen4-35B-A3B), TAG (result file suffix)
"""
import json, os, random, statistics, sys, threading, time, urllib.request

API = os.environ.get("API", "http://localhost:8888")
MODEL = os.environ.get("MODEL", "Qwen4-35B-A3B")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)


def save(name, obj):
    p = os.path.join(OUT, f"{name}-{os.environ.get('TAG', 'run')}.json")
    json.dump(obj, open(p, "w"), indent=1)
    print(f"[saved {os.path.basename(p)}]")


def tokenize(text):
    # vLLM/SGLang take "prompt" and return "count"; llama.cpp takes "content" and returns only "tokens"
    req = urllib.request.Request(API + "/tokenize", json.dumps({"model": MODEL, "prompt": text, "content": text}).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    return d["count"] if "count" in d else len(d["tokens"])


def stream(prompt, max_tokens, thinking=None, temperature=0.0):
    """-> dict(ttft, first, end, out_tokens, reasoning_tokens, prompt_tokens, content, reasoning, error)"""
    body = {"model": MODEL, "max_tokens": max_tokens, "temperature": temperature, "stream": True,
            "stream_options": {"include_usage": True}, "messages": [{"role": "user", "content": prompt}]}
    if thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": thinking}
    req = urllib.request.Request(API + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time(); res = {"ttft": None, "out_tokens": 0, "prompt_tokens": None, "content": "", "reasoning": "", "error": None}
    try:
        with urllib.request.urlopen(req, timeout=7200) as r:
            for line in r:
                if not line.startswith(b"data:") or b"[DONE]" in line:
                    continue
                d = json.loads(line[5:])
                if d.get("usage"):
                    res["out_tokens"] = d["usage"]["completion_tokens"]
                    res["prompt_tokens"] = d["usage"]["prompt_tokens"]
                    res["reasoning_tokens"] = d["usage"].get("completion_tokens_details", {}).get("reasoning_tokens", 0)
                for ch in d.get("choices") or []:
                    piece = (ch.get("delta") or {}).get("content") or ""
                    think = (ch.get("delta") or {}).get("reasoning_content") or (ch.get("delta") or {}).get("reasoning") or ""
                    if piece or think:
                        if res["ttft"] is None:
                            res["ttft"] = time.time() - t0; res["first"] = res["ttft"]
                    res["content"] += piece; res["reasoning"] += think
    except Exception as e:  # noqa: BLE001
        res["error"] = repr(e)[:200]
    res["end"] = time.time() - t0
    return res


def decode():
    prompt = ("Write a detailed engineering essay (at least 1500 words) about how speculative decoding works in "
              "mixture-of-experts language models, covering draft/verify loops, acceptance rates, and batching effects.")
    r = stream(prompt, 2048)
    if r["ttft"] is None:
        print(f"decode: failed | error={r['error']}")
        return save("decode", {"model": MODEL, **r})
    dt = r["end"] - r["ttft"]
    ans = r["out_tokens"] - r["reasoning_tokens"]
    print(f"decode: {r['out_tokens']} tokens ({ans} answer + {r['reasoning_tokens']} reasoning) in {dt:.1f}s = "
          f"{r['out_tokens']/max(dt, .01):.1f} tok/s | ttft {r['ttft']:.2f}s | error={r['error']}")
    save("decode", {"model": MODEL, **r})


PARA = ("The quick brown fox jumps over the lazy dog while the committee reviews the quarterly appendix on "
        "distributed inference scheduling. Every sentence in this document is filler text used only to occupy "
        "context space consistently across repeated runs. ")


def prefix(target=160000):
    text = (PARA * (target * 4 // len(PARA) + 1))[:target * 4 + 4000]
    text += ("\n\nThe verification code mentioned once in this document is ZEBRA-FACET-2210.\n"
             "Question: what is the verification code mentioned in this document? Answer with the code only.")
    rows = []
    for i in (1, 2):
        r = stream(text, 64, thinking=False)
        found = "ZEBRA-FACET-2210" in r["content"]
        rows.append({"pass": i, "ttft_s": r["ttft"], "total_s": r["end"], "prompt_tokens": r["prompt_tokens"],
                     "prefill_tps": (r["prompt_tokens"] or 0) / max(r["ttft"], .01), "code_found": found, "error": r["error"]})
        print(f"prefix pass {i}: ttft={r['ttft']:.1f}s total={r['end']:.1f}s prompt_tokens={r['prompt_tokens']} "
              f"code_found={found} answer={r['content'].strip()[:40]!r}")
    if rows[0]["ttft_s"] and rows[1]["ttft_s"]:
        print(f"cache speedup: {rows[0]['ttft_s']/rows[1]['ttft_s']:.1f}x")
    save("prefix", {"model": MODEL, "target_tokens": target, "rows": rows})


def sweep(levels):
    rows = []
    for conc in levels:
        nonce = f"{time.time_ns()}"
        res = [None] * conc
        def one(i):
            p = (f"Stream {i} of {conc}, run {nonce}. Write a detailed technical explanation of how a "
                 f"{['hash table','B-tree','write-ahead log','garbage collector','TCP congestion window'][i % 5]} "
                 f"works, with trade-offs.")
            res[i] = stream(p, 512)
        ts = [threading.Thread(target=one, args=(i,)) for i in range(conc)]
        t0 = time.time(); [t.start() for t in ts]; [t.join() for t in ts]; wall = time.time() - t0
        ok = [r for r in res if not r["error"]]
        row = {"concurrency": conc, "success": len(ok), "failed": conc - len(ok),
               "errors": [r["error"] for r in res if r["error"]], "wall_s": wall,
               "ttft_mean_s": statistics.mean(r["ttft"] for r in ok) if ok else None,
               "ttft_p50_s": statistics.median(r["ttft"] for r in ok) if ok else None,
               "ttft_max_s": max(r["ttft"] for r in ok) if ok else None,
               "out_tokens_total": sum(r["out_tokens"] for r in ok),
               "out_tokens_mean": statistics.mean(r["out_tokens"] for r in ok) if ok else None,
               "prompt_tokens_mean": statistics.mean(r["prompt_tokens"] for r in ok) if ok else None,
               "per_stream_decode_tps": statistics.mean(r["out_tokens"] / max(r["end"] - r["first"], .01) for r in ok) if ok else None,
               "aggregate_tps": sum(r["out_tokens"] for r in ok) / max(max(r["end"] for r in ok) - min(r["first"] - r["ttft"] for r in ok), .01) if ok else None}
        rows.append(row)
        print(f"conc {conc:>2}: ok {row['success']}/{conc} ttft p50 {row['ttft_p50_s']:.2f}s max {row['ttft_max_s']:.2f}s | "
              f"per-stream {row['per_stream_decode_tps']:.1f} tok/s | aggregate {row['aggregate_tps']:.1f} tok/s"
              + (f" | errors {row['errors']}" if row["errors"] else ""))
    save("sweep", {"model": MODEL, "max_tokens": 512, "rows": rows})


SUBJ = ["Inventory audit", "Cache line", "Shipment batch", "Memory page", "Kernel thread", "Disk sector",
        "Network packet", "Ledger entry", "Checkpoint frame", "Sensor sample"]
VERB = ["verified against", "committed to", "flushed from", "migrated into", "compacted under", "rehashed beside",
        "archived with", "spooled through", "validated by", "rotated past"]
OBJ = ["the primary journal", "the standby ledger", "the cold-store volume", "the quorum log", "the staging buffer",
       "the replica set", "the manifest table", "the audit chain", "the rolling snapshot", "the parity stripe"]
TAIL = ["no anomalies observed.", "checksums matched on first pass.", "latency remained nominal.",
        "all counters stayed within tolerance.", "no operator action required.", "retention policy applied cleanly.",
        "sequence numbers continuous.", "parity bits intact."]
LABELS = [("vault authorization code", .10), ("emergency bypass phrase", .30), ("cold storage locker id", .50),
          ("relay handshake token", .70), ("archive retrieval key", .90)]
WORDS = ["AMBER", "KESTREL", "COBALT", "HERON", "VERMILION", "OTTER", "JADE", "LYNX", "CRIMSON", "FALCON"]


def build(n, seed=20261029):
    """Numbered-record filler with one IMPORTANT FACT at each label's depth; needles are stable for a given seed."""
    rng = random.Random(seed)
    vals = [f"{rng.choice(WORDS)}-{rng.choice(WORDS)}-{rng.randrange(1000, 9999)}" for _ in LABELS]
    needles = dict(zip([l for l, _ in LABELS], vals))
    out = ["SYSTEM LOG BEGIN - routine batch reconciliation, deterministic replay.\n"]
    for i in range(n):
        parts = [f"Record {i}:"]
        for _ in range(rng.randint(2, 3)):
            parts.append(f"{rng.choice(SUBJ)} {i:05d}-{rng.randrange(97):02d} {rng.choice(VERB)} {rng.choice(OBJ)}; {rng.choice(TAIL)}")
        out.append(" ".join(parts) + "\n")
        for (label, d), val in zip(LABELS, vals):
            if i == round(d * n):
                out.append(f"IMPORTANT FACT: the {label} is {val}.\n")
    out.append("SYSTEM LOG END.\n\nSeveral IMPORTANT FACTs were stated above. List every one of them, each on its own "
               "line, in the exact form '<label>: <value>'. Output only those lines, nothing else.\n")
    return "".join(out), needles


def niah(contexts):
    per_rec = tokenize(build(200)[0]) / 200
    results = []
    for target in contexts:
        n_rec = int(target / per_rec)
        text, needles = build(n_rec)
        n = tokenize(text)
        for _ in range(4):                             # land within a few hundred tokens of the target
            if abs(n - target) < 600:
                break
            n_rec += int((target - n) / per_rec)
            text, needles = build(n_rec); n = tokenize(text)
        r = stream(text, 2048)
        found = {f"{l}@{d:.2f}": v in r["content"] for l, d in LABELS for v in [needles[l]]}
        k = sum(found.values())
        row = {"target": target, "prompt_tokens": r["prompt_tokens"], "ttft_s": r["ttft"],
               "prefill_tps": (r["prompt_tokens"] or 0) / max(r["ttft"] or .01, .01),
               "completion_tokens": r["out_tokens"], "reasoning_tokens": r["reasoning_tokens"],
               "decode_tps": r["out_tokens"] / max(r["end"] - r["first"], .01) if r["first"] else None,
               "total_s": r["end"], "needles_found": f"{k}/{len(LABELS)}", "all_found": k == len(LABELS),
               "per_needle": found, "answer_head": r["content"].strip()[:200], "error": r["error"]}
        results.append(row)
        print(f"niah {target:>6}: prompt {r['prompt_tokens']} tok | ttft {r['ttft']:.1f}s ({row['prefill_tps']:.0f} tok/s) | "
              f"needles {row['needles_found']} | error={r['error']}")
        if k < len(LABELS):
            print("   answer:", r["content"].strip()[:300].replace("\n", " | "))
    save("niah", {"model": MODEL, "base_url": API, "needles": len(LABELS), "results": results})


def needle1m(path):
    sys.path.insert(0, os.path.join(HERE, "glm-5.3-flash-fp4-local-1m-2x-dgx-spark-playbook", "scripts"))
    import re
    import needle  # the playbook's own module: same NEEDLE_A/B, NEEDLE_RE
    text = open(path).read()
    n = tokenize(text)
    print(f"exact prompt tokens: {n:,}")
    rows = []
    for tag in ("1-cold", "2-cached"):
        r = stream(text, 256)
        ans = r["content"] + r["reasoning"]
        a, b = "VERMILION-OTTER-4471" in ans, "COBALT-HERON-9038" in ans
        rows.append({"pass": tag, "prompt_tokens": r["prompt_tokens"] or n, "ttft_s": r["ttft"], "total_s": r["end"],
                     "prefill_tps": (r["prompt_tokens"] or n) / max(r["ttft"] or .01, .01),
                     "needleA_3pct": a, "needleB_96pct": b, "completion_tokens": r["out_tokens"],
                     "answer_tail": r["content"].strip()[-300:], "error": r["error"]})
        print(f"pass {tag}: ttft={r['ttft'] or float('nan'):.1f}s total={r['end'] or float('nan'):.1f}s | needleA(3%)={'PASS' if a else 'FAIL'} "
              f"needleB(96%)={'PASS' if b else 'FAIL'} | error={r['error']}")
        print("   answer tail:", r["content"].strip()[-200:].replace("\n", " | "))
    save("needle-1m", {"model": MODEL, "prompt_tokens": n, "rows": rows})


if __name__ == "__main__":
    cmd = sys.argv[1]
    a = sys.argv[2:]
    if cmd == "decode": decode()
    elif cmd == "prefix": prefix(int(a[0]) if a else 160000)
    elif cmd == "sweep": sweep([int(x) for x in a[0].split(",")] if a else [1, 2, 4, 5])
    elif cmd == "niah": niah([int(x) for x in a[0].split(",")] if a else [4096, 32768, 131072, 245000])
    elif cmd == "needle1m": needle1m(a[0])
    else: sys.exit(__doc__)
