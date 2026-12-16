"""Batch run of the DEV name second pass on synthetic log-like tool outputs (invented data).
Counts thinking-off runaways, thinking-on fallbacks that recovered, fail-closed, and names caught.
Usage: <python> runaway_batch.py <sample> <first_seed> <last_seed>"""
import sys, time, json
sys.dont_write_bytecode = True
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests", "data"))
from hermes_pii import names_llm as N
import log_samples as S

name, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
finishes = []
_orig = N._http_json
def spy(url, body=None, timeout=None):
    out = _orig(url, body, timeout)
    if body is not None:
        finishes.append((body.get("reasoning_effort"), body["max_tokens"], out["choices"][0].get("finish_reason"),
                         (out.get("usage") or {}).get("completion_tokens")))
    return out
N._http_json = spy

tot = {"samples": 0, "runaways_off": 0, "fallbacks": 0, "fallbacks_ok": 0, "fail_closed": 0,
       "names": 0, "names_caught": 0, "posts": 0, "seconds": 0.0, "max_posts_per_sample": 0}
per = []
for seed in range(a, b + 1):
    raw, people = S.SAMPLES[name](seed)
    text = S.as_tool_output(raw)
    people = [p for p in people if p in text]
    sp = N.NameSecondPass(N.LocalNameClient(), max_chars=4000)
    before = len(finishes); t = time.perf_counter()
    try:
        out = sp.apply(text); failed = False
    except N.LocalNameModelUnavailable:
        out, failed = text, True
    secs = time.perf_counter() - t
    calls = finishes[before:]
    tot["samples"] += 1
    tot["runaways_off"] += sum(1 for e, m, f, c in calls if e == N.REASONING_EFFORT and f == "length")
    tot["fallbacks"] += sp.stats["thinking_fallbacks"]; tot["fallbacks_ok"] += sp.stats["thinking_fallbacks_ok"]
    tot["fail_closed"] += failed
    tot["names"] += len(people); tot["names_caught"] += 0 if failed else sum(p not in out for p in people)
    tot["posts"] += len(calls); tot["seconds"] += secs
    tot["max_posts_per_sample"] = max(tot["max_posts_per_sample"], len(calls))
    if sp.stats["thinking_fallbacks"] or failed:
        per.append(f"seed={seed} calls={[(e, m, f, c) for e, m, f, c in calls]} secs={secs:.1f} failed={failed} "
                   f"caught={0 if failed else sum(p not in out for p in people)}/{len(people)}")
tot["seconds"] = round(tot["seconds"], 1)
print(name, json.dumps(tot))
for line in per:
    print("  ", line)
