"""Compare the name second pass at reasoning_effort="minimal" with thinking ON (no effort field = what runs
when the server answers HTTP 400 to the field), measured on the FULL filter, on synthetic samples only.

Per run and mode it records two things:
  model_missed - names still present after the name model alone ran on the raw text (second pass only)
  full_leaked  - names still present in the final PresidioRedactor.redact() output (Presidio + second pass)
Modes alternate inside each repetition so server cache state affects both the same way.
Results are appended to a JSON-lines file as they come in, then summarised.

Set EFFORT_COMPARE_FULL_ONLY=1 to measure only the full filter.
Usage: <python> effort_compare.py <sample> <seeds, e.g. 8 or 1-60> <reps> <results.jsonl>"""
import json
import os
import sys
import time
import collections

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests", "data"))
from hermes_pii import names_llm as N          # noqa: E402
from hermes_pii.redactor import PresidioRedactor  # noqa: E402
import log_samples as S                         # noqa: E402

sample, seeds_arg, reps, out_path = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
a, _, b = seeds_arg.partition("-")
seeds = range(int(a), int(b or a) + 1)
MODES = ("minimal", "thinking_on")
FULL_ONLY = os.environ.get("EFFORT_COMPARE_FULL_ONLY") == "1"  # skip the model-only pass (halves the time)


def make_client(mode):
    client = N.LocalNameClient()
    if mode == "thinking_on":  # same requests as after a 400: no effort field, full token budget
        client._effort_rejected[client.current_model()] = float("inf")
    return client


redactor = PresidioRedactor("en", "en_core_web_sm", 0.4, name_second_pass=False)
with open(out_path, "a") as sink:
    for seed in seeds:
        raw, people = S.SAMPLES[sample](seed)
        text = S.as_tool_output(raw)
        people = [p for p in people if p in text]
        for rep in range(reps):
            for mode in MODES:
                record = {"sample": sample, "seed": seed, "rep": rep, "mode": mode, "names": len(people)}
                started = time.perf_counter()
                try:
                    if not FULL_ONLY:
                        sp = N.NameSecondPass(make_client(mode), max_chars=4000)
                        model_only = sp.apply(text)
                        record["model_missed"] = sum(p in model_only for p in people)
                        record["model_stats"] = {k: sp.stats[k] for k in ("calls", "thinking_fallbacks",
                                                                          "reasoning_tokens", "completion_tokens")}
                    redactor._second_pass = N.NameSecondPass(make_client(mode), max_chars=4000)
                    final = redactor.redact(text)
                    record["full_leaked"] = sum(p in final for p in people)
                    record["fail_closed"] = False
                except N.LocalNameModelUnavailable:
                    record["fail_closed"] = True
                    record["full_leaked"] = 0  # nothing is released when the filter fails closed
                record["seconds"] = round(time.perf_counter() - started, 2)
                sink.write(json.dumps(record) + "\n")
                sink.flush()

rows = [json.loads(line) for line in open(out_path)]
rows = [r for r in rows if r["sample"] == sample and r["seed"] in seeds]
for mode in MODES:
    mine = [r for r in rows if r["mode"] == mode]
    runs = len(mine)
    print(mode, json.dumps({
        "runs": runs, "names": sum(r["names"] for r in mine),
        "model_missed_names": sum(r.get("model_missed", 0) for r in mine),
        "runs_with_model_miss": sum(1 for r in mine if r.get("model_missed", 0)),
        "full_leaked_names": sum(r["full_leaked"] for r in mine),
        "runs_with_full_leak": sum(1 for r in mine if r["full_leaked"]),
        "fail_closed": sum(r["fail_closed"] for r in mine),
        "mean_seconds_per_run": round(sum(r["seconds"] for r in mine) / max(runs, 1), 2),
    }))
