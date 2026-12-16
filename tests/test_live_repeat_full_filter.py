"""Repeat-run regression on the FULL filter (Presidio + name second pass) against the REAL local model.

Opt-in, never in the default run:
    HERMES_PII_LIVE_REPEAT=1 [HERMES_PII_REPEAT_N=10] [HERMES_PII_REPEAT_RESULTS=/path/results.jsonl] \\
        pytest tests/test_live_repeat_full_filter.py

The name model is stochastic (same request, same seed: it sometimes returns one name fewer). What must
never happen is a name in the final output, so each repetition asserts ``redact()`` output holds no name
(or fails closed). The model-only misses are only recorded (results file), not asserted.

Cases (synthetic samples only):
  env_dump seed 8 - Presidio alone already masks both names; the name model's misses are invisible here.
  env_dump seed 1 - Presidio alone leaves both names; the name model is the only line of defence.
"""
import json
import os
import sys

import pytest

from hermes_pii import names_llm
from hermes_pii.names_llm import LocalNameModelUnavailable, NameSecondPass
from hermes_pii.redactor import PresidioRedactor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "data"))
import log_samples  # noqa: E402

CASES = [("env_dump", 8), ("env_dump", 1)]


@pytest.mark.skipif(os.environ.get("HERMES_PII_LIVE_REPEAT") != "1",
                    reason="opt-in live test against the real model server")
@pytest.mark.parametrize("name,seed", CASES)
def test_full_filter_never_leaks_over_repeated_runs(real_name_client, name, seed):
    reps = int(os.environ.get("HERMES_PII_REPEAT_N", "10"))
    results = os.environ.get("HERMES_PII_REPEAT_RESULTS", "")
    raw, people = log_samples.SAMPLES[name](seed)
    text = log_samples.as_tool_output(raw)
    people = [p for p in people if p in text]
    assert people
    redactor = PresidioRedactor("en", "en_core_web_sm", 0.4, name_second_pass=False)
    leaks = 0
    for rep in range(reps):
        record = {"case": f"{name}/{seed}", "rep": rep, "names": len(people), "effort": names_llm.REASONING_EFFORT}
        only = NameSecondPass(real_name_client(), max_chars=4000)
        try:
            record["model_missed"] = sum(p in only.apply(text) for p in people)
            redactor._second_pass = NameSecondPass(real_name_client(), max_chars=4000)
            final = redactor.redact(text)
            record["full_leaked"] = sum(p in final for p in people)
        except LocalNameModelUnavailable:
            record["full_leaked"] = 0  # fail-closed: nothing is released
            record["fail_closed"] = True
        leaks += record["full_leaked"]
        if results:
            with open(results, "a") as sink:
                sink.write(json.dumps(record) + "\n")
    assert leaks == 0, f"{leaks} name(s) leaked through the full filter in {reps} runs of {name}/{seed}"
