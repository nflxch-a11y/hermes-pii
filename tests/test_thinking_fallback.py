"""Lowest-thinking first attempt with a capped budget; on an unusable answer ONE retry at low effort.

Call accounting (default retries=1), per chunk:
  attempt 1: reasoning_effort=minimal, max_tokens=FIRST_ATTEMPT_MAX_TOKENS (3000), seed
             [+ at most one no-effort POST if the server answers HTTP 400]
  attempt 2: reasoning_effort=low, max_tokens=RETRY_MAX_TOKENS (3000), seed + 1 (never the server default "high")
  -> worst case 3 POSTs; if attempt 2 does not parse: bad_output (fail-closed).
"""
import io
import json
import logging
import os
import sys
import urllib.error

import pytest

from hermes_pii import names_llm
from hermes_pii.names_llm import FIRST_ATTEMPT_MAX_TOKENS, LocalNameModelUnavailable, NameSecondPass

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "data"))
import log_samples  # noqa: E402

URL = "http://localhost:1235/v1"
EMPTY = {k: [] for k in names_llm.KINDS}
RUNAWAY = '{"person":[],"business":[],"product":[],"place":[],"other":["HERMES","HERMES","HERMES","HER'


def _resp(content, finish="stop"):
    return {"choices": [{"message": {"content": content}, "finish_reason": finish}],
            "usage": {"completion_tokens": 7}}


def _ok(**kinds):
    return _resp(json.dumps(dict(EMPTY, **kinds)))


def _http_error(code):
    err = urllib.error.HTTPError(URL + "/chat/completions", code, "err", {}, io.BytesIO(b""))
    try:
        raise LocalNameModelUnavailable("http_error") from err
    except LocalNameModelUnavailable as wrapped:
        return wrapped


class _Fake:
    def __init__(self, plan):
        self.plan, self.bodies = list(plan), []

    def __call__(self, url, body=None, timeout=None):
        self.bodies.append(dict(body))
        step = self.plan.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step


@pytest.fixture
def sp_and_http(real_name_client, monkeypatch):
    def make(plan):
        fake = _Fake(plan)
        monkeypatch.setattr(names_llm, "_http_json", fake)
        client = real_name_client(URL, model="test-org/pinned")
        return NameSecondPass(client, max_chars=4000), fake
    return make


TEXT = "Ticket reassigned to Marisol Achterberg by HERMES_HOME check"


def test_first_attempt_capped_and_thinking_off(sp_and_http):
    sp, fake = sp_and_http([_ok(person=["Marisol Achterberg"])])
    assert "Marisol Achterberg" not in sp.apply(TEXT)
    assert len(fake.bodies) == 1
    assert fake.bodies[0]["reasoning_effort"] == "minimal"
    assert fake.bodies[0]["max_tokens"] == FIRST_ATTEMPT_MAX_TOKENS
    assert sp.stats["thinking_fallbacks"] == 0


def test_runaway_retries_once_at_low_effort_with_bounded_budget(sp_and_http, caplog):
    sp, fake = sp_and_http([_resp(RUNAWAY, "length"), _ok(person=["Marisol Achterberg"])])
    with caplog.at_level(logging.INFO, logger="hermes_pii.names_llm"):
        out = sp.apply(TEXT)
    assert "Marisol Achterberg" not in out and "<PERSON>" in out
    assert len(fake.bodies) == 2
    assert fake.bodies[1]["reasoning_effort"] == "low" == names_llm.RETRY_REASONING_EFFORT
    assert fake.bodies[1]["max_tokens"] == names_llm.RETRY_MAX_TOKENS <= 3000
    assert fake.bodies[1]["seed"] == fake.bodies[0]["seed"] + 1
    assert fake.bodies[1]["temperature"] == 0 and fake.bodies[1]["response_format"]["json_schema"]["strict"]
    assert sp.stats["thinking_fallbacks"] == 1 and sp.stats["thinking_fallbacks_ok"] == 1
    msgs = [r.getMessage() for r in caplog.records]
    assert any("retrying once with low effort" in m for m in msgs)
    assert any("retry succeeded" in m for m in msgs)


def test_fallback_also_unusable_fails_closed(sp_and_http, caplog):
    sp, fake = sp_and_http([_resp(RUNAWAY, "length"), _resp(RUNAWAY, "length"), _ok()])
    with caplog.at_level(logging.WARNING, logger="hermes_pii.names_llm"):
        with pytest.raises(LocalNameModelUnavailable) as info:
            sp.apply(TEXT)
    assert info.value.reason == "bad_output"
    assert len(fake.bodies) == 2  # no third attempt, no loop
    assert any("failing closed" in r.getMessage() for r in caplog.records)
    assert sp.stats["thinking_fallbacks"] == 1 and sp.stats["thinking_fallbacks_ok"] == 0


def test_worst_case_is_three_posts_per_chunk(sp_and_http):
    # 400 on effort -> no-effort POST (unusable) -> thinking-on retry (unusable) -> fail closed
    sp, fake = sp_and_http([_http_error(400), _resp("not json"), _resp("not json"), _ok(), _ok()])
    with pytest.raises(LocalNameModelUnavailable):
        sp.apply(TEXT)
    assert len(fake.bodies) == 3
    assert fake.bodies[0]["reasoning_effort"] == "minimal" and fake.bodies[0]["max_tokens"] == FIRST_ATTEMPT_MAX_TOKENS
    # the server rejected the field: the no-effort POST runs at the server default and gets the full budget
    assert "reasoning_effort" not in fake.bodies[1] and fake.bodies[1]["max_tokens"] == names_llm.DEFAULT_MAX_TOKENS
    # the retry asks for low effort (a different field value, so it is tried on its own) with the retry budget
    assert fake.bodies[2]["reasoning_effort"] == "low" and fake.bodies[2]["max_tokens"] == names_llm.RETRY_MAX_TOKENS


def test_after_400_later_chunks_use_two_posts_at_most(sp_and_http):
    sp, fake = sp_and_http([_http_error(400), _ok(), _resp("not json"), _resp("not json")])
    sp.apply(TEXT)
    assert len(fake.bodies) == 2
    with pytest.raises(LocalNameModelUnavailable):
        sp.apply(TEXT + " again")  # a different text: the first one is answered from the chunk cache
    assert len(fake.bodies) == 4


def test_other_transport_errors_never_retry(sp_and_http):
    sp, fake = sp_and_http([LocalNameModelUnavailable("timeout")])
    with pytest.raises(LocalNameModelUnavailable):
        sp.apply(TEXT)
    assert len(fake.bodies) == 1


def test_log_samples_are_invented_and_contain_their_names():
    for fn in log_samples.SAMPLES.values():
        for seed in (4, 8):
            raw, people = fn(seed)
            text = log_samples.as_tool_output(raw)
            assert len(text) <= 4000 and text.startswith('{"output": "')
            assert people and all(p in log_samples.FAKE_PEOPLE for p in people)


# Opt-in, talks to the REAL local model server (never in the default run):
#   HERMES_PII_LIVE_RUNAWAY=1 pytest tests/test_thinking_fallback.py -k live
RUNAWAY_CASES = [("env_dump", 8), ("env_dump", 4)]  # ran away with thinking off at least once (Dec 2026)


@pytest.mark.skipif(os.environ.get("HERMES_PII_LIVE_RUNAWAY") != "1", reason="opt-in live test against the real model server")
def test_live_runaway_recovers(real_name_client):
    """Runaways are stochastic (same request runs away on some calls, not others: server cache state),
    so each case is retried up to 6 times. Every fallback must recover and catch every name; the test
    is SKIPPED, not passed, when no runaway was reproduced at all."""
    fallbacks = 0
    for name, seed in RUNAWAY_CASES:
        raw, people = log_samples.SAMPLES[name](seed)
        text = log_samples.as_tool_output(raw)
        people = [p for p in people if p in text]
        for _ in range(6):
            sp = NameSecondPass(real_name_client(), max_chars=4000)
            out = sp.apply(text)  # raises (fail-closed) if the thinking-on fallback is unusable too
            assert all(p not in out for p in people)
            assert sp.stats["thinking_fallbacks_ok"] == sp.stats["thinking_fallbacks"]
            fallbacks += sp.stats["thinking_fallbacks"]
            if sp.stats["thinking_fallbacks"]:
                break
    if not fallbacks:
        pytest.skip("no thinking-off runaway reproduced; the fallback path was not exercised")
