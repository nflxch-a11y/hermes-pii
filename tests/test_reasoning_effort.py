"""Low thinking for the name second pass: reasoning_effort="minimal", one retry without it on HTTP 400,
the remembered rejection expires after EFFORT_REJECT_TTL_S, and every call logs timing + effort."""
import io
import logging
import urllib.error

import pytest

from hermes_pii import names_llm
from hermes_pii.names_llm import LocalNameClient, LocalNameModelUnavailable

URL = "http://localhost:1235/v1"
OK = {"choices": [{"message": {"content": '{"person":[],"business":[],"product":[],"place":[],"other":[]}'},
                   "finish_reason": "stop"}], "usage": {"completion_tokens": 5}}


def _http_error(code):
    err = urllib.error.HTTPError(URL + "/chat/completions", code, "err", {}, io.BytesIO(b""))
    try:
        raise LocalNameModelUnavailable("http_error") from err
    except LocalNameModelUnavailable as wrapped:
        return wrapped


class _Fake:
    """Stands in for names_llm._http_json; ``plan`` is a list of results/exceptions, one per POST."""

    def __init__(self, plan):
        self.plan = list(plan)
        self.bodies = []

    def __call__(self, url, body=None, timeout=None):
        assert url.endswith("/chat/completions")
        self.bodies.append(dict(body))
        step = self.plan.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step


@pytest.fixture
def client(real_name_client, monkeypatch):
    return real_name_client(URL, model="test-org/pinned")


def _install(monkeypatch, plan):
    fake = _Fake(plan)
    monkeypatch.setattr(names_llm, "_http_json", fake)
    return fake


def test_body_has_reasoning_effort_minimal_and_keeps_schema_and_temperature(client, monkeypatch):
    fake = _install(monkeypatch, [OK])
    content, _, finish = client.complete([{"role": "user", "content": "x"}])
    assert finish == "stop" and content.startswith("{")
    body = fake.bodies[0]
    assert body["reasoning_effort"] == "minimal"
    assert body["temperature"] == 0
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["strict"] is True


def test_http_400_retries_once_without_field_and_warns(client, monkeypatch, caplog):
    fake = _install(monkeypatch, [_http_error(400), OK, OK])
    with caplog.at_level(logging.WARNING, logger="hermes_pii.names_llm"):
        client.complete([{"role": "user", "content": "x"}])
    assert len(fake.bodies) == 2
    assert fake.bodies[0]["reasoning_effort"] == "minimal"
    assert "reasoning_effort" not in fake.bodies[1]
    warnings = [r for r in caplog.records if "rejected reasoning_effort" in r.getMessage()]
    assert len(warnings) == 1
    # remembered for this model: the next call skips the field and does not warn again
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="hermes_pii.names_llm"):
        client.complete([{"role": "user", "content": "y"}])
    assert len(fake.bodies) == 3 and "reasoning_effort" not in fake.bodies[2]
    assert not [r for r in caplog.records if "rejected reasoning_effort" in r.getMessage()]


def test_second_400_raises_without_loop(client, monkeypatch):
    fake = _install(monkeypatch, [_http_error(400), _http_error(400)])
    with pytest.raises(LocalNameModelUnavailable) as info:
        client.complete([{"role": "user", "content": "x"}])
    assert info.value.reason == "http_error"
    assert len(fake.bodies) == 2


@pytest.mark.parametrize("error", [_http_error(500), LocalNameModelUnavailable("timeout"),
                                   LocalNameModelUnavailable("unreachable")])
def test_other_failures_do_not_retry(client, monkeypatch, error):
    fake = _install(monkeypatch, [error])
    with pytest.raises(LocalNameModelUnavailable):
        client.complete([{"role": "user", "content": "x"}])
    assert len(fake.bodies) == 1
    assert fake.bodies[0]["reasoning_effort"] == "minimal"


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def _calls(caplog):
    return [r.getMessage() for r in caplog.records if "name model call" in r.getMessage()]


def test_rejection_memory_expires_after_ttl_and_field_is_tried_again(real_name_client, monkeypatch, caplog):
    clock = _Clock()
    client = real_name_client(URL, model="test-org/pinned", clock=clock)
    fake = _install(monkeypatch, [_http_error(400), OK, OK, OK, OK])
    msgs = [{"role": "user", "content": "x"}]
    with caplog.at_level(logging.WARNING, logger="hermes_pii.names_llm"):
        client.complete(msgs)                       # 400 -> retry without field, remembered
        clock.now += names_llm.EFFORT_REJECT_TTL_S - 1
        client.complete(msgs)                       # still remembered: field skipped, full budget
        assert "reasoning_effort" not in fake.bodies[2]
        assert fake.bodies[2]["max_tokens"] == client.max_tokens
        clock.now += 2                              # TTL over
        client.complete(msgs)                       # field tried again and accepted this time
    assert fake.bodies[3]["reasoning_effort"] == "minimal"
    assert fake.bodies[3]["max_tokens"] == names_llm.FIRST_ATTEMPT_MAX_TOKENS
    assert len(fake.bodies) == 4
    assert client._effort_rejected == {}
    assert len([r for r in caplog.records if "rejected reasoning_effort" in r.getMessage()]) == 1


def test_rejection_after_expiry_retries_once_and_is_remembered_again(real_name_client, monkeypatch):
    clock = _Clock()
    client = real_name_client(URL, model="test-org/pinned", clock=clock)
    fake = _install(monkeypatch, [_http_error(400), OK, _http_error(400), OK, OK])
    msgs = [{"role": "user", "content": "x"}]
    client.complete(msgs)
    clock.now += names_llm.EFFORT_REJECT_TTL_S + 1
    client.complete(msgs)                           # still rejected: exactly one more retry, no loop
    assert len(fake.bodies) == 4
    client.complete(msgs)                           # remembered again for a fresh TTL
    assert len(fake.bodies) == 5 and "reasoning_effort" not in fake.bodies[4]


def test_failed_retry_is_not_remembered(client, monkeypatch):
    _install(monkeypatch, [_http_error(400), _http_error(400)])
    with pytest.raises(LocalNameModelUnavailable):
        client.complete([{"role": "user", "content": "x"}])
    assert client._effort_rejected == {}


def test_every_call_logs_duration_and_effort_without_text(client, monkeypatch, caplog):
    secret = "Ada Lovelace"
    _install(monkeypatch, [OK, _http_error(400), OK, OK, LocalNameModelUnavailable("timeout")])
    with caplog.at_level(logging.INFO, logger="hermes_pii.names_llm"):
        client.complete([{"role": "user", "content": secret}])                  # minimal accepted
        client.complete([{"role": "user", "content": secret}])                  # 400 -> default
        client.complete([{"role": "user", "content": secret}], thinking=True)   # fallback attempt
        with pytest.raises(LocalNameModelUnavailable):
            client.complete([{"role": "user", "content": secret}])
    lines = _calls(caplog)
    assert len(lines) == 4
    assert "effort=minimal" in lines[0] and "attempt=first" in lines[0] and "outcome=ok" in lines[0]
    assert "effort=default" in lines[1] and "attempt=first" in lines[1]
    assert "effort=default" in lines[2] and "attempt=thinking-on" in lines[2]
    assert "outcome=timeout" in lines[3]
    assert all("seconds=" in line and "model=test-org/pinned" in line for line in lines)
    assert not any(secret in r.getMessage() for r in caplog.records)
