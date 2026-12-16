"""Thinking off for the name second pass: reasoning_effort="none" plus one retry without it on HTTP 400."""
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


def test_body_has_reasoning_effort_none_and_keeps_schema_and_temperature(client, monkeypatch):
    fake = _install(monkeypatch, [OK])
    content, _, finish = client.complete([{"role": "user", "content": "x"}])
    assert finish == "stop" and content.startswith("{")
    body = fake.bodies[0]
    assert body["reasoning_effort"] == "none"
    assert body["temperature"] == 0
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["strict"] is True


def test_http_400_retries_once_without_field_and_warns(client, monkeypatch, caplog):
    fake = _install(monkeypatch, [_http_error(400), OK, OK])
    with caplog.at_level(logging.WARNING, logger="hermes_pii.names_llm"):
        client.complete([{"role": "user", "content": "x"}])
    assert len(fake.bodies) == 2
    assert fake.bodies[0]["reasoning_effort"] == "none"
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
    assert fake.bodies[0]["reasoning_effort"] == "none"
