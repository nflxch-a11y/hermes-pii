"""N1/N2: local-model second pass for person names, with a fake client (no server needed).
Every name, business, product and number here is invented."""
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

import pytest

from hermes_pii import names_llm
from hermes_pii.names_llm import (LocalNameClient, LocalNameModelUnavailable, NameSecondPass, acceptable_person,
                                  mask_names, parse_answer)
from hermes_pii.plugin import WITHHELD_MARKER, PiiPlugin
from tests.helpers import CLOUD, LOCAL, FakeRedactor

# Captured at import (before the autouse fixture swaps them for a no-network default).
REAL_COMPLETE = LocalNameClient.complete
REAL_HEALTH = LocalNameClient.health
REAL_QUERY = names_llm.LoadedModelSelector.query


def answer(person=(), business=(), product=(), place=(), other=()):
    return json.dumps({"person": list(person), "business": list(business), "product": list(product),
                       "place": list(place), "other": list(other)})


class FakeNameClient:
    """Returns canned answers in order (the last one repeats); records every prompt."""

    def __init__(self, *answers, error=None, health_reason=None):
        self.answers = list(answers) or [answer()]
        self.error = error
        self.health_reason = health_reason
        self.prompts = []
        self.max_tokens = 1000

    def complete(self, messages, max_tokens=None, thinking=False):
        self.prompts.append(messages[-1]["content"])
        self.thinking = getattr(self, "thinking", []) + [thinking]
        if self.error is not None:
            raise self.error
        content = self.answers[min(len(self.prompts) - 1, len(self.answers) - 1)]
        return content, {"prompt_tokens": 10, "completion_tokens": 5}, "stop"

    def health(self, timeout_s=2.0):
        return self.health_reason


def second_pass(*answers, **kwargs):
    client = FakeNameClient(*answers, **kwargs)
    return NameSecondPass(client, max_chars=4000), client


# --------------------------------------------------------------------------- recall classes

def test_greetings_signatures_initials_and_surname_given():
    text = ("Hi Rosalind,\nYour order is ready.\nRegards, T. Whitcombe\n"
            "Okafor, Chidi   04/03/2031   $120.00\n")
    sp, _ = second_pass(answer(person=["Rosalind", "T. Whitcombe", "Okafor, Chidi"]))
    out = sp.apply(text)
    assert "Rosalind" not in out and "Whitcombe" not in out and "Okafor" not in out and "Chidi" not in out
    assert "Hi <PERSON>," in out and "Regards, <PERSON>" in out
    assert "$120.00" in out and "04/03/2031" in out


def test_table_rows_without_labels_and_all_caps_variants():
    text = ("Employee            Hours   Gross\n"
            "Ngaire Whitlock     38.0    1,520.00\n"
            "Farrukh Tashkentov  22.5      901.13\n"
            "NGAIRE WHITLOCK  YTD 41,220.00\n")
    sp, _ = second_pass(answer(person=["Ngaire Whitlock", "Farrukh Tashkentov"]))
    out = sp.apply(text)
    assert "Whitlock" not in out.title() and "Tashkentov" not in out
    for amount in ("1,520.00", "901.13", "41,220.00", "38.0", "22.5"):
        assert amount in out


def test_parts_masked_only_when_standalone():
    text = ("Patient: Bao Linh Tran\nThanks Bao, see you Tuesday.\n"
            "Tran Family Bakery, 12 Tran Street\nBao Street Grill\n")
    sp, _ = second_pass(answer(person=["Bao Linh Tran"], business=["Tran Family Bakery", "Bao Street Grill"],
                               place=["Tran Street"]))
    out = sp.apply(text)
    assert "Patient: <PERSON>" in out and "Thanks <PERSON>," in out
    assert "Tran Family Bakery" in out and "Tran Street" in out and "Bao Street Grill" in out


def test_person_like_business_and_product_names_are_kept():
    text = ("Kettering & Vale Butchers\nRosalind's Kitchen\nO'Dwyer Tyres\n"
            "Granny Smith apples 1kg\nEarl Grey tea\nInvoice for Rosalind Kettering\n")
    # The model wrongly lists business/product words as persons; guards must keep them.
    sp, _ = second_pass(answer(person=["Kettering", "Rosalind", "O'Dwyer", "Granny Smith", "Earl Grey",
                                       "Rosalind Kettering"],
                               business=["Kettering & Vale Butchers", "Rosalind's Kitchen", "O'Dwyer Tyres"],
                               product=["Granny Smith apples", "Earl Grey tea"]))
    out = sp.apply(text)
    for kept in ("Kettering & Vale Butchers", "Rosalind's Kitchen", "O'Dwyer Tyres", "Granny Smith apples",
                 "Earl Grey tea"):
        assert kept in out
    assert "Invoice for <PERSON>" in out


def test_candidates_must_be_literal_without_digits_or_placeholders():
    text = "Contact <PERSON> or Wiremu Hoani about job 4471."
    assert acceptable_person("Wiremu Hoani", text)
    for bad in ("Wiremu Hohaia", "job 4471", "<PERSON>", "Invoice", "Hi", "W"):
        assert not acceptable_person(bad, text)
    assert not acceptable_person("Wiremu Hoani Plumbing", "Wiremu Hoani Plumbing")
    sp, _ = second_pass(answer(person=["Wiremu Hohaia", "4471", "<PERSON>", "Wiremu Hoani"]))
    assert sp.apply(text) == "Contact <PERSON> or <PERSON> about job 4471."


def test_case_insensitive_token_bounded():
    out = mask_names("Ines Abara; INES ABARA; Inesabara; lines abarat", ["Ines Abara"])
    assert out == "<PERSON>; <PERSON>; Inesabara; lines abarat"


# --------------------------------------------------------------------------- chunking, parsing, fail-closed

def test_chunking_on_line_boundaries_and_skip_placeholder_only_chunks():
    sp = NameSecondPass(FakeNameClient(answer(person=["Saoirse Quill"])), max_chars=500)
    lines = ["<PERSON> 0412 <AU_ADDRESS> 12.00\n"] * 40 + ["Saoirse Quill paid\n"] * 3
    chunks = list(sp.chunks("".join(lines)))
    assert all(len(c) <= 500 for c in chunks) and "".join(chunks) == "".join(lines)
    assert all(c.endswith("\n") for c in chunks)
    out = sp.apply("".join(lines))
    assert "Saoirse" not in out
    assert sp.stats["chunks_skipped"] >= 1
    assert sp.stats["calls"] == len(chunks) - sp.stats["chunks_skipped"]


def test_text_without_names_never_calls_the_model():
    client = FakeNameClient(error=AssertionError("must not be called"))
    sp = NameSecondPass(client)
    assert sp.apply("<PERSON> 0412 555 101 $12.00 <AU_ADDRESS>") == "<PERSON> 0412 555 101 $12.00 <AU_ADDRESS>"


def test_parse_answer_accepts_fenced_json_only():
    assert parse_answer("```json\n" + answer(person=["A B"]) + "\n```")["person"] == ["A B"]
    for bad in ("Sure! The names are A B", "[\"A B\"]", json.dumps({"person": "A B"}), json.dumps({"person": [1]})):
        with pytest.raises(ValueError):
            parse_answer(bad)


def test_bounded_retry_then_fail_closed():
    sp, client = second_pass("not json", answer(person=["Tamsin Oduya"]))
    assert sp.apply("From Tamsin Oduya") == "From <PERSON>"
    assert len(client.prompts) == 2 and sp.stats["retries"] == 1
    sp, client = second_pass("not json", "still not json", answer())
    with pytest.raises(LocalNameModelUnavailable) as info:
        sp.apply("From Tamsin Oduya")
    assert info.value.reason == "bad_output" and len(client.prompts) == 2


@pytest.mark.parametrize("reason", ["unreachable", "timeout", "http_error"])
def test_transport_errors_propagate(reason):
    sp, _ = second_pass(error=LocalNameModelUnavailable(reason))
    with pytest.raises(LocalNameModelUnavailable):
        sp.apply("From Tamsin Oduya")


# --------------------------------------------------------------------------- local-only endpoint

@pytest.mark.parametrize("url", ["https://api.example.com/v1", "http://10.0.0.5:1235/v1", "", "http://localhost.evil.test/v1"])
def test_non_local_endpoint_refused_at_construction(url):
    with pytest.raises(LocalNameModelUnavailable) as info:
        LocalNameClient(url, "m")
    assert info.value.reason == "not_local"


def test_local_hosts_allowed_and_checked_before_every_call(monkeypatch):
    monkeypatch.setattr(LocalNameClient, "complete", REAL_COMPLETE)
    client = LocalNameClient("http://gpu-box.lan:1235/v1", "m", local_hosts=("gpu-box.lan",))
    client.local_hosts = ()
    with patch.object(socket.socket, "connect", side_effect=AssertionError("network forbidden")):
        with pytest.raises(LocalNameModelUnavailable) as info:
            client.complete([{"role": "user", "content": "x"}])
    assert info.value.reason == "not_local"


class _Stub(BaseHTTPRequestHandler):
    mode = "ok"

    def log_message(self, *args):
        pass

    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, {"data": [{"id": "stub-model"}]})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        request = json.loads(self.rfile.read(length))
        _Stub.last = request
        if _Stub.mode == "http_error":
            return self._send(500, {"error": "boom"})
        if _Stub.mode == "slow":
            import time
            time.sleep(1.0)
        self._send(200, {"choices": [{"message": {"content": answer(person=["Ilse Varga"])}, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 3, "completion_tokens": 2}})


@pytest.fixture
def stub_server(monkeypatch):
    monkeypatch.setattr(LocalNameClient, "complete", REAL_COMPLETE)
    monkeypatch.setattr(LocalNameClient, "health", REAL_HEALTH)
    monkeypatch.setattr(names_llm.LoadedModelSelector, "query", REAL_QUERY)
    server = HTTPServer(("127.0.0.1", 0), _Stub)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _Stub.mode = "ok"
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()
    server.server_close()


def test_real_client_request_shape_and_health(stub_server):
    client = LocalNameClient(stub_server, "stub-model", timeout_s=5)
    content, usage, finish = client.complete([{"role": "user", "content": "x"}])
    assert parse_answer(content)["person"] == ["Ilse Varga"] and finish == "stop"
    assert _Stub.last["temperature"] == 0 and isinstance(_Stub.last["seed"], int)
    assert _Stub.last["response_format"]["type"] == "json_schema"
    assert client.health() is None
    assert LocalNameClient(stub_server, "other-model").health() == "model_missing"


def test_real_client_errors(stub_server):
    _Stub.mode = "http_error"
    with pytest.raises(LocalNameModelUnavailable) as info:
        LocalNameClient(stub_server, "stub-model").complete([{"role": "user", "content": "x"}])
    assert info.value.reason == "http_error"
    _Stub.mode = "slow"
    with pytest.raises(LocalNameModelUnavailable) as info:
        LocalNameClient(stub_server, "stub-model", timeout_s=0.2).complete([{"role": "user", "content": "x"}])
    assert info.value.reason == "timeout"
    port = socket.socket()
    port.bind(("127.0.0.1", 0))
    closed = f"http://127.0.0.1:{port.getsockname()[1]}/v1"
    port.close()
    assert LocalNameClient(closed, "stub-model").health(0.5) == "unreachable"


# --------------------------------------------------------------------------- redactor and plugin wiring

def test_redactor_runs_second_pass_and_patterns_only_never_calls_model():
    from hermes_pii.redactor import PresidioRedactor
    client = FakeNameClient(answer(person=["Oyelaran"]))
    redactor = PresidioRedactor("en", "en_core_web_sm", 0.4, name_second_pass=True, name_client=client)
    assert redactor.redact("Hi Oyelaran, the parcel is here.") == "Hi <PERSON>, the parcel is here."
    forbidden = FakeNameClient(error=AssertionError("pattern-only mode must not call the model"))
    patterns = PresidioRedactor("en", "en_core_web_sm", 0.4, patterns_only=True, name_second_pass=True,
                                name_client=forbidden)
    patterns.redact("Hi Oyelaran, mail oyelaran@example.org")
    assert forbidden.prompts == []


def test_env_overrides(monkeypatch):
    from hermes_pii.redactor import PresidioRedactor
    monkeypatch.setenv("HERMES_PII_NAME_SECOND_PASS", "1")
    monkeypatch.setenv("HERMES_PII_NAME_LLM_MODEL", "stub/other")
    redactor = PresidioRedactor("en", "en_core_web_sm", 0.4)
    assert redactor.name_second_pass and redactor._second_pass.client.model == "stub/other"
    monkeypatch.setenv("HERMES_PII_NAME_SECOND_PASS", "0")
    assert not PresidioRedactor("en", "en_core_web_sm", 0.4).name_second_pass


class _FailingSecondPassRedactor(FakeRedactor):
    def redact(self, text):
        if "Contact" in text:  # self-test sample
            return super().redact(text)
        raise LocalNameModelUnavailable("timeout")


def test_plugin_withholds_text_when_second_pass_fails():
    plugin = PiiPlugin(redactor_factory=_FailingSecondPassRedactor, name_client=FakeNameClient())
    request = {"messages": [{"role": "user", "content": "Hi Oyelaran, call 0412 555 101"}]}
    result = plugin.llm_request(request, **CLOUD)
    assert result["request"]["messages"][0]["content"] == WITHHELD_MARKER


@pytest.mark.parametrize("reason,needle", [("unreachable", "not reachable"), ("model_missing", "not available"),
                                           ("timeout", "timed out")])
def test_pre_llm_call_blocks_cloud_turn_with_precise_reason(reason, needle, caplog):
    plugin = PiiPlugin(redactor_factory=FakeRedactor, name_client=FakeNameClient(health_reason=reason),
                       config_loader=lambda: None)
    plugin.llm_request({"messages": []}, **CLOUD)  # learn the cloud route
    secret = "Hi Oyelaran, my number is 0412 555 101"
    result = plugin.pre_llm_call(user_message=secret, session_id=CLOUD["session_id"], model=CLOUD["model"])
    assert result["action"] == "block"
    message = result["message"]
    assert "沒有任何內容被送出" in message and "nothing was sent" in message
    assert needle in message and "http://localhost:1235/v1" in message
    assert "hermes plugins disable hermes-pii" in message and "本機模型" in message
    assert "Oyelaran" not in message and "Oyelaran" not in caplog.text


def test_local_route_never_blocked_and_never_health_checked():
    client = FakeNameClient(health_reason="unreachable")
    client.health = lambda timeout_s=2.0: (_ for _ in ()).throw(AssertionError("no health check on local"))
    plugin = PiiPlugin(redactor_factory=FakeRedactor, name_client=client, config_loader=lambda: None)
    plugin.llm_request({"messages": []}, **LOCAL)
    assert plugin.pre_llm_call(user_message="x", session_id=LOCAL["session_id"], model=LOCAL["model"]) is None


def test_healthy_cloud_turn_not_blocked_and_settings_reach_redactor():
    seen = {}

    def factory(*args, **kwargs):
        seen.update(kwargs)
        return FakeRedactor()

    plugin = PiiPlugin(redactor_factory=factory, name_client=FakeNameClient(), config_loader=lambda: None,
                       name_llm_max_chars=2500, name_llm_model="stub/m")
    plugin.llm_request({"messages": []}, **CLOUD)
    assert plugin.pre_llm_call(user_message="x", session_id=CLOUD["session_id"], model=CLOUD["model"]) is None
    assert seen["name_second_pass"] is True and seen["name_llm_max_chars"] == 2500 and seen["name_llm_model"] == "stub/m"
    assert names_llm.DEFAULT_BASE_URL == "http://localhost:1235/v1"


def test_non_local_base_url_blocks_cloud_turn():
    plugin = PiiPlugin(redactor_factory=FakeRedactor, name_llm_base_url="https://llm.example.com/v1",
                       config_loader=lambda: None)
    plugin.llm_request({"messages": []}, **CLOUD)
    result = plugin.pre_llm_call(user_message="x", session_id=CLOUD["session_id"], model=CLOUD["model"])
    assert result["action"] == "block" and "not local" in result["message"]
