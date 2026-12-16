"""Test isolation: no test may ever read the machine owner's real Hermes home or memory files.

Every test runs with ``HERMES_HOME`` pointing at an empty temporary directory, and the plugin's
default memory-directory resolver is redirected to a temporary directory that holds no files.
Tests that need a profile create a fake ``USER.md`` in their own temporary directory.
"""
import importlib
import json

import pytest

_REAL_NAME_CLIENT = {}
_REAL_SELECTOR = {}
FAKE_LOADED_MODEL = {"id": "test-org/fake-loaded-model", "type": "llm", "publisher": "test-org", "state": "loaded",
                     "loaded_context_length": 32768}


@pytest.fixture
def real_name_client(monkeypatch):
    """Opt-in: restore the real ``LocalNameClient.health``/``complete`` and ``LoadedModelSelector.query``
    stubbed by the autouse fixture.

    Only for tests that point the client at a closed loopback port or a stub server on an ephemeral
    loopback port; never at the real local model server.
    """
    names_llm = importlib.import_module("hermes_pii.names_llm")
    for name, method in _REAL_NAME_CLIENT.items():
        monkeypatch.setattr(names_llm.LocalNameClient, name, method)
    for name, method in _REAL_SELECTOR.items():
        monkeypatch.setattr(names_llm.LoadedModelSelector, name, method)
    return names_llm.LocalNameClient


@pytest.fixture(autouse=True)
def _isolated_hermes_home(tmp_path_factory, monkeypatch):
    home = tmp_path_factory.mktemp("fake_hermes_home")
    monkeypatch.setenv("HERMES_HOME", str(home))
    # Evaluation-only overrides must not leak in from the shell; the bare PresidioRedactor() used by
    # older tests runs the first pass only.
    monkeypatch.setenv("HERMES_PII_NAME_SECOND_PASS", "0")
    monkeypatch.delenv("HERMES_PII_SPACY_MODEL", raising=False)
    monkeypatch.delenv("HERMES_PII_NAME_LLM_MODEL", raising=False)
    try:
        names_llm = importlib.import_module("hermes_pii.names_llm")
    except ImportError:
        names_llm = None
    if names_llm is not None:
        # No test may contact the real local model server. By default the built-in client behaves as a
        # healthy server that finds no names; tests that exercise the real HTTP client use a stub
        # server on an ephemeral loopback port and restore the originals via ``real_name_client``.
        # Keep the real methods so the opt-in ``real_name_client`` fixture can put them back.
        _REAL_NAME_CLIENT["health"] = names_llm.LocalNameClient.__dict__["health"]
        _REAL_NAME_CLIENT["complete"] = names_llm.LocalNameClient.__dict__["complete"]
        _REAL_SELECTOR["query"] = names_llm.LoadedModelSelector.__dict__["query"]
        empty = json.dumps({kind: [] for kind in names_llm.KINDS})
        monkeypatch.setattr(names_llm.LocalNameClient, "health", lambda self, timeout_s=2.0: None)
        monkeypatch.setattr(names_llm.LocalNameClient, "complete",
                            lambda self, messages, max_tokens=None, thinking=False: (empty, {}, "stop"))
        # The loaded-model query answers with one invented loaded model, without any network access.
        monkeypatch.setattr(names_llm.LoadedModelSelector, "query",
                            lambda self, timeout_s=None: [dict(FAKE_LOADED_MODEL)])
    empty_memories = home / "memories"
    try:
        profile = importlib.import_module("hermes_pii.profile")
    except ImportError:
        profile = None
    if profile is not None:
        monkeypatch.setattr(profile, "default_memory_dir", lambda: empty_memories)
    yield
