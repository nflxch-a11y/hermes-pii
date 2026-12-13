"""Shared synthetic fixtures. Every name, number and address here is invented."""
import re

CLOUD = {"provider": "anthropic", "base_url": "https://api.anthropic.com", "api_mode": "anthropic_messages",
         "model": "claude-test", "session_id": "s-cloud"}
LOCAL = {"provider": "bionic", "base_url": "http://localhost:1235/v1", "api_mode": "chat_completions",
         "model": "local-test", "session_id": "s-local"}

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
MOBILE_RE = re.compile(r"04\d\d ?\d{3} ?\d{3}")


class FakeRedactor:
    """Replaces e-mail addresses and AU mobiles only; records calls. Deterministic."""

    def __init__(self, *args, **kwargs):
        self.calls = []

    def redact(self, text):
        self.calls.append(text)
        return MOBILE_RE.sub("<AU_PHONE_NUMBER>", EMAIL_RE.sub("<EMAIL_ADDRESS>", text))


class BrokenRedactor:
    def __init__(self, *args, **kwargs):
        pass

    def redact(self, text):
        raise RuntimeError("synthetic failure mentioning " + text)


class IdentityRedactor:
    """Detects nothing: must fail the plugin self-test."""

    def __init__(self, *args, **kwargs):
        pass

    def redact(self, text):
        return text


def failing_factory(*args, **kwargs):
    raise OSError("[E050] Can't find model 'absent_model_for_offline_test'")


def forbidden_factory(*args, **kwargs):
    raise AssertionError("detector must not be loaded for a local route")
