"""plugin.yaml declares every hook, middleware and setting that register() uses (no model, no network)."""
import os
import re

from hermes_pii import plugin as plugin_module
from hermes_pii.plugin import register

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _manifest():
    return open(os.path.join(ROOT, "plugin.yaml"), encoding="utf-8").read()


class Ctx:
    def __init__(self):
        self.hooks, self.middleware, self.keys, self.unload = [], [], [], []

    def get_config(self, key, default=None):
        self.keys.append(key)
        return False if key == "guard_auxiliary_calls" else default

    def register_hook(self, name, fn):
        self.hooks.append(name)

    def register_middleware(self, name, fn):
        self.middleware.append(name)

    def on_unload(self, fn):
        self.unload.append(fn)


def test_manifest_declares_registered_hooks_middleware_and_settings():
    text = _manifest()
    ctx = Ctx()
    register(ctx)
    hooks = re.search(r"^provides_hooks:\n((?:  - .+\n)+)", text, re.M).group(1)
    middleware = re.search(r"^provides_middleware:\n((?:  - .+\n)+)", text, re.M).group(1)
    declared_hooks = [line[4:].strip() for line in hooks.splitlines()]
    declared_middleware = [line[4:].strip() for line in middleware.splitlines()]
    schema = re.search(r"^config_schema:\n((?:  .*\n?)+)", text, re.M).group(1)
    declared_settings = re.findall(r"^  ([a-z_]+):$", schema, re.M)
    assert sorted(ctx.hooks) == sorted(declared_hooks)
    assert sorted(ctx.middleware) == sorted(declared_middleware)
    assert sorted(set(ctx.keys)) == sorted(declared_settings)
    assert "guard_auxiliary_calls" in declared_settings


def test_version_is_050_everywhere():
    assert plugin_module.RULES_VERSION == "0.6.0.dev1"
    assert "version: 0.6.0.dev1" in _manifest()
