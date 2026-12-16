"""Synthetic log-like samples for the name second pass (all content invented).

Each sample mixes machine output (identifiers, env-var names, timestamps, module paths) with a few
invented person names. Returns (text, person_names). Deterministic per seed.
"""
import random

FAKE_PEOPLE = ["Marisol Achterberg", "Tobias Wendt-Okafor", "Ngaire Halvorsen", "Desmond Quayle",
               "Ilse Varga", "Ruairi Fennimore", "Keziah Thornbury", "Anouk Delacroix-Mbeki"]
MODULES = ["gateway.run", "agent.turn_context", "tools.registry", "hermes_cli.plugins", "agent.tool_executor",
           "agent.conversation_loop", "browser.session", "tools.deferral", "hermes_cli.plugin_capabilities"]
ENV = ["API_SERVER_KEY", "HERMES_DESKTOP_REMOTE_TOKEN", "HERMES_DESKTOP_REMOTE_URL", "HF_HUB_OFFLINE",
       "HF_HUB_DISABLE_TELEMETRY", "JARVIS_HUD_TOKEN", "HERMES_HOME", "PYTHONUNBUFFERED", "HERMES_PII_NAME_SECOND_PASS"]
IDENTS = ["tool_defs", "session_key", "check_fn", "_browser_cdp_check", "effective_defer_tools", "listing_max_tokens",
          "LoadedModelSelector", "MODEL_QUERY_TTL_S", "DEFAULT_MAX_TOKENS", "HERMES", "WS_CLIENTS", "STATE_PATH"]


def _ts(rng, h=19):
    return f"2031-03-07 {h:02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d},{rng.randint(0, 999):03d}"


def gateway_log(seed=1, lines=45, n_people=3):
    rng = random.Random(seed)
    people = rng.sample(FAKE_PEOPLE, n_people)
    out = []
    for i in range(lines):
        kind = rng.random()
        mod = rng.choice(MODULES)
        if kind < 0.07 and people:
            p = people[i % len(people)]
            out.append(f"{_ts(rng)} INFO {mod}: ticket #{4000 + i} reassigned to {p} (queue=billing)")
        elif kind < 0.35:
            out.append(f"{_ts(rng)} INFO {mod}: check_fn {rng.choice(IDENTS)} returned False; dependent tools "
                       f"will be unavailable this turn")
        elif kind < 0.6:
            out.append(f"{_ts(rng)} WARNING {mod}: {rng.choice(ENV)} not set; using default for {rng.choice(IDENTS)}")
        else:
            out.append(f"{_ts(rng)} INFO {mod}: capability_check plugin=hud_display capability=tools.override "
                       f"decision=deny checked_by=plugin_capability_granted evidence=not granted")
    for p in people:  # every person appears at least once
        if p not in "\n".join(out):
            out.insert(rng.randint(0, len(out)), f"{_ts(rng)} INFO gateway.run: approval requested by {p}")
    return "\n".join(out), people


def env_dump(seed=2, n_people=2):
    rng = random.Random(seed)
    people = rng.sample(FAKE_PEOPLE, n_people)
    out = ["--- environment ---"]
    for i in range(40):
        k = rng.choice(ENV)
        out.append(f"{k}=<set>  # read by {rng.choice(IDENTS)} in {rng.choice(MODULES)}")
    out.insert(12, f"# maintainer: {people[0]}")
    out.insert(30, f"# reviewed by {people[1]} on 2031-03-06")
    return "\n".join(out), people


def access_log(seed=3, n_people=2):
    rng = random.Random(seed)
    people = rng.sample(FAKE_PEOPLE, n_people)
    paths = ["/health/detailed", "/api/jobs", "/v1/models", "/api/sessions", "/api/usage", "/api/machines"]
    out = []
    for i in range(55):
        out.append(f'{_ts(rng)} INFO aiohttp.access: 127.0.0.1 [07/Mar/2031:19:{i % 60:02d}:{rng.randint(0, 59):02d} '
                   f'+1000] "GET {rng.choice(paths)} HTTP/1.1" 200 {rng.randint(100, 3000)} "-" "python-requests/2.34.2"')
    out.insert(20, f"{_ts(rng)} INFO gateway.run: inbound message from {people[0]} msg_len=17")
    out.insert(41, f"{_ts(rng)} INFO gateway.run: response ready for {people[1]} time=11.7s")
    return "\n".join(out), people


SAMPLES = {"gateway_log": gateway_log, "env_dump": env_dump, "access_log": access_log}


def as_tool_output(text, limit=3900):
    """Wrap like a Hermes terminal tool result: one JSON line with escaped newlines (how tool outputs
    reach the filter). Cut to ``limit`` chars inside the string so it fits one second-pass chunk."""
    import json
    body = json.dumps({"output": text, "exit_code": 0, "error": None})
    if len(body) > limit:
        inner = json.dumps(text)[1:-1][: limit - 60]
        inner = inner.rstrip("\\")
        body = '{"output": "' + inner + '", "exit_code": 0, "error": null}'
    return body
