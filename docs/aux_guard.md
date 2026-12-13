# Auxiliary-call guard (`hermes_pii/aux_guard.py`)

Hermes "auxiliary" LLM calls (session titles, context compression, approval assessment, vision,
review, MCP, session search, web extraction, cache warming, plugin side questions/forks, kanban
estimates, MoA aggregation, ...) go through `agent/auxiliary_client.py` and never reach plugin hooks or
middleware. This module guards them directly.

## Choke points

`register(ctx)` wraps three module attributes of `agent.auxiliary_client` and one of
`agent.auxiliary_stream_recovery`:

| seam | used by |
|---|---|
| `_relay_sync_completion(client, kwargs, *, provider, api_mode, create)` | `call_llm`, same-provider retries, credential-ladder rungs, provider fallbacks |
| `_relay_async_completion(client, kwargs, *, provider, api_mode, create)` | `async_call_llm` and its retries/fallbacks |
| `_relay_sync_stream(client, kwargs, *, provider, api_mode)` | streamed calls via `agent/auxiliary_stream_recovery.py` (`aux._relay_sync_stream`) |
| `auxiliary_stream_recovery._open(aux, client, kwargs, req, task)` | every streamed open and ladder re-open; covers its MoA/Codex shortcut (below) |

Why these:
- Each is called once per **physical provider attempt** with the concrete `client` about to send, so
  the local/cloud decision is made per outgoing request from `client.base_url` (a local -> cloud
  fallback inside one `call_llm` is decided again for the cloud attempt).
- Callers resolve them by module-global lookup at call time (the stream recovery module uses
  `aux.<name>` and its own module-global `_open`), so replacing the module attribute also covers every
  caller that bound `call_llm` by name at import time (`title_generator`, `oneshot`, `moa_loop`, ...).
- The request is still in chat-completions form there (before the Anthropic/Codex/Bedrock adapters
  translate it), so one walker covers every provider family.

### The MoA/Codex stream shortcut (was a real bypass)

`auxiliary_stream_recovery._open` does:

```python
if task == "moa_aggregator" and isinstance(client, aux.CodexAuxiliaryClient):
    return client.chat.completions.create(**kwargs)      # never reaches _relay_sync_stream
return aux._relay_sync_stream(client, kwargs, ...)
```

So a streamed MoA aggregation on an `openai-codex` auxiliary client sent the request without passing
any of the three relay seams. `_open` is now wrapped too: the wrapper guards `(client, kwargs)` before
either branch. When the normal branch then calls the (guarded) stream seam with the same client and the
same request object, the seam skips a second redaction (a context variable carries the pair).

## Behaviour

- Local destination (`routing.is_local_base_url`: loopback or `local_hosts`): content is passed through
  unchanged. Since 0.6 (`aux_auto_model`, default true), when the destination is the same server as
  `name_llm_base_url` (LM Studio), only the `model` field may change: the request's model is kept
  when it is loaded and eligible; otherwise the model selected from the currently LOADED ones is used
  ([auto_model.md](auto_model.md)). If the server cannot be asked or nothing suitable is loaded, the
  request is left unchanged; it stays local. Other local servers: identity.
- Anything else (cloud, unknown, unparseable, missing `base_url`):
  1. image/audio/file parts and inline base64 data URLs are replaced by
     `[hermes-pii: image withheld — vision is local-only]`;
  2. the plugin's `_protect_request` runs (memory tool results, USER PROFILE block, profile text,
     MEMORY block pattern redaction);
  3. **all** text fields of **all** roles (system included, tool-call arguments included) go through the
     plugin's `_redact_text` via `profile.scrub_request`. That is the same detector the main cloud path
     uses, **including the local-model second pass for person names** (`name_second_pass`, on by
     default): `PresidioRedactor.redact` runs the first pass and then `NameSecondPass.apply`.
- Fail-closed: if the local name model is unavailable (`LocalNameModelUnavailable`: unreachable,
  timeout, HTTP error, model missing, bad output, or a non-local URL), the affected text becomes
  `WITHHELD_MARKER` and is never sent. A field whose redaction fails for any other reason is withheld
  too; if the whole pass fails, every text field is withheld (`_deep_withhold`); if even that fails,
  `AuxGuardError` is raised and the auxiliary call fails without sending. Logs carry exception class
  names and counts only.
- No recursion: the second-pass client (`names_llm.LocalNameClient`) talks to the local endpoint with
  `urllib.request` and an empty `ProxyHandler`; it never imports `agent.auxiliary_client` or an OpenAI
  client, so its requests do not pass through the guarded seams.
- The async seam runs the detector (and the second pass) in `asyncio.to_thread` to keep the event loop
  free. With the second pass on, a cloud auxiliary call waits for the local model (seconds per chunk).

## Install, self-check, status

- Installed from `register(ctx)` (plugins register before any agent turn, so before the first auxiliary
  call). Importing `agent.auxiliary_client` / `agent.auxiliary_stream_recovery` there is cheap because
  the host imports them anyway; no NLP library is loaded at register time.
- Self-check without network: the seams must exist, have `client, kwargs` first and `provider`,
  `api_mode` parameters (async seam a coroutine function); `call_llm` / `async_call_llm` must reach them
  by name; `open_stream_with_pool_recovery` must reach `_relay_sync_stream` and `_open`, and `_open` must
  take `aux, client, kwargs` first. Then one synthetic loopback request is sent through each guarded
  seam to a stub client and must be seen by the guard; for `_open` the host's real function is driven
  down its MoA/Codex direct-create branch.
- `PiiPlugin.aux_guard_status()`: `installed`, `disabled`, `not-installed` (register never ran), or
  `failed:<ExceptionClass>` / `failed:missing:<name>` / `failed:signature:<name>` /
  `failed:callsite:<name>` / `failed:selfcheck:<seam>[:<Class>]` / `failed:replaced` (wrappers removed later).
- While the status is a failure, `pre_llm_call` retries the install and, if it still fails, blocks turns
  on a known-cloud route (`{"action": "block"}`, Traditional Chinese + one English line). Local and
  unknown routes are not blocked. Order in `pre_llm_call` on a cloud route: guard-not-installed block,
  then detector readiness, then the local name model health check.
- Idempotent: a second `register` (plugin reload) re-points the existing wrappers or replaces them; it
  never wraps a wrapper. `uninstall()` restores the originals and is registered with `ctx.on_unload`.
- Setting: `guard_auxiliary_calls` (plugin.yaml `config_schema`, default true). When false the guard is
  not installed and nothing is blocked for it.

## Detector import path (`sys.path` rewrite by the host)

Found by tracing `sys.path` writes in a probe process (`agent/process_bootstrap.py` line 18 ->
`hermes_bootstrap.py` module level -> `pm/environments.py` `activate_dependencies`):

- `agent.process_bootstrap` is imported lazily by the first auxiliary call and does
  `from hermes_bootstrap import ...`. Importing `hermes_bootstrap` runs, at module level,
  `harden_import_path()` and `activate_dependencies(_root)`. `activate_dependencies` removes **every**
  `site-packages`/`dist-packages` entry from `sys.path`, `site.addsitedir`s the install's selected
  (committed) dependency generation and puts it right after the project root.
- In a probe process started with some other generation's interpreter, that swaps the interpreter's
  own site-packages (where spaCy/Presidio/the spaCy model were found) for the selected generation's.
- In a real Hermes process the launcher imports `hermes_bootstrap` first (`hermes_cli/_launchers.py`
  generates `import hermes_bootstrap; ...`; `hermes_cli/main.py`, `run_agent.py`, `cli.py` import it),
  so `activate_dependencies` runs once at boot, before plugins load, and the later lazy import finds the
  module in `sys.modules` and does not run it again. Plugin dependencies reach `sys.path` in that
  process because PM installs them into the install's dependency generation, which
  `activate_dependencies` selects at boot; a generation published while the process runs is only
  adopted through `pm.environments_adopt.adopt` (it replaces the old generation's site-packages entry
  in place). So the probe's swap is not expected in a real process — established by reading code, not
  by running a real Hermes process.
- Robustness anyway: `register()` records, with `importlib.util.find_spec` (locates without importing),
  the `sys.path` entries from which `spacy`, `presidio_analyzer`, `tldextract` and the spaCy model
  package are importable. Immediately before the lazy detector import (`_build_redactor`,
  `_build_pattern_redactor`) any of those entries that disappeared and still exists on disk is put back
  in front of the first `site-packages` entry, and one warning with the count is logged.

## What to check after a Hermes update

Run `scripts/aux_probe.py` with the plugin's runtime interpreter (optionally
`--name-llm-base-url=http://127.0.0.1:9/v1` to see the fail-closed path). The guard fails closed
(status `failed:*` and cloud turns blocked) if a seam or `_open` is renamed, its signature changes, or
`call_llm` / `open_stream_with_pool_recovery` stops reaching it by name. It would NOT notice: a new
auxiliary path that sends without any of the guarded functions (for example a new direct
`client.chat.completions.create` call elsewhere), or seams that keep their names but are called from
code that captured the function object before `register` ran.

## Known gaps

- Code that uses an auxiliary client directly (`get_text_auxiliary_client` + its own `create`) bypasses
  the seams. In v1.0.0 the only direct `get_text_auxiliary_client` users found are kanban availability
  checks.
- Redaction quality is the detector's plus the local name model's; both can miss names.
