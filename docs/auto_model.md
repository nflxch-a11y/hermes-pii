# Local model auto-selection (0.6)

No model name is built into the plugin. Unless a model is pinned (`name_llm_model` setting, or the
`HERMES_PII_NAME_LLM_MODEL` environment variable), the plugin asks the local LM Studio server which
models are **loaded** every time it needs one, and picks one deterministically. The same rule is used
by the person-name second pass and by auxiliary calls (titles, compression, vision, ...) that Hermes
sends to that server.

## Source of truth

`GET <server root>/api/v0/models` (LM Studio native REST API; the root is `name_llm_base_url` without
`/v1`). Each entry has `id`, `type` (`llm` / `vlm` / `embeddings`), `publisher`, `state`
(`loaded` / `not-loaded`) and `loaded_context_length`. The OpenAI-compatible `/v1/models` is **not**
used in auto mode: it lists every downloaded model, loaded or not.

## Selection rule (`names_llm.select_loaded_model`)

1. Eligible entries only: `state == "loaded"`, `type` is `llm` or `vlm`, `publisher` is not
   `model-extension-pack` (LM Studio's helper models), and `loaded_context_length`, when reported,
   is at least `MIN_CONTEXT_TOKENS` (16384). Embedding models, downloaded-but-unloaded models and tiny
   helper models (e.g. a 2048-token extension-pack model) are never picked.
2. Order (first difference wins):
   1. type `vlm` first, only when the request carries images;
   2. a preferred id that is loaded: for auxiliary calls the request's own model, then the Hermes main
      model (`model.default` in config.yaml); for the name pass the Hermes main model;
   3. the largest `loaded_context_length` (unknown counts as 0);
   4. the id, ascending (stable, independent of list order).

## Freshness

`LoadedModelSelector` reuses the list for at most `MODEL_QUERY_TTL_S` = 2 s. One cloud request can make
many second-pass calls (one per text field/chunk). Without the reuse window, each of those calls would
query the server first. Two seconds is shorter than loading or unloading a model in LM Studio. The
`pre_llm_call` health check always queries fresh, a failed query is never cached, and any failed
completion drops the cached list, so the next call asks again.

## Failure policy

| situation | name second pass / cloud turn | auxiliary call to the local server |
|---|---|---|
| server down (closed port) | `unreachable`: text withheld, cloud turn blocked | request unchanged (stays local) |
| query HTTP error / timeout / bad JSON | `http_error` / `timeout` / `bad_output`: withheld + blocked | unchanged |
| nothing suitable loaded (none, only extension-pack, only embeddings) | `no_model_loaded`: withheld + blocked | unchanged |
| chosen model errors | the reason code: withheld + blocked; next call re-queries | host error handling |

The block message (Traditional Chinese line, then English) names the reason code and the URL. In auto
mode it names no model and asks for any chat model to be loaded. Local routes are never blocked.

A pinned model must be **loaded** on LM Studio (`state == "loaded"` in the native list), otherwise
the reason is `model_missing`. The plugin falls back to the `/v1/models` listing only when the server
has no native endpoint (or its entries carry no `state`).

## Auxiliary calls (`aux_auto_model`, default true)

Hermes resolves an auxiliary task's model statically. An empty or `auto` model in
`auxiliary.<task>.model` falls back to the provider entry's `model` or to the main model, so it does
not follow what is loaded. The plugin therefore handles it in the auxiliary-call guard
(`guard_auxiliary_calls` must be on). For every auxiliary request whose destination is the same server
as `name_llm_base_url` (same scheme, host and port; `localhost`, `127.0.0.1` and `::1` count as the same
host), the guard keeps the request's model when it is loaded and eligible. Otherwise it replaces
**only** the `model` field with the selected loaded model. Message content is never changed for local
destinations. Requests to other local servers and to cloud destinations are not touched by this step;
cloud requests are still redacted as before. `config.yaml` needs no change.
