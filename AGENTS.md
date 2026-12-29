# LTEngine — AGENTS.md (Cheat Sheet)

**What:** Local, self-hosted AI machine translation API (Rust), LibreTranslate API-compatible, powered by an external inference backend via the OpenAI `/chat/completions` API (e.g., Ollama, vLLM, llama.cpp server).  
**License:** AGPL-3.0. **Edition:** Rust 2024. **Default port:** 5050.

---

## Build / Run

**Important:** After making any code changes, run `make all` (or `make check && make fmt && make test && make clippy`) to ensure the full suite passes before committing. This includes compilation, formatting, tests, and clippy lint checks. CI will also run MIRI (`make miri`) and cargo-deny (`make deny`) which require the nightly toolchain — ensure those pass as well before merging.

```bash
git clone <repo> && cd LTEngine
cargo build --release   # static musl binary, no GPU features needed
./target/release/ltengine --backend-host localhost:11434 -m your-model
```

**CLI args:**
- `--backend-host` — inference server address (default `localhost:11434` for Ollama)
- `-m MODEL_ID` — model name (passed to backend, any string accepted)
- `--host/--port` — bind address (default `0.0.0.0:5050`)
- `--api-key` — require this key on incoming translation and detection requests (`/translate` and `/detect`; 403 when absent or wrong) (server-side auth)
- `--backend-api-key` — API key sent to backend as Bearer token (backend auth)
- `--benchmark-password` — password required by the hidden benchmark web page (`/benchmark.html` → `POST /run_benchmark`); empty (the default) = endpoint disabled — every submission gets 403 and nothing runs (see the endpoint table)
- `--retry-attempts` — max retry attempts, bounded to 1..=20 (rejected at startup outside the range; default 5); each backoff wait is clamped at 60 s (saturating math — no exponent overflow even at high attempt counts)
- `--retry-delay` — base backoff delay in ms (default 1000)
- `--model-recheck-interval` — periodic model availability recheck interval in seconds (0 to disable, default 30)
- `--char-limit` — maximum total character length of source text; requests exceeding this are rejected (default 50000; must be >= 1, rejected at startup)
- `--chunk-size` — maximum size of individual translation chunks (default 5000); text longer than this is chunked (must be >= 256, rejected at startup)
- `--max-parallel` — max concurrent backend LLM calls **process-wide** (one shared semaphore): chunks of a long text, texts of a batch `q`, detection calls (with `--llm-detect`), and translations from different requests all share this bound (default 2)
- `--batch-limit` — max number of strings accepted in JSON `q` arrays (default 50; must be >= 1, rejected at startup)
- `--translation-syntax` — prompt format sent to the backend: `default` (current behavior) or `index-translate` (instTrans prompt format); env var `LTE_TRANSLATION_SYNTAX` (default `default`)
- `--request-deadline` — total wall-clock budget in seconds for one `/translate` **or** `/detect` request (0 = disabled; when the deadline elapses the request fails with 504 Gateway Timeout: "Request timed out after {N}s waiting on the translation backend (or 'detection backend' for /detect) (see --request-deadline); try a smaller payload or a faster backend" where N is the configured deadline)
- `--backend-timeout` — per-call timeout in seconds for backend HTTP requests (default 120; **0 = no per-call timeout** — a hung backend call can then hold its `--max-parallel` budget slot for an unbounded time)
- `--llm-detect` — use the LLM backend for language detection instead of the local Whatlang heuristic; detection round-trips share the `--max-parallel` bound
- `--disable-cleanup` — skip the post-processing cleanup step (whitespace/paragraph reformatting of backend output)

The service retries with exponential backoff if the backend is unreachable (each backoff wait is clamped at 60 s; see "Worst-case retry chain durations" in Roadmap / Known Limitations). Models are NOT auto-downloaded — the backend must have the model pre-loaded.

**Bind-first startup:** in server mode the HTTP server binds and serves immediately — `ProviderManager::initialize` runs as a background task, so a dead backend does not delay the bind. Until the provider exists, `GET /health/backend` reports 503 and translation requests fall back to on-first-use provider creation (own retry chain). Benchmark mode is the exception: `main` awaits `initialize()` synchronously before running the benchmark.

**Graceful shutdown:** on `SIGINT` or `SIGTERM` the server performs a bounded drain before force-dropping workers — in-flight requests get up to `min(--backend-timeout, 120)` seconds (fixed 30 s fallback when `--backend-timeout` is 0); the effective window is printed at startup ("On SIGINT/SIGTERM: in-flight requests are given up to Ns to complete"). The periodic model-availability rechecker is stopped promptly at shutdown.

**Startup warnings:** `WARNING:` lines printed to stdout (and emitted as `tracing::warn!`) when `--request-deadline` is 0 (unbounded slot-wait), when `--backend-timeout` is 0 (a hung call can hold a `--max-parallel` slot forever), or when `--api-key` is empty AND `--host` is not `127.0.0.1` (default deployment exposes the service unbounded) — see README "Startup Warnings" for the exact texts.

**Logging:** server-side events are emitted via `tracing` to stderr; verbosity is controlled by `RUST_LOG` (default: `info` for ltengine events with actix worker chatter silenced; `RUST_LOG=debug` adds per-attempt retry/backoff and cleanup detail). User-facing program output (banner, benchmark reports) still goes to stdout.

---

## Project Structure

```
LTEngine/
├── Cargo.toml              # workspace root (resolver + members; no lints table)
├── AGENTS.md               # this file
├── ltengine/               # the actual crate
│   ├── Cargo.toml          # dependencies (no GPU features) + member lints (missing_docs, missing_debug_implementations)
│   ├── benchmark_dataset.json  # embedded FLORES-200 devtest subset (32 aligned pairs)
│   ├── benchmark_dataset.md   # upstream lines, attribution, license, and verification
│   ├── build.rs            # embeds `./resources` via `static_files` into binary
│   ├── resources/          # LTEngine frontend (originally based on LibreTranslate Vue2 + Materialize)
│   └── src/
│       ├── main.rs         # CLI entry + mode dispatch (server vs benchmark)
│       ├── app.rs          # Actix app wiring (middleware, routes)
│       ├── config.rs       # ServerConfig — domain-layer view of server settings (built once from CLI args)
│       ├── deadline.rs     # run_with_deadline — shared per-request wall-clock deadline wrapper (/translate + /detect)
│       ├── endpoints.rs    # /languages, /frontend/settings, /translate_file, /suggest, health endpoints
│       ├── detect.rs       # POST /detect handler (wire shape + detection dispatch)
│       ├── response.rs     # typed /translate wire response shapes + build_response
│       ├── cli.rs          # clap `Args` + `BenchmarkMode`
│       ├── backend/        # TranslateProvider trait, OpenAiProvider, ProviderManager with retry/recheck
│       ├── prompt.rs       # PromptBuilder → system+user prompt templates (incl. instTrans scaffold)
│       ├── translate.rs    # POST /translate handler + chunked translation pipeline
│       ├── detection/      # LanguageDetector trait, whatlang + LLM detectors
│       ├── chunking.rs     # paragraph/sentence/fixed-size chunking
│       ├── postprocess.rs  # thinking-block stripping, trailing-punctuation + case mirroring
│       ├── cleanup.rs      # invisible-Unicode cleanup of LLM output
│       ├── request.rs      # TranslateRequest wire shapes, payload parsing, validation
│       ├── languages.rs    # supported language list, whatlang detection, aliases
│       ├── static_handler.rs  # embedded frontend serving + CSP header + build-time MIME types
│       ├── benchmark.rs    # --benchmark mode (BLEU + detection calibration) + shared core (run_benchmark_core / render_html_report) used by the web path
│       ├── benchmark_endpoint.rs  # POST /run_benchmark — password-gated web benchmark endpoint (embedded dataset, Abort policy)
│       ├── error_response.rs  # ErrorResponse wrapper for JSON errors
│       ├── banner.rs       # ASCII art banner
│       └── tests/          # mock-provider test suite, one module per domain
├── Dockerfile              # static musl build → lean runtime, exposes 5050
├── docker-compose.yml      # Ollama + ltengine setup
├── smoke/                  # jsdom browser smoke (run.sh + frontend.smoke.js)
└── .github/workflows/      # build (Rust, no GPU) + Docker (push to ghcr.io)
```

---

## API Endpoints (LibreTranslate API-compatible)

All endpoints accept `application/json`, `application/x-www-form-urlencoded`, or `multipart/form-data`. **Body-size limits are enforced by actix-web's extractors before application code runs**: JSON bodies are capped at **2 MiB** (server-registered `JsonConfig`, pinning actix's current default) and `application/x-www-form-urlencoded` bodies at **2 MiB** (server-registered `FormConfig`, deliberately raised from actix's 32 KiB default — all three content types now share the same cap) — oversized bodies get **413** from the HTTP layer before the server's `--char-limit` validation can produce its 400. Multipart bodies are capped at **2 MiB TOTAL** by a server-registered `actix_multipart::form::MultipartFormConfig::default().total_limit(2 * 1024 * 1024)` in app.rs (overriding actix-multipart's 50 MiB library default, matching the JSON path's cap) — oversized multipart bodies get **400** ("Invalid request payload") from actix-multipart's error handling before `--char-limit` validation (not 413 like JSON/form: actix-multipart's `ResponseError` impl maps its `PayloadError::Overflow` to 400 BAD_REQUEST — pinned by `test_translate_multipart_oversized_body_rejected_by_extracted_limit`). Multipart `q` is a **single string only** — batch `q` arrays are JSON-only (form/multipart fields cannot express arrays; `MPTranslateRequest::into_translate_request` always produces a single text).

**Response headers:** every HTTP response (API answers AND static files) carries `X-Content-Type-Options: nosniff` (actix `DefaultHeaders` middleware registered in app.rs) — stops MIME sniffing from reinterpreting a response's bytes.

| Method | Path              | Notes |
|--------|-------------------|-------|
| POST   | `/translate`      | Body: `{q, source, target, format? (text/html), tone? (neutral/formal/informal), syntax? (default/index-translate), inst_trans_hard?, inst_trans_soft?, inst_trans_genre?, enable_cleanup_reporting?, enable_performance_reporting?, api_key?, alternatives?}` where JSON `q` can be a string or string array. `syntax` overrides the server-level `--translation-syntax` for that request; invalid values return 400. `inst_trans_*` (one constraint per line) are accepted only with `syntax=index-translate` + single `q`; the server assembles the index-translate Chinese instruction scaffold from the raw `q` + fields (a constraint line not shorter than `--chunk-size` or `--char-limit` is rejected early with 400 right after payload extraction; requests whose assembled prompt exceeds chunk size/char limit are rejected 400; with constraints the scaffold is sent ALONE — the generic instruction line is never stacked on top of it; a genre alone is ignored — at least one constraint line is required). Returns `{translatedText, detectedLanguage?}` with array-shaped fields for array `q` |
| POST   | `/detect`         | Body: `{q}` where JSON `q` can be a string or string array. Returns `[{language, confidence}]`; each object also carries `detector` when `--llm-detect` is enabled (`"llm"` = the LLM's answer parsed, `"llm-fallback"` = the LLM path failed — provider error/unparseable/truncated — and whatlang produced the result; the field is absent in default mode, keeping the wire shape unchanged). The detection round-trips honor `--request-deadline`: when > 0 the whole detection runs inside a wall-clock timeout and expiry returns HTTP 504 (previously the deadline applied only to /translate). API-key enforcement applies when `--api-key` is configured (403 "Invalid API key") |
| GET    | `/languages`      | Returns full language list |
| GET    | `/health`         | Service health check (always returns 200) |
| GET    | `/health/backend` | Backend connectivity check (200 OK or 503 error); a 404 from the backend's `/health` probe is treated as reachable (Ollama does not implement `/health`). Both failure states stay HTTP 503 (LibreTranslate-compatible consumers key off the status), but the body's `backend` field distinguishes them: `"Backend not yet initialized"` (provider slot empty — still warming up, or dropped pending recreation) vs `"Backend is not reachable"` (a provider exists but its connectivity probe failed) |
| GET    | `/frontend/settings` | Returns settings JSON (API key mode, char limit, chunk size, etc.) |
| POST   | `/translate_file` | **501 Not Implemented** |
| POST   | `/suggest`        | **501 Not Implemented** |
| POST   | `/run_benchmark`  | **NOT LibreTranslate-compatible.** Hidden benchmark endpoint (hidden page `/benchmark.html`, form-urlencoded only, single `password` field). `--benchmark-password` empty → 403 "Benchmark is not enabled on this server"; absent or wrong password → 403 "Invalid benchmark password" (byte-identical message for both cases); JSON/text/multipart body → 400 "Unsupported content-type"; a concurrent submitter while a run is in progress → 409 "Benchmark is already running" (never queued). Success path: runs the EMBEDDED dataset only against the configured backend (the CLI's `--dataset` file path is never reachable from HTTP), FAILS FAST on the first item's backend failure (the typed error mapped via `map_translation_error` to the same status/message /translate uses — backend-error payload stays in the server log only), and answers the rendered HTML report as `text/html; charset=utf-8` with NO `Content-Security-Policy` header (the report's inline script blocks require it; `X-Frame-Options: DENY` still applies) |

Root `/` serves the embedded frontend (Vue2 + Materialize CSS).

**Translation request validation:** `q`, `source`, `target` required. `source` can be `"auto"` (uses `whatlang-rs` for detection). `target` must match a supported language. Total source text length must not exceed `--char-limit` (default 50000) — requests over this are rejected with 400. The optional `tone` field (when present) is validated against `neutral` | `formal` | `informal`; unknown values are rejected with 400 ("Invalid tone. Supported tones: neutral, formal, informal") — the same treatment as `format`/`syntax` (checked unconditionally, including under `index-translate`, which ignores tone semantically). Text longer than `--chunk-size` (default 5000) is chunked and translated in parallel (a text may produce at most 2048 chunks per request; beyond that it is rejected with 400 before any backend call). JSON `q` arrays are translated concurrently (bounded by the process-wide `--max-parallel` semaphore), capped by `--batch-limit`/`LTE_BATCH_LIMIT` (default 50), with results in input order; on failure a stop flag prevents new backend calls for not-yet-started texts — it is **re-checked inside `ProviderManager::translate` at every commit point** (provider acquisition — before and after the creation-guard wait, so a task parked behind a failing creation chain bails out with the typed `Stopped` sentinel instead of burning its own redundant chain; before budget acquisition; right after acquiring the budget permit; and after every backoff sleep), so queued work drains without dispatching backend calls (request fails with the first error in input order). API key check (if configured) returns 403 (applies to `/detect` as well). Backend auth failure (401 on the chat-completions call) returns 403 "Translation backend error"; a wrong `--backend-api-key` (401 on the model-enumeration endpoints) fails provider creation immediately — no retry chain — and returns 403 "Translation backend authentication failed (check --backend-api-key)". Backend model not found (404) returns 404. Retryable errors (connection refused, timeout, 5xx, 408, 429) are retried with backoff; after `--retry-attempts` they surface as 503. A blank/empty `q` (scalar or a batch item) is rejected with 400 ("q parameter is empty" / "q contains N blank item(s)") — distinct from a truly missing `q`.

## Security & Design Notes

- **Validation errors are visible to unauthenticated callers before the 403 API-key check — deliberate.** Payload-shape 400s ("Invalid request: missing q parameter", missing `source`/`target`, blank `q`, "Unsupported content-type" from `parse_payload`) are returned before the key check runs (`check_params` validates shape first, then the key). This ordering is intentional and not a secret-leak finding: the shape-error messages are fixed strings carrying no server-side detail, so they reveal nothing an attacker could not already guess, while distinguishing shape errors from auth errors lets API clients diagnose malformed requests even without credentials. Do not re-flag this ordering in future reviews.
- **The capacity/DoS family is a consciously accepted threat-model decision for local deployments.** No per-client rate limiting, no `Origin` check on `/translate`/`/detect` (CSRF-style resource consumption; assessed low — responses carry no data the requesting page could not get itself and the same-origin policy blocks reading them), unbounded `--max-parallel` slot-wait at `--request-deadline 0` (the default), and deadline expiry cancelling the client wait (504) but NOT any in-flight backend generation (mid-generation cancellation is not supported by the backends) are all accepted trade-offs for the local-deployment threat model (one user's own machine feeding one local LLM) — see README "Network exposure (threat model)" for the accepted characteristics and their mitigations.

---

## Domain-layer config (`ServerConfig`)

The domain modules (request validation in `request.rs`, the `/translate` pipeline in `translate.rs`, detection in `detection/mod.rs` + `detect.rs`, frontend settings in `endpoints.rs`) read their server settings from **`ServerConfig`** (config.rs) — the domain-layer view of the server settings — instead of from clap's `Args`. `ServerConfig::from_args` is the single CLI → domain mapping point: built once at startup and shared to the handlers as `Arc<ServerConfig>` app data — no HTTP handler reads the raw CLI type anymore. It carries exactly the fields the domain layer reads (no more): `api_key`, `batch_limit`, `benchmark_password`, `char_limit`, `chunk_size`, `disable_cleanup`, `llm_detect`, `request_deadline`, `translation_syntax`. Fields consumed only by the startup/CLI layer stay on `Args`: bind coordinates (`host`/`port`), backend coordinates (`backend_host`/`model`/`backend_api_key`), the retry knobs (mapped onto `ProviderConfig` by `app::create_provider_manager`), `model_recheck_interval`, `backend_timeout` (baked into the factory's shared client), and the benchmark mode/dataset arguments (benchmark mode is CLI tooling, not the domain API) — while `benchmark_password` is a `ServerConfig` field (read by the `POST /run_benchmark` domain handler). A field-swap guard test (`test_server_config_from_args_maps_every_field`) pins the mapping with a distinct sentinel per field — a field silently dropped from `from_args` (or mapped from the wrong source field) would make the CLI flag a no-op and fails the suite.

---

## Architecture — Backend Layer

- `backend/mod.rs` provides a `TranslateProvider` trait with `translate`, `ping`, and `check_model_availability` methods (async, behind `#[async_trait]`; `check_model_availability` defaults to "reachable, availability unknown" so providers without an enumeration endpoint need not implement it) and a `ProviderFactory` trait that constructs providers. `ProviderManager::new` uses the production `OpenAiProviderFactory` (byte-identical `OpenAiProvider::new` behavior); tests inject fakes via `ProviderManager::with_factory` (cfg(test)) to exercise creation/recreation without sockets.
- `OpenAiProvider` (backend/openai.rs) sends system+user prompts to an OpenAI-compatible `/v1/chat/completions` endpoint using reqwest. Non-2xx responses become `BackendError::Http(status)` **without leaking the response body** (body text may contain prompt-echoed user content); empty (`content: null`) and non-JSON 200 bodies, and 2xx bodies exceeding the 4 MiB success-path cap, become `BackendError::Other`. The shared reqwest client (built once by `OpenAiProviderFactory` from `--backend-timeout`) **never follows redirects** (`redirect::Policy::none()`): a 3xx surfaces as a backend error (or a stage fall-through during model enumeration) — following one would send the backend Bearer token and prompt payload to whatever host the `Location` header names.
- `ProviderManager` wraps the provider with:
  - **Retry with exponential backoff** on *retryable* errors only: connection failures, timeouts, HTTP 5xx, HTTP 408, HTTP 429. Non-2xx statuses other than those are permanent (401 auth, 404 routing) and fail immediately.
  - **Automatic provider drop + recreation** when a translation exhausts its retryable-error attempts, or fails with a permanent error
  - **Periodic model availability rechecking** (default every 30s) that recreates the provider if the backend comes back online
  - **Lazy provider creation** on first use (`create_with_retry` runs the model-availability check against the real backend: `/v1/models` list — an empty list is authoritative, not a fall-through — then Ollama's `/api/tags`, then `/health` reachability). Model-enumeration response bodies are **byte-capped at 1 MiB** (`MAX_ENUM_RESPONSE_BYTES` in backend/openai.rs, read via a bounded chunked read with a declared-Content-Length pre-check): a cap-exceeded body or a parse failure falls through to the next stage exactly like a transport failure (cap-exceeded is logged via `tracing::warn!`; a plain parse failure stays silent)
- **Concurrent requests** — no mutex; multiple translation requests can run simultaneously, bounded by the process-wide `--max-parallel` semaphore.
- **`RetryPolicy` + `BackendBudget` (extracted composition)** — the two stateful concerns of the manager's call chains are small owned structs, not loose fields: `RetryPolicy` (built from `--retry-attempts`/`--retry-delay`) owns the attempt cap and the single implementation of the exponential-backoff curve (`base_delay_ms * 2^(attempt-1)`, saturating math, clamped at 60 s) that used to be duplicated verbatim in `translate` and `create_with_retry`; `BackendBudget` (built from `--max-parallel`, floored at 1) owns the process-wide `Semaphore` and maps its (unreachable) closed state to the typed `BackendError::Other("Backend call budget is closed")` so call sites just `?` through it. `ProviderManager` keeps the `ProviderConfig` snapshot (still exposed via `config()`) because `recheck_interval_secs` and the diagnostics still read it. The stop-flag choke points deliberately stay in the manager's call loop rather than moving into `BackendBudget`: the flag is PER-REQUEST pipeline state ("a sibling task of THIS request already failed"), while the budget is a process-wide primitive with no request context — the choke point needs both, and only the manager has both. The curve is pinned by `test_retry_policy_backoff_curve` (incl. the 60 s clamp and the saturating overflow guard) and the floor by `test_backend_budget_floors_at_one_slot`.
- **`ProviderManager::translate(prompt, stopped)` contract** — `stopped: Option<&AtomicBool>` is the request pipeline's shared stop signal. The `/translate` pipeline passes its per-request `StopFlag`; language detection passes the request-level flag created by `detection::detect_texts` (one per request's detection phase — a failed detection raises it, and the remaining sibling detections drain at the manager's choke points); only benchmark mode passes `None` (its round-trips are serial per-item). The manager re-checks it at its choke points — before/after waiting on the creation guard, before the budget queue, once the `--max-parallel` permit is held, and after every backoff sleep — so work queued behind any of those waits drains WITHOUT calling the backend once a sibling has failed; a check that sees the flag set yields the typed `BackendError::Stopped` sentinel so the caller can distinguish "skipped because a sibling failed" from "I failed". In-flight calls complete — there is no mid-call abort.
- **Creation-wait semantics** — concurrent requests that miss the provider wait (unboundedly) on the creation guard for the (bounded) creation chain behind it, so a legitimately slow backend creation no longer surfaces as a spurious "another request is (re)creating" 2-second 503.

---

## Design dispositions (closed review findings)

Findings from the architecture review that were examined and deliberately left as-is. Each is closed either way — re-litigate only with new evidence:

- **`LanguageDetector::detect` stays infallible, with the in-band whatlang fallback.** The `LlmDetector` fallback (provider error / unparseable or truncated LLM answer → run the local whatlang detector, tag the result `LangDetect.detector = Some("llm-fallback")`) is the detector's documented contract, not an incidental detail — the struct docs name it. Making the trait `-> Result<LangDetect, _>` would move the fallback decision to EVERY caller: the `detect_texts` orchestrator, **and** `benchmark.rs`, a direct `LlmDetector::detect` consumer that lives in CLI-tooling territory (kept on `Args` deliberately — see Domain-layer config). The only sensible decision at every site is the same one ("run whatlang + tag `llm-fallback`"), so the fallback logic would be duplicated instead of centralized, and `LangDetect.detector` would acquire two meanings across layers ("who answered" vs "who answered after degradation"). The wire output is byte-identical under either design.
- **The hand-rolled `Value` response shaping stays.** `QueryText::shaped_translated_text` / `shaped_empty_alternatives` build the two wire fields as `serde_json::Value` (scalar vs array for `translatedText`; `[]` vs `[[], …]` for `alternatives`). A typed `Shaped<T> { Single(T), Batch(Vec<T>) }` was considered and rejected as not strictly simplifying: the two fields have ASYMMETRIC single shapes (scalar vs empty array — the enum models one naturally and the other awkwardly, as `Shaped::Single(Vec::new())`), the `translatedText` path carries a defensive `Value::Null` branch for an unreachable empty-result case that has no typed counterpart, and the `TranslateResponse` fields would stay `Value`-typed anyway (the enum would merely be a construction detail). The two constructors are small, local, and byte-pinned by tests; revisit if a third shaped field appears.
- **The syntax asymmetry between `/detect` (server-level) and `/translate` auto-detection (request-effective) stays.** Under `--llm-detect` the two endpoints can send different detection prompts for the same text: the `/detect` handler builds its detection prompt from `config.translation_syntax` — the `--translation-syntax` setting as configured at startup (the endpoint's wire body is just `{q}` plus an optional `api_key`; it has no syntax field of its own) — while the `/translate` pipeline first resolves the request-effective syntax (the per-request `syntax` field overrides the server-level setting) and passes *that* to the same `detect_texts` orchestration when `source` is `"auto"`. The syntax only shapes the LLM detection prompt itself (default syntax: English instruction + system message; index-translate: Chinese instruction, no system message, `temperature: 0`), and the `<language> <score>` answer format is identical in both, so both outputs are correct for their respective inputs; in default (whatlang-direct) mode the asymmetry is unobservable at all (`WhatlangDetector` takes no syntax). Closed as-is rather than changing wire behavior: the `/detect` response shape (`[{language, confidence}]` plus the optional `detector` field) has no syntax field to carry, and the request-level `syntax` override is a deliberate `/translate`-only capability — it steers the translation prompt, not just the detection prompt. The alternative — an optional backward-compatible `syntax` field on `/detect` — was considered and deferred as unnecessary for the current single-user threat model. Closed — do not re-flag in future review cycles absent new evidence.

---

## Prompting

`prompt.rs` builds a system/user pair:
- **System prompt** instructs the model to be an expert translator, capture nuances, preserve meaning, never add explanations. For `format=html`, additionally says to preserve HTML tags.
- **User prompt** format depends on source language:
  - `auto`: `"Translate the text below to {target}.\n\nText: {q}\n\n{target}:\n"`
  - specified: `"Translate the text below from {source} to {target}.\n\n{source}: {q}\n\n{target}:\n"`

The final input is wrapped as a single user message: `system + "\n\n" + user`.

**index-translate syntax** (`--translation-syntax index-translate` or per-request `syntax`): Chinese instruction prompt built from the languages' Chinese names (e.g. `请将以下英语文本翻译为中文，直接输出翻译结果，不要进行任何解释。`), no system message (omitted from the `messages` array), `temperature: 0` added to the request body, `tone` ignored, and a leading `think`-block stripped from the response (text after the first closing `think` tag, then trim). Prompt composition matches the upstream reference client exactly one instruction source: without instTrans constraints the generic instruction line plus `q` is sent; **with constraints the scaffold alone is sent** (its subject line `请将以下…并且严格遵循所有约束要求。` is the instruction; with `format=html` the HTML-preservation clause moves into the scaffold header). Same-language requests (source == target) also reach the backend (constrained rewrite), and a response that is empty after stripping is rejected with 502 rather than echoing the input.

---

## Languages

- 50+ languages defined in `languages.rs` with aliases (e.g., `zh` → Chinese simplified, `zt` → traditional, `pb` → Brazilian Portuguese).
- Detection via `whatlang-rs` with an allowlist of supported languages. Confidence scaled to 0-100.

---

## Post-processing (`improve_formatting`)

After translation, the function:
- Trims trailing/leading punctuation to match the source (if source ends with `! ? . , ; 。` and translation differs, replace or remove mismatched punctuation).
- Mirrors source casing: if all-lowercase → lowercase result; if all-uppercase → uppercase. If first char case differs → flip result's first char to match source.

---

## Error Handling

- **Request-validation split (wire shape vs domain semantics) — the decision rule for which error belongs where.** Validation is split across `request.rs` and `translate.rs` at the wire/domain boundary, and the split follows where the check runs: wire-shape violations — unsupported content-type, unparseable JSON/form body, body over the extractor cap, missing or blank `q`, missing `source`/`target`, the API-key gate, the batch-size limit, and total source-text length over `--char-limit` — are produced as the wire `ErrorResponse` in `request.rs` (the shared validation gate both endpoints run before any pipeline work); domain violations on a well-formed wire body — invalid `format`/`syntax`/`tone` values, unsupported `source`/`target` language, instTrans misuse (including the server-assembled prompt's length), and the 2048-chunk cap — are produced as the domain `TranslateError::InvalidRequest` in `translate.rs` and mapped to the wire `ErrorResponse` exactly once at the `/translate` boundary (the same 400 at the wire either way). In doubt: a check that `/detect` must enforce too belongs in the `request.rs` shared gate; a check that only the `/translate` pipeline enforces belongs in `translate.rs`. The full ordered rejection contract (which step fires first) is documented in `request.rs`'s module docs.
- **BackendError enum** with `Http(status)` (non-2xx backend response; `Display` is `"Backend HTTP error <status>"` — no body leakage), `ModelNotFound` (model not available on the backend; message carries the model list), `Retryable` (transport-level: connection refused, timeout), `Auth` (backend rejected our credentials — HTTP 401 on the model-enumeration endpoints `/v1/models` / Ollama `/api/tags` during provider creation; permanent, **not** retryable: creation fails immediately with no backoff chain, `/translate` answers 403 "Translation backend authentication failed (check --backend-api-key)", and the periodic rechecker treats repeated 401s as a logged no-op), `Stopped` (internal sentinel — "Translation call not dispatched: a sibling task of this request already failed": the manager saw the request's stop flag at the permit/backoff choke point and skipped the backend call; **never user-facing** — the pipeline maps it to `PipelineError::Stopped` before wire mapping, so the client error stays the first real failure), and `Other` (backend-side failure that is neither status-classified nor retryable: empty `content: null` response, non-JSON body, 2xx body exceeding the 4 MiB success-path cap, etc.; surfaces as HTTP 502 "Backend returned an unusable response; please try again" — a permanent wire-level failure, distinct from the transient 503 family). `is_retryable()` is the single classification point: `Retryable`, `Http(status >= 500)`, `Http(408)`, and `Http(429)` retry; everything else (incl. `Auth` and `Stopped`) fails immediately.
- ProviderManager detects retryable errors by type (no string matching) and retries them on the SAME provider with backoff; the provider is dropped only when retryable attempts are exhausted (or on a permanent error), after which the next request or the periodic rechecker recreates it.
- Client errors from the chat-completions call (401 → 403 "Translation backend error", 404 → 404 "Translation backend returned not found") are returned immediately.
- Empty backend responses (e.g. a thinking-block-only reply, or a reply that post-processing reduces to empty) are rejected with 502 ("Backend returned an empty response; please try again"). A reply that survives formatting but carries no content (e.g. a lone punctuation mark mirrored from the source) is rejected with 502 ("Backend response contained no translatable content; please try again") — the message distinguishes "nothing came back" from "something came back that is not a translation". The same-language identity fast-path (source == target in `default` syntax) echoes the input without any backend call and is exempt from the content-free check.
- Retried (connection refused, timeout, 5xx, 408, 429) errors that exhaust `--retry-attempts` surface by error class: transport-level exhaustion (`BackendError::Retryable`) → HTTP 503 "Backend temporarily unavailable"; HTTP-status exhaustion (`BackendError::Http(5xx/408/429)`) → HTTP 503 "Translation backend error".

---

## Roadmap / Known Limitations (from README)

- **No `/translate_file`** — files not supported.
- **Long texts ARE chunked** (paragraph → sentence → fixed-size fallback, `--chunk-size`), but there is no DeepL-style user-facing sentence/line splitting option.
- **Language detection weak for short texts** — plan to port LexiLang to Rust.
- **No CLI inference mode** — currently only server mode.
- **Not available as a library** — no Python bindings yet.
- **Benchmark mode** — existing benchmark with built-in dataset can be expanded.
- **Remove `'unsafe-eval'` from the frontend CSP** — Vue 2's in-DOM template compiler requires `eval()`; pre-compiling the `#app` template (`vue-template-compiler` / small Vite build step) would let `script-src 'self'` suffice (plan in README roadmap).
- **Unbounded budget-queue wait when `--request-deadline` is 0 (default)** — a request waiting for a process-wide `--max-parallel` slot has no wait bound: with a slow or hung backend, one in-flight call can hold a slot up to `--backend-timeout` seconds, times `--retry-attempts` (permits are held only during in-flight calls — provider creation and backoff waits do not hold a slot). Set a non-zero `--request-deadline` so queued requests fail with 504 instead of waiting indefinitely (the server prints a startup `WARNING` when `--request-deadline` is 0 — see README "Startup Warnings").
- **Worst-case retry chain durations** (computed from `backend/mod.rs`: each in-flight backend call is bounded by `--backend-timeout`; backoff wait after failed attempt *n* is `--retry-delay` ms × 2^(n−1), clamped at 60 s; `--retry-attempts` is bounded 1..=20): at DEFAULTS (`--retry-attempts 5`, `--retry-delay 1000`, `--backend-timeout 120`): (1) one backend call chain = 5 × 120 s + (1+2+4+8) s backoff = **615 s ≈ 10 min 15 s**; (2) the provider-CREATION chain against a backend that accepts TCP but never answers HTTP (all three probe stages `/v1/models` → `/api/tags` → `/health` burn the full 120 s each) = 5 attempts × 3 × 120 s + 15 s backoff = **1815 s ≈ 30 min 15 s**, held behind the creation guard (concurrent waiters queue unboundedly behind it — see "Creation-wait semantics"). At the maximum `--retry-attempts 20` the numbers extend to **3243 s ≈ 54 min** (call chain: 20 × 120 s + 843 s of backoff — waits hit the 60 s clamp from the 7th wait onward) and **8043 s ≈ 2 h 14 min** (creation chain: 20 × 360 s + 843 s). A `/translate` that must first create the provider stacks both chains (≈ 40 min 30 s at defaults). A non-zero `--request-deadline` caps the client-visible side of all of this (504 on expiry); `--backend-timeout 0` removes the per-call bound entirely, making the chains unbounded (startup `WARNING` fires).

---

## Docker

- **Image:** `ghcr.io/l3tum/ltengine:main` (built from `Dockerfile`, fully static musl binary).
- **Environment:** `LTE_MODEL` (AI model ID; placeholder default `your-model`, replace with a fitting model), `LTE_BACKEND_HOST` (default `localhost:11434`). Every CLI option has an `LTE_*` env binding (see the README options table); the Dockerfile sets `LTE_BACKEND_HOST`/`LTE_MODEL` as the image defaults.
- **docker-compose.yml** includes an optional Ollama service with GPU reservation.

---

## Dependencies

| Crate | Purpose |
|-------|---------|
| `actix-web` | HTTP server, routing |
| `actix-multipart` | Multipart form handling |
| `clap` | CLI argument parsing (derive + env) |
| `serde`/`serde_json` | JSON serialization |
| `reqwest` | HTTP client for backend communication (rustls) |
| `async-trait` | Async trait support |
| `tokio` | Async runtime (time, sync, signal) |
| `futures` | `join_all` for parallel chunk/batch translation |
| `whatlang` | Local language detection |
| `subtle` | Constant-time API-key comparison |
| `static-files` | Build-time embedding of `./resources` (build-dependency + runtime) |
| `tracing` | Structured event logging for server-side events |
| `tracing-subscriber` | Log writer + `RUST_LOG` env filter |
| `bytes` | Byte buffers for the embedded static-file handler |
| `bleuscore` | BLEU scoring (optional, `benchmark` feature — default on) |

---

## Testing

The test suite lives in `ltengine/src/tests/`, split by domain from the
former monolithic `src/tests.rs`:
- `support.rs` — shared mock `TranslateProvider` implementations and test
  helpers (no tests of its own)
- `app.rs` — server-setup behavior (nosniff response header, shutdown drain
  window, CLI-args → provider-config mapping, and the production `App`
  wiring itself: `test_build_app_exposes_production_routes_and_body_caps`
  runs `crate::app::build_app` — the exact builder `run_server` serves —
  pinning route presence, the 2 MiB JSON body cap, the static fall-through,
  and the security response headers)
- `benchmark.rs` — benchmark-mode coverage (ground-truth language lookup,
  embedded-corpus shape/language validation, mock-factory end-to-end runs:
  dataset parsing, per-item execution, provider call counts, HTML report shape)
  plus the `POST /run_benchmark` endpoint
  (gate polarity matrix, form-urlencoded-only content-type dispatch,
  single-flight 409, fail-fast Abort-policy error mapping, and the no-CSP
  HTML report response shape)
- `prompt.rs` — prompt/scaffold assembly and translation-syntax wire semantics
- `backend.rs` — provider-manager behavior (retry classification, provider drop, /health sanitization, injected-`ProviderFactory` creation/recreation paths)
- `backend_http.rs` — `OpenAiProvider` + `ProviderManager` wire behavior against an in-process actix mock backend on 127.0.0.1 (status→BackendError mapping, retryability, model-listing stages, lazy creation, thundering-herd guard)
- `request.rs` — request wire shapes, validation, and CLI argument checks
- `translate.rs` — /translate pipeline behavior (chunking, instTrans constraints, thinking blocks, error mapping, identity fast-path)
- `detection.rs` — LLM language-detector fallback behavior
- `postprocess.rs` — thinking-block stripping and formatting/punctuation post-processing
- `frontend.rs` — frontend asset shape (index.html script order, settings, languages.json, CSP)
- `languages.rs` — language-table invariants (unique internal/wire codes, lookup round-trips through both keys, non-empty display data, well-known alias spot-checks)

Tests use mocks; no external network calls. `backend_http.rs` binds a
mock actix backend to 127.0.0.1 on an ephemeral port (loopback only).
Frontend pure-helper tests (`resources/static/inst-trans.test.js`, Node)
and the jsdom browser smoke (`smoke/frontend.smoke.js`, against a running
binary) cover the client side.

---

## Pre-Completion Checklist

**Before declaring any task as done, the following must pass:**

1. **`cargo check`** — no compilation errors, no warnings
2. **`cargo test`** — all unit tests pass
3. **`cargo fmt -- --check`** — code is formatted consistently (rustfmt default config)
4. **`cargo clippy --all-targets --all-features -- -D warnings`** — clippy clean with `-D warnings` under the crate's declared lints (the member declares only the two rust lints noted above; `clippy::pedantic` is enabled nowhere — see Contributing & Coding Style)

**Additionally, CI runs (see `.github/workflows/build.yml`):**
- **MIRI** (`make miri`) — detects undefined behavior in safe/unsafe code paths (even without unsafe code, std lib internals can UB). All tests use mocks, so no real network syscalls. Requires the Rust nightly toolchain (`rustup install nightly`).
- **cargo-deny** (`make deny`) — license compliance, security advisories, banned crate checks (config in `deny.toml`)

**MIRI coverage boundaries.** Every `#[cfg(not(miri))]` exclusion in the crate is listed below, individually — the standing rule is that any NEW gate must add its own entry here before merge, so exclusions cannot silently accumulate:

- `ltengine/src/tests/mod.rs` — `mod backend_http` is excluded as a whole: the wire-layer tests bind loopback sockets, and MIRI does not support network syscalls.
- `ltengine/src/chunking.rs` — `test_chunk_text_large_input_is_linear`: a wall-clock performance guard on a 500k-character input; under the MIRI interpreter (100–1000× slower than native) the bound would false-fail.
- `ltengine/src/tests/request.rs` — `test_translate_oversized_json_payload_maps_to_generic_error`: building + transmitting + parsing a ~2 MiB JSON payload under the interpreter takes an unreasonably long time (runtime cost, not flakiness).
- `ltengine/src/tests/request.rs` — `test_translate_multipart_oversized_body_rejected_by_extracted_limit`: same runtime-cost reason (~2 MiB multipart body under the interpreter).
- `ltengine/src/tests/request.rs` — `test_translate_multipart_under_library_default_limit_succeeds`: same runtime-cost reason (~2 MiB body under the interpreter).
- `ltengine/src/tests/app.rs` — `test_build_app_oversized_json_body_maps_to_413_generic_payload_error`: building + transmitting + parsing a ~2 MiB JSON payload under the interpreter takes an unreasonably long time (runtime cost; same precedent as the mirrored-app twins above).
- `ltengine/src/tests/app.rs` — `test_build_app_oversized_multipart_body_maps_to_400_generic_payload_error`: same runtime-cost reason (~2 MiB multipart body under the interpreter).
- `ltengine/src/tests/translate.rs` — `test_translate_request_deadline_expires_while_waiting_for_budget_slot`: real-time deadline-vs-queued-text semantics (a 1 s `--request-deadline` must fire while a 2 s provider sleep holds the only `--max-parallel` slot); under the MIRI interpreter the wall-clock budget is distorted and the deadline would not fire inside the intended window.
- `ltengine/src/tests/benchmark.rs` — `test_run_benchmark_text_mode_executes_every_dataset_item`: bleuscore's BLEU scoring runs on rayon, whose crossbeam-epoch interior trips MIRI's experimental Stacked Borrows model (a known third-party-unsafe false-positive class).
- `ltengine/src/tests/benchmark.rs` — `test_run_benchmark_html_mode_writes_substituted_report`: the report write hits the real filesystem; MIRI's isolation mode blocks `open` for file creation.
- `ltengine/src/tests/benchmark.rs` — `test_run_benchmark_empty_dataset_rejected_before_any_backend_call`: the temp dataset file write hits the real filesystem; MIRI's isolation mode blocks `open` for file creation.
- `ltengine/src/tests/benchmark.rs` — `test_run_benchmark_unreadable_dataset_file_ends_run_before_backend_and_report`: `run_benchmark`'s dataset read performs `open`, and MIRI's isolation aborts on any `open` syscall — even one targeting a nonexistent path.
- `ltengine/src/tests/benchmark.rs` — `test_run_benchmark_llm_detect_reports_llm_accuracy_and_brier`: report write hits the real filesystem, and bleuscore runs on rayon (both reasons above).
- `ltengine/src/tests/benchmark.rs` — `test_run_benchmark_llm_detect_thinking_only_answer_falls_back_to_whatlang`: same (real-filesystem report write + rayon/bleuscore).
- `ltengine/src/tests/benchmark.rs` — `test_run_benchmark_chart_labels_are_js_literal_safe`: same (real-filesystem report write + rayon/bleuscore).
- `ltengine/src/tests/benchmark.rs` — `test_run_benchmark_bleu_verbatim_prediction_scores_full_marks`: same (real-filesystem report write + rayon/bleuscore).
- `ltengine/src/tests/benchmark.rs` — `test_run_benchmark_malformed_dataset_json_rejected_before_any_backend_call`: the temp dataset file write hits the real filesystem; MIRI's isolation mode blocks `open` for file creation.
- `ltengine/src/tests/benchmark.rs` — `test_run_benchmark_endpoint_success_serves_html_report_without_csp`: the web endpoint's success path runs the embedded dataset through bleuscore's BLEU scoring, which runs on rayon (crossbeam-epoch interior trips MIRI's experimental Stacked Borrows model — a known third-party-unsafe false-positive class). The OTHER `/run_benchmark` endpoint tests (gate polarity matrix, content-type dispatch, single-flight 409, the item-0 Abort-policy error-mapping test) all fail BEFORE any item is scored and are MIRI-safe.
- `ltengine/src/tests/benchmark.rs` — `test_run_benchmark_endpoint_abort_policy_aborts_on_third_item_after_two_successes`: the run does NOT fail before scoring — its two successful items are BLEU-scored through bleuscore, which runs on rayon (crossbeam-epoch interior trips MIRI's experimental Stacked Borrows model — a known third-party-unsafe false-positive class).

So in this project MIRI does NOT cover: the wire-layer socket behavior in `tests::backend_http` (status→BackendError mapping against a live mock backend, retryability on the wire, model-enumeration stages, lazy creation, the thundering-herd guard), wall-clock performance assertions, the ~2 MiB body-cap tests, and the filesystem-writing / BLEU-scoring benchmark paths.

**SIGTERM drain coverage boundary.** The SIGINT/SIGTERM bounded-drain wiring in `app.rs` — `disable_signals()` + spawned server task + `ServerHandle::stop(true)` + custom `SignalKind::terminate()` listener — has no process-level test. It is pinned only by the pure arithmetic test `test_shutdown_drain_secs_boundaries` (`ltengine/src/tests/app.rs`), the "Verification note" doc comment at `app.rs`, and the smoke test's SIGTERM `kill` of the spawned server (`smoke/run.sh`) with zero in-flight requests. A regression force-dropping workers or deadlocking the `stop(true)` await would pass the suite; a spawned-process integration test (slow request in flight + SIGTERM + assert the in-flight request completes within the drain window, then the process exits) is the known gap-filler if ever wanted.

A **Makefile** is provided at the root with targets: `check`, `fmt`, `fmt-check`, `clippy`, `test`, `test-js` (frontend pure-helper tests, Node), `dom-test` (jsdom regression test for the benchmark report's expandable rows and chart layout — runs `node smoke/benchmark-report.dom.js`, file-based, no server needed; shares the `smoke/` jsdom dependency), `lint-js` (Prettier check over the handwritten frontend JS only), `checksums` (SHA256 integrity pin of the vendored JS/CSS/fonts (+ favicon) — `ltengine/resources/static/SHA256SUMS`), `miri`, `deny`, `smoke` (browser-level jsdom click-through against a locally started binary; requires `npm install` in `smoke/`), `all` (full suite). Use these for convenience. `all` includes `test-js` and `dom-test` (and `smoke` runs a built binary), so Node.js >= 18 is required for the full suite — Rust-only contributors can run `check` / `fmt` / `clippy` / `test` individually to skip the JS parts.

All of these are integrated into the GitHub Actions CI pipeline (`build.yml`). If any fail, the task is NOT complete.

---

## Contributing & Coding Style

- `missing_docs = "warn"` and `missing_debug_implementations = "warn"` are declared explicitly in `ltengine/Cargo.toml [lints.rust]` but are **inert for this binary-only crate**: rustc fires them only on items publicly visible from the crate root, and in a bin crate with private top-level modules nothing qualifies — doc and `Debug` coverage is maintained by manual audit instead. `clippy::pedantic` is not enabled anywhere (there is no workspace lints table, and the member's `[lints]` table lists only the two rust lints), so `cargo clippy -- -D warnings` runs without pedantic enabled.
- Add missing documentation to public items. All error enums/structs need `Debug`. Documented exception: `LangDetect` is intentionally `Debug`-less (never logged or printed — see its struct doc comment in ltengine/src/languages.rs) so Debug-coverage audits do not re-flag it.
- Use `Result` for error propagation; errors are typed domain enums (`TranslateError`, `BackendError`, …) mapped to the wire at the HTTP boundary — the crate uses neither `anyhow` nor `thiserror`.
- Frontend is originally based on the LibreTranslate Vue2 + Materialize CSS (static files, not a separate app).
