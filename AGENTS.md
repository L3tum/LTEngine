# LTEngine — AGENTS.md (Cheat Sheet)

**What:** Local, self-hosted AI machine translation API (Rust), LibreTranslate API-compatible, powered by an external inference backend via the OpenAI `/chat/completions` API (e.g., Ollama, vLLM, llama.cpp server).  
**License:** AGPL-3.0. **Edition:** Rust 2024. **Default port:** 5050.

---

## Build / Run

**Important:** After making any code changes, run `make all` (or `make check && make fmt && make test && make clippy`) to ensure the full suite passes before committing. This includes compilation, formatting, tests, and clippy lint checks. CI will also run MIRI (`make miri`) and cargo-deny (`make deny`) which require the nightly toolchain — ensure those pass as well before merging.

```bash
git clone <repo> && cd LTEngine
cargo build --release   # static musl binary, no GPU features needed
./target/release/ltengine --backend-host localhost:11434 -m gemma3-4b
```

**CLI args:**
- `--backend-host` — inference server address (default `localhost:11434` for Ollama)
- `-m MODEL_ID` — model name (passed to backend, any string accepted)
- `--host/--port` — bind address (default `0.0.0.0:5050`)
- `--api-key` — require this key on incoming translation requests (server-side auth)
- `--backend-api-key` — API key sent to backend as Bearer token (backend auth)
- `--retry-attempts` — max retry attempts (default 5)
- `--retry-delay` — base backoff delay in ms (default 1000)
- `--model-recheck-interval` — periodic model availability recheck interval in seconds (0 to disable, default 30)
- `--char-limit` — maximum total character length of source text; requests exceeding this are rejected (default 50000)
- `--chunk-size` — maximum size of individual translation chunks (default 5000); text longer than this is chunked (must be >= 256, rejected at startup)
- `--max-parallel` — max concurrent backend LLM calls per /translate request: chunks of a long text, texts of a batch `q`, and (with `--llm-detect`) detection calls all share this bound (default 2)
- `--batch-limit` — max number of strings accepted in JSON `q` arrays (default 50)
- `--translation-syntax` — prompt format sent to the backend: `default` (current behavior) or `index-translate` (bilibili Index-Translate model family); env var `LTE_TRANSLATION_SYNTAX` (default `default`)

The service retries with exponential backoff if the backend is unreachable. Models are NOT auto-downloaded — the backend must have the model pre-loaded.

---

## Project Structure

```
LTEngine/
├── Cargo.toml              # workspace root, lints (pedantic, missing_docs)
├── AGENTS.md               # this file
├── ltengine/               # the actual crate
│   ├── Cargo.toml          # dependencies (no GPU features)
│   ├── build.rs            # embeds `./resources` via `static_files` into binary
│   ├── resources/          # LTEngine frontend (originally based on LibreTranslate Vue2 + Materialize)
│   └── src/
│       ├── main.rs         # CLI args, HTTP routes, health endpoints
│       ├── app.rs          # Actix app wiring (middleware, routes)
│       ├── endpoints.rs    # /languages, /detect, /frontend/settings, health endpoints
│       ├── backend/        # TranslateProvider trait, OpenAiProvider, ProviderManager with retry/recheck
│       ├── prompt.rs       # PromptBuilder → system+user prompt templates (incl. instTrans scaffold)
│       ├── translate.rs    # POST /translate handler + chunked translation pipeline
│       ├── detection/      # LanguageDetector trait, whatlang + LLM detectors
│       ├── chunking.rs     # paragraph/sentence/fixed-size chunking
│       ├── postprocess.rs  # thinking-block stripping, trailing-punctuation + case mirroring
│       ├── cleanup.rs      # invisible-Unicode cleanup of LLM output
│       ├── request.rs      # TranslateRequest wire shapes, payload parsing, validation
│       ├── languages.rs    # supported language list, whatlang detection, aliases
│       ├── static_handler.rs  # embedded frontend serving + CSP header
│       ├── benchmark.rs    # --benchmark mode (BLEU + detection calibration)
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

All endpoints accept `application/json`, `application/x-www-form-urlencoded`, or `multipart/form-data`.

| Method | Path              | Notes |
|--------|-------------------|-------|
| POST   | `/translate`      | Body: `{q, source, target, format? (text/html), syntax? (default/index-translate), inst_trans_hard?, inst_trans_soft?, inst_trans_genre?, api_key?, alternatives?}` where JSON `q` can be a string or string array. `syntax` overrides the server-level `--translation-syntax` for that request; invalid values return 400. `inst_trans_*` (one constraint per line) are accepted only with `syntax=index-translate` + single `q`; the server assembles the Index-Translate Chinese instruction scaffold from the raw `q` + fields (a constraint line not shorter than `--chunk-size` or `--char-limit` is rejected early with 400 right after payload extraction; requests whose assembled prompt exceeds chunk size/char limit are rejected 400; with constraints the scaffold is sent ALONE — the generic instruction line is never stacked on top of it; a genre alone is ignored — at least one constraint line is required). Returns `{translatedText, detectedLanguage?}` with array-shaped fields for array `q` |
| POST   | `/detect`         | Body: `{q}` where JSON `q` can be a string or string array. Returns `[{language, confidence}]` |
| GET    | `/languages`      | Returns full language list |
| GET    | `/health`         | Service health check (always returns 200) |
| GET    | `/health/backend` | Backend connectivity check (200 OK or 503 error) |
| GET    | `/frontend/settings` | Returns settings JSON (API key mode, char limit, chunk size, etc.) |
| POST   | `/translate_file` | **501 Not Implemented** |
| POST   | `/suggest`        | **501 Not Implemented** |

Root `/` serves the embedded frontend (Vue2 + Materialize CSS).

**Translation request validation:** `q`, `source`, `target` required. `source` can be `"auto"` (uses `whatlang-rs` for detection). `target` must match a supported language. Total source text length must not exceed `--char-limit` (default 50000) — requests over this are rejected with 400. Text longer than `--chunk-size` (default 5000) is chunked and translated in parallel (a text may produce at most 2048 chunks per request; beyond that it is rejected with 400 before any backend call). JSON `q` arrays are translated concurrently (bounded by `--max-parallel`), capped by `--batch-limit`/`LTE_BATCH_LIMIT` (default 50), with results in input order; on failure a stop flag prevents new backend calls for not-yet-started texts (request fails with the first error in input order). API key check (if configured) returns 403. Backend auth failure (401) returns 403. Backend model not found (404) returns 404. Transient errors (connection, timeout) are retried.

---

## Architecture — Backend Layer

- `backend.rs` provides a `TranslateProvider` trait with `translate` and `ping` methods.
- `OpenAiProvider` sends system+user prompts to an OpenAI-compatible `/v1/chat/completions` endpoint using reqwest.
- `ProviderManager` wraps the provider with:
  - **Retry with exponential backoff** on transient errors (timeouts, connection issues, HTTP 5xx)
  - **Automatic provider recreation** when backend becomes unreachable
  - **Periodic model availability rechecking** (default every 30s) that recreates provider if backend comes back online
- **Concurrent requests** — no mutex; multiple translation requests can run simultaneously.

---

## Prompting

`prompt.rs` builds a system/user pair:
- **System prompt** instructs the model to be an expert translator, capture nuances, preserve meaning, never add explanations. For `format=html`, additionally says to preserve HTML tags.
- **User prompt** format depends on source language:
  - `auto`: `"Translate the text below to {target}.\n\nText: {q}\n\n{target}:\n"`
  - specified: `"Translate the text below from {source} to {target}.\n\n{source}: {q}\n\n{target}:\n"`

The final input is wrapped as a single user message: `system + "\n\n" + user`.

**Index-Translate syntax** (`--translation-syntax index-translate` or per-request `syntax`): Chinese instruction prompt built from the languages' Chinese names (e.g. `请将以下英语文本翻译为中文，直接输出翻译结果，不要进行任何解释。`), no system message (omitted from the `messages` array), `temperature: 0` added to the request body, `tone` ignored, and a leading `think`-block stripped from the response (text after the first closing `think` tag, then trim). Prompt composition matches the upstream reference client exactly one instruction source: without instTrans constraints the generic instruction line plus `q` is sent; **with constraints the scaffold alone is sent** (its subject line `请将以下…并且严格遵循所有约束要求。` is the instruction; with `format=html` the HTML-preservation clause moves into the scaffold header). Same-language requests (source == target) also reach the backend (constrained rewrite), and a response that is empty after stripping is rejected with 502 rather than echoing the input.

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

- **BackendError enum** with `Http` (HTTP status code), `ModelNotFound` (model not available on the backend; message carries the model list), and `Retryable` (network issues) variants.
- ProviderManager detects `Retryable` errors by type (no string matching), recreates the provider, and retries the translation.
- Client errors (401 → 403 Forbidden, 404 → 404 Model not found) are returned immediately.
- Empty backend responses (e.g. a thinking-block-only reply, or a reply that post-processing reduces to empty) are rejected with 502 ("Backend returned an empty response; please try again"). A reply that survives formatting but carries no content (e.g. a lone punctuation mark mirrored from the source) is rejected with 502 ("Backend response contained no translatable content; please try again") — the message distinguishes "nothing came back" from "something came back that is not a translation".
- Transient connection/timeout errors trigger provider recreation + retry loop.

---

## Roadmap / Known Limitations (from README)

- **No `/translate_file`** — files not supported.
- **No sentence splitting** — long texts sent as-is; should chunk/translate/merge.
- **Language detection weak for short texts** — plan to port LexiLang to Rust.
- **No CLI inference mode** — currently only server mode.
- **Not available as a library** — no Python bindings yet.
- **Benchmark mode** — existing benchmark with built-in dataset can be expanded.
- **Remove `'unsafe-eval'` from the frontend CSP** — Vue 2's in-DOM template compiler requires `eval()`; pre-compiling the `#app` template (`vue-template-compiler` / small Vite build step) would let `script-src 'self'` suffice (plan in README roadmap).

---

## Docker

- **Image:** `ghcr.io/l3tum/ltengine:main` (built from `Dockerfile`, fully static musl binary).
- **Environment:** `MODEL` (model ID), `BACKEND_HOST` (default `localhost:11434`), `HF_HOME` (unused, legacy).
- **docker-compose.yml** includes an optional Ollama service with GPU reservation.

---

## Dependencies

| Crate | Purpose |
|-------|---------|
| `actix-web` | HTTP server, routing, multipart |
| `clap` | CLI argument parsing |
| `serde`/`serde_json` | JSON serialization |
| `reqwest` | HTTP client for backend communication |
| `async-trait` | Async trait support |
| `tokio` | Async runtime (time, rt-multi-thread) |
| `whatlang` | Language detection |
| `actix-web-static-files` | Serve frontend from embedded resources |
| `static-files` | Build-time embedding of `./resources` |
| `encoding_rs` | UTF-8 decoding during token generation |
| `anyhow`/`thiserror` | Error handling |
| `actix-multipart` | Multipart form handling |

---

## Testing

The test suite lives in `ltengine/src/tests/`, split by domain from the
former monolithic `src/tests.rs`:
- `support.rs` — shared mock `TranslateProvider` implementations and test
  helpers (no tests of its own)
- `prompt.rs` — prompt/scaffold assembly and translation-syntax wire semantics
- `backend.rs` — provider-manager behavior (retry, provider drop, /health sanitization)
- `request.rs` — request wire shapes, validation, and CLI argument checks
- `translate.rs` — /translate pipeline behavior (chunking, instTrans constraints, thinking blocks, error mapping)
- `detection.rs` — LLM language-detector fallback behavior
- `postprocess.rs` — thinking-block stripping and formatting/punctuation post-processing
- `frontend.rs` — frontend asset shape (index.html script order, settings, languages.json, CSP)

All tests use mocks — no real network calls. Frontend pure-helper tests
(`resources/static/inst-trans.test.js`, Node) and the jsdom browser smoke
(`smoke/frontend.smoke.js`, against a running binary) cover the client side.

---

## Pre-Completion Checklist

**Before declaring any task as done, the following must pass:**

1. **`cargo check`** — no compilation errors, no warnings
2. **`cargo test`** — all unit tests pass
3. **`cargo fmt -- --check`** — code is formatted consistently (rustfmt default config)
4. **`cargo clippy --all-targets --all-features -- -D warnings`** — clippy pedantic lints clean (workspace lints apply)

**Additionally, CI runs (see `.github/workflows/build.yml`):**
- **MIRI** (`make miri`) — detects undefined behavior in safe/unsafe code paths (even without unsafe code, std lib internals can UB). All tests use mocks, so no real network syscalls. Requires the Rust nightly toolchain (`rustup install nightly`).
- **cargo-deny** (`make deny`) — license compliance, security advisories, banned crate checks (config in `deny.toml`)

A **Makefile** is provided at the root with targets: `check`, `fmt`, `fmt-check`, `clippy`, `test`, `test-js`, `miri`, `deny`, `smoke` (browser-level jsdom click-through against a locally started binary; requires `npm install` in `smoke/`), `all` (full suite). Use these for convenience. `all` includes `test-js` (and `smoke` runs a built binary), so Node.js >= 18 is required for the full suite — Rust-only contributors can run `check` / `fmt` / `clippy` / `test` individually to skip the JS parts.

All of these are integrated into the GitHub Actions CI pipeline (`build.yml`). If any fail, the task is NOT complete.

---

## Contributing & Coding Style

- Workspace-level lints enforce `missing_docs = "warn"` and `missing_debug_implementations = "warn"` with `clippy::pedantic`.
- Add missing documentation to public items. All error enums/structs need `Debug`.
- Use `Result`/`anyhow` for error propagation; `thiserror` for custom error types.
- Frontend is originally based on the LibreTranslate Vue2 + Materialize CSS (static files, not a separate app).
