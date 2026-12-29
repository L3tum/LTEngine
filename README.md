# LTEngine

Free and Open Source Local AI Machine Translation API, written in Rust, entirely self-hosted and **compatible with the LibreTranslate API**. Its translation capabilities are powered by large language models (LLMs) running on an external inference server that supports the OpenAI chat completions API (e.g., [Ollama](https://ollama.com/), [vLLM](https://github.com/vllm-project/vllm), [llama.cpp](https://github.com/ggml-org/llama.cpp) server).

> **Fork with extensive redesign and feature work.** This project was forked from the original [LibreTranslate/LTEngine](https://github.com/LibreTranslate/LTEngine) repository and has been significantly reworked with new features, improvements, and independent development. Public Docker images are available at [`ghcr.io/l3tum/ltengine`](https://github.com/l3tum/LTEngine/pkgs/container/ltengine).

![Translation](https://github.com/user-attachments/assets/37dd4e20-382b-459d-bcc1-5de3ed4b4c18)

> ⚠️ LTEngine is in active development. Check the [Roadmap](#roadmap) for current limitations.

## Requirements

 * [Rust](https://www.rust-lang.org/)
 * A compatible backend server (Ollama recommended for local use):
   - [Ollama](https://ollama.com/) — easiest for local GGUF models (GPU support built-in)
   - [vLLM](https://github.com/vllm-project/vllm) — high-throughput serving for HuggingFace models
   - llama.cpp server — compatible with any GGUF model

## Build

```bash
git clone https://github.com/l3tum/LTEngine
cd LTEngine
cargo build --release
```

## Run

```bash
./target/release/ltengine --backend-host localhost:11434 -m your-model
```

To use a different backend or model:

```bash
./target/release/ltengine --backend-host http://localhost:8000 -m your-model
```

### Migrating from the llama.cpp version

> Previous versions of LTEngine ran llama.cpp directly (with GPU layer offloading). This version uses an external backend (Ollama, vLLM, etc.) via the OpenAI-compatible API. Models must now be loaded on the backend side. To upgrade:
> 1. Set up an external inference server (e.g., `ollama pull your-model`)
> 2. Run with CLI: `ltengine --backend-host localhost:11434 -m your-model`
> 3. Or via environment variables: `export LTE_BACKEND_HOST=localhost:11434 LTE_MODEL=your-model && ltengine`
> 4. The old `--model-file` and `--cpu` options are removed — the backend handles GPU/CPU decisions.

## Models

LTEngine now delegates model loading to the backend server. Choose a fitting AI model supported by your inference backend and pass its ID with `-m` or `LTE_MODEL`. The `your-model` value is a placeholder, not a model recommendation. Index-Translate is a good translation model.

See your backend's documentation for the full model list and how to pull/load models.

> **Tip for Docker users:** Run `ollama pull your-model` in your Ollama container before starting the service, or pull it from the host. The bundled `docker-compose.yml` does not pull models (its Ollama service is optional and commented out by default): if you enable it, pull after starting the stack with `docker compose exec ollama ollama pull your-model`.

### Simple

Request:

```javascript
const res = await fetch("http://localhost:5050/translate", {
  method: "POST",
  body: JSON.stringify({
    q: "Hello!",
    source: "en",
    target: "es",
  }),
  headers: { "Content-Type": "application/json" },
});

console.log(await res.json());
```

Response:

```javascript
{
    "translatedText": "¡Hola!"
}
```

For JSON requests, `q` can also be an array of strings for batch translation (API-compatible with the original LibreTranslate project):

```javascript
{
    "q": ["Hello!", "Goodbye!"],
    "source": "en",
    "target": "es"
}
```

The response keeps the same shape, but `translatedText` becomes an array. When `source` is `"auto"`, `detectedLanguage` is also returned as an array. Batch requests accept up to 50 strings by default; configure this with `--batch-limit` / `LTE_BATCH_LIMIT`.

List of language codes: http://localhost:5050/languages

### Auto Detect Language

Request:

```javascript
const res = await fetch("http://localhost:5050/translate", {
  method: "POST",
  body: JSON.stringify({
    q: "Ciao!",
    source: "auto",
    target: "en",
  }),
  headers: { "Content-Type": "application/json" },
});

console.log(await res.json());
```

Response:

```javascript
{
    "detectedLanguage": {
        "confidence": 83,
        "language": "it"
    },
    "translatedText": "Bye!"
}
```

Note: `source: "auto"` can never detect `zt` (Traditional Chinese, `zh-Hant`) — whatlang's Chinese classifier covers Mandarin as a whole, so detected Chinese reports as `zh` at best. Send `source: "zt"` explicitly for Traditional Chinese.

When the server runs with `--llm-detect`, the `detectedLanguage` object gains a `detector` field: `"llm"` when the LLM's answer was parsed, `"llm-fallback"` when the LLM path failed (provider error, unparseable or truncated answer) and the local whatlang result was returned instead. In default mode the field is absent.

`POST /detect` (the standalone detection endpoint) accepts the same `q` shapes (string or string array) and honors `--request-deadline`: when the deadline is set (> 0), the detection round-trips run inside a wall-clock timeout and an expiry fails with **504 Gateway Timeout** instead of holding the request (and its `--max-parallel` budget slots) unboundedly. In default (whatlang-direct) mode detection is local and instant, so the timeout only fires in pathological cases. Under `--llm-detect`, each `/detect` result carries the same `detector` field documented above, and the HTTP status stays 200 even when the LLM path degraded — clients integrating `--llm-detect` must read `detector` to know a result was degraded.

### Health Check Endpoints

**Service health:** `GET /health`
```javascript
const res = await fetch("http://localhost:5050/health");
console.log(await res.json());
// { "status": "ok", "service": "ltengine", "version": "0.1.1" }
```

**Backend health:** `GET /health/backend` — probes the backend's `{base}/health` endpoint and returns 200 when the backend is reachable, 503 otherwise. **Ollama compatibility:** Ollama does not implement `/health` and answers 404 to it, so a **404 is treated as reachable** (the server is up); any other non-2xx status (e.g. 503) still reports the backend as unhealthy. 503 has two distinguishable states in the response body (both stay HTTP 503 so LibreTranslate-compatible consumers key off the status): `"Backend not yet initialized"` when the provider slot is empty (before the background initialization has produced a provider, or after a provider was dropped pending recreation) and `"Backend is not reachable"` when a provider exists but its connectivity probe failed.
```javascript
const res = await fetch("http://localhost:5050/health/backend");
console.log(await res.json());
// { "status": "ok", "backend": "Backend is reachable" }
// or { "status": "error", "backend": "Backend is not reachable" }
// or { "status": "error", "backend": "Backend not yet initialized" }
```

These endpoints are useful for health probes in load balancers and monitoring tools.

## API Notes

### Request Body Formats

`/translate` and `/detect` accept `application/json`, `application/x-www-form-urlencoded`, and `multipart/form-data`. Note the HTTP-layer size limits (applied before server-side validation): **all three content types are capped at 2 MiB**, each by a server-registered config:

- JSON bodies are capped at **2 MiB** by a server-registered `JsonConfig` — this pins actix-web's current default limit, so there is no behavior change; within the cap, the server's `--char-limit` validation applies.
- `application/x-www-form-urlencoded` bodies are capped at **2 MiB** by a server-registered `FormConfig`, deliberately raised from actix-web's 32 KiB internal default so all three content types share one cap — urlencoded clients can now use `--char-limit` for large texts (including non-Latin scripts) instead of hitting the HTTP layer's 413 at 32 KiB. Oversized urlencoded bodies get a **413** from the HTTP layer instead of the server's 400 character-limit message.
- Multipart bodies are capped at **2 MiB total** by a server-registered `MultipartFormConfig` (overriding actix-multipart's 50 MiB library default), as before; oversized multipart bodies get a **400** ("Invalid request payload") from actix-multipart's error handling before the server's `--char-limit` validation can run (the asymmetry vs the JSON/form **413** is actix-multipart's `ResponseError` impl, which maps body-overflow to 400 rather than 413). Multipart `q` is always a **single string** — batch `q` arrays are JSON-only (form/multipart fields cannot express arrays).

**Response compression:** response bodies are gzip-compressed for clients that send `Accept-Encoding: gzip` (actix-web `Compress` middleware); clients that do not advertise gzip receive responses byte-identical to before the middleware was added.

**`tone` validation:** the optional `tone` field of `/translate` is validated against `neutral` | `formal` | `informal`; unknown values are rejected with **400** (`Invalid tone. Supported tones: neutral, formal, informal`). The check applies unconditionally — `index-translate` mode ignores tone semantically (no tone slot in its prompt) but still rejects unknown values.

### Request Reports

`/translate` also accepts two optional boolean request fields — `enable_cleanup_reporting` and `enable_performance_reporting` — that opt into a per-request `reports` object in the response (an additive extension that preserves LibreTranslate compatibility; the `reports` field is present only when at least one flag is `true`, so a client that sends neither gets the unchanged response shape). `reports.cleanup` reports what the invisible-Unicode cleanup pass did to the backend output: `removed` (invisible characters stripped) and `replaced` (soft hyphens rewritten to normal hyphens) character counts, summed across all texts of the request (`0`/`0` when the server runs with `--disable-cleanup`). `reports.performance` carries per-phase wall-clock timings in milliseconds: a `detect` object (language detection) and a `translate` object (translation), each with a `total_ms` total and a `per_text_ms` array in input order (`detect` is `total_ms: 0` with an empty `per_text_ms` when `source` is not `"auto"`). The bundled web frontend sends both flags on every request and renders both reports.

Request:

```javascript
{
    "q": "Hello!",
    "source": "en",
    "target": "es",
    "enable_cleanup_reporting": true,
    "enable_performance_reporting": true
}
```

Response:

```javascript
{
    "translatedText": "¡Hola!",
    "reports": {
        "cleanup": { "removed": 0, "replaced": 1 },
        "performance": {
            "detect": { "total_ms": 0, "per_text_ms": [] },
            "translate": { "total_ms": 812, "per_text_ms": [812] }
        }
    }
}
```

### instTrans Constrained Translation

For the index-translate prompt format, requests set `"syntax": "index-translate"` (or the server runs with `--translation-syntax index-translate`) and may include optional constraint fields:

```javascript
{
    "q": "你好，世界",
    "source": "zh-Hans",
    "target": "zh-Hans",
    "syntax": "index-translate",
    "inst_trans_genre": "小说",
    "inst_trans_hard": "保持简短\n使用敬语",
    "inst_trans_soft": "正式语气"
}
```

- `inst_trans_hard` / `inst_trans_soft` — one constraint per line (blank lines are ignored); hard lines become `【硬性要求】` entries, soft lines `【注意】` entries.
- `inst_trans_genre` — the subject word of the instruction (e.g. `小说`, `邮件`). A genre **alone does not trigger the scaffold**: without at least one constraint line (`inst_trans_hard` or `inst_trans_soft`) the genre field is silently ignored — no scaffold is assembled and nothing is rejected or warned about. At least one constraint line is required for instTrans mode to take effect.
- The server assembles the Chinese instruction scaffold (`请将以下…并且严格遵循所有约束要求。【源文】…【约束要求】…`) from the raw `q` plus these fields. `q` is the raw source text and is inserted as-is: a request that sends an already-assembled scaffold as `q` has it wrapped beneath the generic instruction line like any other content (scaffold-shaped `q` gets no special handling) — and if it also sets `inst_trans_*` fields, those constraints are embedded in the scaffold in addition to whatever constraints the text already contains. When constraints are present, **the scaffold alone is sent to the backend** (its subject line is the instruction — the generic instruction line is never stacked on top of the scaffold, matching the format the model family is trained on). Without constraints, the generic instruction line plus `q` is sent.
- The fields are only accepted with `syntax: "index-translate"` and a single (non-batch) `q`.
- The `inst_trans_*` fields are LLM instruction text: they are sent to the backend verbatim, unsanitized and unfiltered, because *instructing* the model is the point of the feature. There is no cross-user channel (each request is independent) and index-translate sends no system message, so the injection surface is limited to the caller's own request.
- A constraint line that is not shorter than `--chunk-size` or `--char-limit` can never produce a prompt that fits (the scaffold embeds each line verbatim), so it is rejected with 400 right after the fields are extracted from the parsed payload — before payload cloning, LLM detection round-trips, or scaffold assembly. The assembled-prompt check described in the note below CLI options remains the authority on the total assembled length (field interactions, scaffold overhead) and also rejects with 400 before any backend call. Whitespace-only fields are no-ops (they trigger no scaffold) and are accepted.
- Frontend note: the web frontend's instTrans switch is pre-selected when the server's default syntax is `index-translate`. Toggling it off only omits the constraint fields (and the explicit `syntax` field) — the request still uses the server-level default syntax, so on such a server the switch controls *constraints*, not the prompt format.

### Source equals Target Behavior

If the `source` and `target` parameters are the same (e.g., both `"en"`), the API returns the original text **without** calling the translation backend (in `default` syntax mode). This is a performance optimization to avoid unnecessary LLM calls, but it means that the text is not "improved" or "corrected" in the same language. If you need text improvement in the same language, see the `index-translate` exception below, which reaches the backend for same-language requests. The returned text is the **trim-normalized echo, not byte-exact**: the echo still passes through `improve_formatting` (which trims leading/trailing whitespace and mirrors trailing punctuation/casing against the source) and through the invisible-Unicode cleanup step (unless `--disable-cleanup`), so e.g. a `q` with leading or trailing whitespace comes back trimmed.

The exception is `syntax: "index-translate"`: same-language requests **do** reach the backend, where they act as a constrained rewrite (the index-translate prompt format supports constrained same-language rewrites). A response that is empty after stripping the model's thinking block is rejected with 502 rather than echoing the input.

### Content-Security-Policy (Frontend)

All frontend responses (the index page and static assets) carry a strict `Content-Security-Policy`:

```
default-src 'self'; script-src 'self' 'unsafe-eval'; style-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none';
```

- No `'unsafe-inline'` in `script-src` — the page carries no inline
  scripts and no `javascript:` anchors, so an XSS payload cannot
  exfiltrate data through inline-script injection. (`'unsafe-eval'` is
  required by Vue 2's in-DOM template compiler.)
- No `'unsafe-inline'` in `style-src` — the page carries no `<style>`
  blocks or `style=` attributes; styles are external CSS plus CSSOM
  property assignment in the app's JS (which `style-src` does not
  govern).
- `frame-ancestors 'none'` blocks embedding the app in an iframe
  (clickjacking).
- `connect-src 'self'` restricts the page's XHR/fetch to same-origin,
  so a compromised script cannot exfiltrate data to a remote host.

### Network exposure (threat model)

LTEngine has no per-client rate limiting. With the default deployment
(`--host 0.0.0.0`, port `5050`, plain HTTP, no `--api-key`), any client
on the local network can send translation requests and consume your
translation backend unbounded. Before exposing the service beyond your
machine, set `--api-key` and/or bind to `127.0.0.1` and front the
server with a reverse proxy that can terminate TLS and apply rate
limits.

Beyond that exposure, the following capacity/DoS characteristics are
**consciously accepted trade-offs for the local-deployment threat model**
(one user's own machine feeding one local LLM) rather than silently
inherited — deployments exposed beyond loopback should set `--api-key`,
bind `127.0.0.1`, and use a non-zero `--request-deadline`:

- **No per-client rate limiting** — accepted as-is for local use
  (stated above).
- **No `Origin` header check on `/translate` or `/detect`** — a
  malicious page opened in a victim's browser could fire
  translation/detection requests against the local service using the
  victim's connection (CSRF-style resource consumption). Assessed
  **low**: the responses carry no data the page couldn't get itself, and
  the same-origin policy prevents the page from reading the responses
  (no exfiltration channel).
- **`--request-deadline 0` (the default) lets requests waiting for a
  `--max-parallel` backend-call slot wait unboundedly** on a slow/hung
  backend — already documented as a startup [WARNING](#startup-warnings);
  accepted as the default for local use where a long translation is
  normal. Mitigation: a non-zero `--request-deadline`.
- **When `--request-deadline` fires, the client wait is cancelled (504)
  but any in-flight backend generation it was waiting on is NOT
  cancelled** — it runs to completion, bounded by `--max-parallel` and
  `--backend-timeout`. Accepted: mid-generation cancellation is not
  supported by the backends.
- **Payload-shape validation errors are visible to unauthenticated
  callers before the `--api-key` check** — shape 400s ("Invalid
  request: missing q parameter", missing `source`/`target`, blank `q`,
  "Unsupported content-type") are returned before the key gate runs. The
  ordering is deliberate, not a leak: the messages are fixed strings
  carrying no server-side detail (nothing guessable is revealed), while
  distinguishing shape errors from auth errors lets API clients diagnose
  malformed requests even without credentials.
- **The web benchmark endpoint (`POST /run_benchmark`) is a
  password-gated, backend-burning endpoint** (enabled with
  `--benchmark-password`) — the single static password is its only
  access control: there is no rate limiting or lockout on password
  attempts (a weak password is brute-forceable — pick a strong value,
  or keep the default disabled state), and a correct password burns
  backend time the way `/translate` does. A run holds at most ONE
  `--max-parallel` slot at a time (items are serial), so under
  contention a long run serializes `/translate` traffic behind it, and
  a failed item can stack the full provider-creation chain + retry
  chain before surfacing (≈ 40 min 30 s at defaults — see
  [Worst-case retry chain durations](#retry-and-reliability)); under
  `--llm-detect` the detection round-trip stacks the same
  creation-chain + call-chain pair a second time per failing item
  (≈ 1 h 21 min at defaults). Accepted:
  the page is hidden (footer-linked only), operator-facing, and the
  embedded dataset is fixed — it cannot be pointed at arbitrary
  payloads.

The web frontend also persists the in-progress translation in the page's
URL query string (`?q=<text>` via `history.replaceState` — deliberately
`replaceState` rather than `pushState`, so repeated keystrokes do not
flood the history stack). The URL can therefore carry up to `--char-limit`
characters of user text (default 50k), and anything that records URLs may
log user content: the browser's own history is avoided by `replaceState`,
but server access logs or reverse-proxy logs on a non-localhost deployment
are not — another reason the tool is aimed at localhost.

### Security notes

- **Secrets in process listings (shared hosts).** Secret flags passed as
  CLI arguments (`--api-key`, `--backend-api-key`) are visible to any local
  user via `ps` / `/proc/<pid>/cmdline` on shared (multi-user) hosts.
  Every CLI option has an `LTE_*` environment-variable binding (`LTE_API_KEY`,
  `LTE_BACKEND_API_KEY`, … — see the table below), so **prefer the
  environment form on multi-user machines**: environment variables do not
  appear in `ps` output (they remain readable via `/proc/<pid>/environ`, but
  only by the process owner or root).
- **Web UI persists the API key in the browser's `localStorage`.** The key
  you set in the web frontend is stored in `localStorage` and travels in
  the body of every request (standard for this class of frontend).
  `localStorage` is only readable by same-origin scripts, and the page's
  CSP (`script-src 'self'` without `'unsafe-inline'`) limits who can read
  it to the app's own scripts.
- **`X-Content-Type-Options: nosniff` on every response.** All HTTP responses
  — API answers and static files alike — carry `X-Content-Type-Options: nosniff`
  (actix `DefaultHeaders` middleware), which stops browsers from MIME-sniffing
  response bytes into another (executable) content type.
- **The backend HTTP client never follows redirects.** The reqwest client used
  for all backend calls is built with `redirect::Policy::none()`: a 3xx answer
  from the backend surfaces as a backend error (or falls through to the next
  model-enumeration stage) instead of being followed — following a redirect
  would send the backend Bearer token and the prompt payload to whatever
  arbitrary host the `Location` header names.
- **Keys are never logged.** `--api-key` and `--backend-api-key` values
  never appear in logs; only status codes appear in error messages.

### Vendored frontend libraries: accepted risks

The embedded frontend vendors two libraries that are end-of-life (EOL) and sit in the affected range of published CVEs. The risks below are **ACCEPTED** with the stated mitigations, and replacement is scheduled on the [roadmap](#roadmap).

- **Vue 2.6.14 is EOL** (Vue 2's security support ended 2023-12-31; no further patches will be published). `CVE-2024-9506` (a ReDoS in the template parser's `parseHTML`) is assessed **unreachable on this page**: the vulnerable code path is the *runtime template compiler*, and the page compiles only its own static in-DOM markup from `index.html` at load time — there is no attacker-controlled template compilation (the CSP's `'unsafe-eval'` exists precisely for Vue 2's runtime template compiler; it does not open a remote-code path). Replacing Vue 2 with Vue 3 (which would also let the CSP drop `'unsafe-eval'` once templates are pre-compiled) is a roadmap item.
- **Materialize 1.0.0 is EOL** (the last release; the project is no longer maintained) and has **4 known XSS CVEs**: `CVE-2019-11002` (Tooltip), `CVE-2019-11003` (Autocomplete), `CVE-2019-11004` (Toast, affects through 1.0.0), and `CVE-2022-25349` (improper escape of user input in the autocomplete component). Assessed **low** because the vulnerable components (Tooltip, Autocomplete, Toast) are never instantiated on this page: the only Materialize component the app initializes is `Sidenav`, and the language/tone selects are native `<select class="browser-default">` elements for which Materialize's FormSelect builds **no widget at all** (the app calls no `M.FormSelect.init()`). No user input is passed to Materialize's DOM-manipulation APIs, so the attack surface those CVEs describe is not reachable through this app.
- **Prism.js** is vendored as a single-file build (core + markup/css/clike/javascript + file-highlight plugin) built from the PrismJS/prism master source — newer than the latest tagged release 1.29.0, whose version the file does not carry. It is pinned by its SHA256 in `ltengine/resources/static/SHA256SUMS` rather than by version number (the checksum IS the pin), and being newer than 1.29.0 it is outside the affected range of `CVE-2024-53382` (DOM clobbering via a shadowable `document.currentScript` lookup in the autoloader plugin; affects Prism through 1.29.0). The component set is unchanged.

Mitigations in force: the strict [Content-Security-Policy](#content-security-policy-frontend) (`script-src 'self' 'unsafe-eval'` without `'unsafe-inline'`, `connect-src 'self'`, `object-src 'none'`, `frame-ancestors 'none'`), fully self-hosted (embedded-in-binary) scripts with no remote origins, and the absence of any user-input-to-DOM-API channel described above.

### Retry and Reliability

The service will not crash if the backend is initially unreachable. **Bind-first startup:** the HTTP server binds and starts serving **immediately** — it does not wait for the initial backend probe. Provider initialization runs in the background with exponential backoff (default: 5 attempts with base delay of 1s); until it produces a provider, `GET /health/backend` reports 503 and translation requests fall back to on-first-use provider creation. If the initial attempts fail, the service continues running: the first translation request retries and attempts to recreate the provider.

> **Exception:** benchmark mode (`--benchmark`) awaits provider initialization **synchronously** before running — a benchmark run implies a working backend, so there is no background warm-up.

- **Retry logic:** LTEngine automatically retries failed requests with exponential backoff (default: 5 attempts) for transient errors (timeouts, connection issues, HTTP 5xx server errors, HTTP 429 rate limiting, HTTP 408 request timeouts). Client errors from the translation call itself (401 → 403, 404 model not found) are returned immediately with clear messages. A backend response that is empty after processing (e.g. a thinking-block-only reply) returns 502.
- **Backend authentication failure:** if the backend rejects LTEngine's own credentials (HTTP 401 on the model-enumeration endpoints `/v1/models` / `/api/tags` — i.e. `--backend-api-key` is wrong or missing), provider creation fails **immediately without any retry/backoff**, and `/translate` answers **403** with `{"error": "Translation backend authentication failed (check --backend-api-key)"}`. This is a permanent configuration error, not a transient "backend down" 503 — the periodic model rechecker likewise treats repeated 401s as a logged no-op rather than retrying.
- **Model validation:** On provider initialization (a background task at startup, lazy on first request, or the periodic recheck), the provider checks if the specified model is available on the backend (queries Ollama's `/api/tags` or `/v1/models`). If the model is not found, it lists available models and fails gracefully without crashing the service.

**Worst-case retry chain durations** (computed from the retry loops in `ltengine/src/backend/mod.rs`; each in-flight backend call is bounded by `--backend-timeout`, and the backoff wait after a failed attempt *n* is `--retry-delay` ms × 2^(n−1), **clamped at 60 s**):

- **One backend call chain** (default settings: `--retry-attempts 5`, `--retry-delay 1000`, `--backend-timeout 120`): up to 5 calls × 120 s + (1+2+4+8) s of backoff = **615 s ≈ 10 min 15 s**.
- **The provider-creation chain** against a backend that accepts TCP connections but never answers on HTTP (every probe stage — `GET /v1/models` → `GET /api/tags` → `GET /health` — burns the full `--backend-timeout`): up to 5 attempts × 3 × 120 s + 15 s of backoff = **1815 s ≈ 30 min 15 s**. This chain runs behind the creation guard, so concurrent requests waiting for it queue unboundedly behind it (the request-side `--request-deadline`, when set, is what fails them with 504 instead).
- At the maximum `--retry-attempts 20` (allowed range is 1..=20), the same worst cases extend to **≈ 54 min** (call chain: 20 × 120 s + 843 s of backoff — the waits hit the 60 s clamp from the 7th wait onward) and **≈ 2 h 14 min** (creation chain: 20 × 360 s + 843 s).
- A `/translate` request that must first CREATE the provider stacks both chains (≈ 40 min 30 s at defaults). A pure network black-hole (SYN dropped) fails each stage at the 5 s connect timeout instead, so these numbers apply to a backend that connects but never answers.

`--backend-timeout 0` disables the per-call timeout entirely, making all of the above **unbounded** (the startup `WARNING` fires).

### Graceful Shutdown

On `SIGINT` (Ctrl+C) or `SIGTERM`, the server performs a **bounded graceful stop** rather than an abrupt exit: it stops accepting new connections, and in-flight requests are given a drain window to complete before the workers are force-dropped. The window is `min(--backend-timeout, 120)` seconds (roughly one in-flight backend call's budget); with `--backend-timeout 0` (no per-call timeout) it falls back to a fixed **30 s**. The effective window is printed at startup:

```
On SIGINT/SIGTERM: in-flight requests are given up to 120s to complete
```

The periodic model-availability rechecker is stopped promptly when shutdown begins.

### Startup Warnings

At startup LTEngine prints a `WARNING:` line to stdout (and the same warning as a `tracing` warn-level event) for risky configurations:

| Warning | Trigger | Recommended mitigation |
|---------|---------|------------------------|
| `--request-deadline is 0 (disabled)` | `--request-deadline 0` (the default): requests waiting for a backend-call slot (`--max-parallel`) can wait **indefinitely** if the backend is slow or hung | Set `--request-deadline N` so stalled requests fail with 504 after N seconds |
| `--backend-timeout is 0 (disabled)` | `--backend-timeout 0`: a single hung backend call holds its `--max-parallel` slot with no per-call timeout; combined with `--request-deadline 0` this can wedge the whole server | Keep the default (120 s) or any non-zero value |
| `no --api-key is configured and the server binds <host>` | `--api-key` empty **and** `--host` is not `127.0.0.1` (the default host is `0.0.0.0`, so a default deployment warns) | Set `--api-key` or bind `127.0.0.1` for anything you expose |

If the backend becomes unreachable during operation:
- Translation requests will automatically retry with exponential backoff
- If the retry fails after the maximum attempts, a 503 error is returned to the client
- Periodic background rechecking (default: every 30 seconds) will detect when the backend comes back online and recreate the provider

### CLI Options

```bash
./target/release/ltengine \
  --host 0.0.0.0 \
  --port 5050 \
  --backend-host localhost:11434 \
  --model your-model \
  --api-key your-secret-key \
  --backend-api-key your-backend-key \
  --retry-attempts 5 \
  --retry-delay 1000 \
  --model-recheck-interval 30 \
  --char-limit 50000 \
  --chunk-size 5000 \
  --max-parallel 2 \
  --batch-limit 50 \
  --translation-syntax default
```

All CLI options can also be configured via environment variables (with CLI arguments taking precedence over environment variables):

| CLI Option | Environment Variable | Description | Default |
|------------|----------------------|-------------|---------|
| `--host` | `LTE_HOST` | Hostname to bind the server to | `0.0.0.0` |
| `--port` | `LTE_PORT` | Port to bind the server to | `5050` |
| `--model` | `LTE_MODEL` | AI model ID to use (passed to the backend; replace the placeholder with a fitting model) | `your-model` (placeholder) |
| `--backend-host` | `LTE_BACKEND_HOST` | Backend server address (host:port or full URL) | `localhost:11434` |
| `--api-key` | `LTE_API_KEY` | Require this API key on incoming translation and detection requests (`/translate` and `/detect`; 403 when absent or wrong) | *(none)* |
| `--backend-api-key` | `LTE_BACKEND_API_KEY` | API key to send to the external backend as Bearer token | *(none)* |
| `--benchmark-password` | `LTE_BENCHMARK_PASSWORD` | Password required by the hidden benchmark web page (`/benchmark.html` → `POST /run_benchmark`); empty (the default) disables the endpoint — every submission is rejected with 403 and nothing runs (see [Web Benchmark Page](#web-benchmark-page)) | *(empty)* |
| `--retry-attempts` | `LTE_RETRY_ATTEMPTS` | Max retry attempts for provider creation and translation (bounded **1..=20**, rejected at startup outside the range; each backoff wait is clamped at 60 s) | `5` |
| `--retry-delay` | `LTE_RETRY_DELAY` | Base delay in ms for exponential backoff | `1000` |
| `--model-recheck-interval` | `LTE_MODEL_RECHECK_INTERVAL` | Seconds between periodic model availability rechecks (0 to disable) | `30` |
| `--char-limit` | `LTE_CHAR_LIMIT` | Maximum total source text length, in characters (not bytes); requests exceeding this are rejected with 400; must be >= 1 (rejected at startup) | `50000` |
| `--chunk-size` | `LTE_CHUNK_SIZE` | Maximum size, in characters, of individual translation chunks; text longer than this is chunked; must be >= 256 (rejected at startup) | `5000` |
| `--max-parallel` | `LTE_MAX_PARALLEL` | Maximum concurrent backend LLM calls **process-wide**: chunks of a long text, the texts of a batch `q`, detection calls (with `--llm-detect`), and translations from *different* requests all share this single bound | `2` |
| `--batch-limit` | `LTE_BATCH_LIMIT` | Maximum number of strings accepted in JSON `q` arrays; must be >= 1 (rejected at startup) | `50` |
| `--translation-syntax` | `LTE_TRANSLATION_SYNTAX` | Prompt format sent to the backend: `default` or `index-translate` (instTrans prompt format) | `default` |
| `--request-deadline` | `LTE_REQUEST_DEADLINE` | Total wall-clock budget in seconds for one `/translate` **or** `/detect` request (on `/translate` this covers the language-detection and translation phases together; on `/detect` it bounds the detection round-trips) (0 = disabled); on expiry the request fails with 504 Gateway Timeout: `Request timed out after {N}s waiting on the translation backend (or 'detection backend' for /detect) (see --request-deadline); try a smaller payload or a faster backend` (N = the configured deadline) | `0` |
| `--backend-timeout` | `LTE_BACKEND_TIMEOUT` | Per-call timeout in seconds for backend HTTP requests (chat completions, model listing, ping); 0 disables the per-call timeout (a hung backend call can then hold its `--max-parallel` slot for an unbounded time) | `120` |
| `--llm-detect` | `LTE_LLM_DETECT` | Use the LLM backend for language detection instead of the local Whatlang heuristic; detection round-trips share the `--max-parallel` bound. Results then carry a `detector` field: `"llm"` (the LLM's answer parsed) or `"llm-fallback"` (the LLM path failed — provider error, unparseable or truncated answer — and whatlang produced the result); the field is absent in default mode, so the response shape is unchanged there (see Auto Detect Language) | *(off)* |
| `--disable-cleanup` | `LTE_DISABLE_CLEANUP` | Skip the post-processing cleanup step (whitespace/paragraph reformatting of backend output); the raw backend text is returned | *(off)* |

> **Logging:** server-side events are emitted via `tracing` to stderr. Set `RUST_LOG` to adjust verbosity (default: `info` for ltengine events with actix worker chatter silenced; e.g. `RUST_LOG=debug` reveals per-attempt retry/backoff chatter and cleanup details).

> **Note:** in `index-translate` syntax the server assembles the Chinese instruction scaffold from the raw `q` plus the `inst_trans_*` fields. For such requests, `--char-limit` and `--chunk-size` are checked against the **assembled prompt** (scaffold + text); requests that don't fit in a single chunk are rejected with 400 before any backend call.
>
> **Note:** batch `q` arrays are translated concurrently (bounded by `--max-parallel`), and `translatedText[i]` always corresponds to `q[i]`. If any text fails, no new backend call is issued for texts not yet started — the request's stop flag is re-checked at the budget-permit choke point inside the provider manager (right after acquiring a `--max-parallel` slot, and after every retry backoff), so not-yet-started texts drain at the permit without dispatching backend calls — and the request fails with the first error (in input order). A single text may produce at most **2048 chunks** (backend translation calls) per request regardless of `--char-limit`; a text that would exceed this is rejected with 400 before any backend call, so a misconfigured `--char-limit` × `--chunk-size` combination cannot fan one request out into unbounded round-trips.
>
> **Note:** `--max-parallel` is a *process-wide* bound on concurrent backend calls — K concurrent requests share the same semaphore, so the backend is never driven beyond `--max-parallel` simultaneous round-trips regardless of request count. The budget is per server process: running N replicas against one backend multiplies the total in-flight backend calls by N× (each replica holds its own semaphore, so a shared backend can be driven up to N× the configured bound).
>
> **Note:** budget permits are held only during in-flight calls — provider creation and backoff waits do not hold a slot — so with `--request-deadline 0` (the default), a request queued behind a slow or hung backend can wait unboundedly (one in-flight call can hold a slot up to `--backend-timeout` seconds, times `--retry-attempts`). See [Startup Warnings](#startup-warnings) for the mitigation (a non-zero `--request-deadline` fails queued requests with 504).

### Environment Variables Example

You can configure LTEngine entirely via environment variables (useful for Docker/containerized deployments):

```bash
export LTE_BACKEND_HOST="ollama:11434"
export LTE_MODEL="your-model"
export LTE_PORT="5050"
export LTE_API_KEY="my-secret-key"
./target/release/ltengine
```

## Benchmarks

TBD: additional benchmark documentation and result comparisons will be added here.

LTEngine includes a benchmark mode that evaluates translation quality and speed against a dataset. This is useful for comparing models and measuring performance.

### Running Benchmarks

The benchmark feature is enabled by default (feature flag `benchmark`). It uses [bleuscore](https://crates.io/crates/bleuscore) for BLEU score calculation.

```bash
# Run with built-in dataset, plain text output
./target/release/ltengine --backend-host localhost:11434 -m your-model --benchmark text

# Run with custom dataset, generate HTML report
./target/release/ltengine --backend-host localhost:11434 -m your-model --benchmark html --dataset my_dataset.json

# Or via environment variables
LTE_BENCHMARK=text ./target/release/ltengine --backend-host localhost:11434 -m your-model

# HTML report
LTE_BENCHMARK=html LTE_DATASET=my_dataset.json ./target/release/ltengine --backend-host localhost:11434 -m your-model
```

**Options:**
- `--benchmark text|html` — output mode: `text` prints a plain text report to stdout; `html` generates an HTML report (`benchmark_report.html`) in the current directory
- `--dataset <path>` — path to a custom dataset JSON file (optional, uses a built-in default if not provided)

The benchmark runs through a set of source texts with known translations, compares results using BLEU scoring, and reports overall quality metrics. The HTML report includes a table of per-language BLEU scores. The embedded default dataset is a 32-item subset of the publicly available [FLORES-200](https://github.com/facebookresearch/flores) `devtest` split, rather than hand-written references; see the [dataset provenance and license](ltengine/benchmark_dataset.md) for the exact upstream lines and verification details.

### Web Benchmark Page

The server can run the built-in benchmark dataset from the browser: a hidden page at `/benchmark.html` (linked from the homepage footer) submits a single `password` field to `POST /run_benchmark` (`application/x-www-form-urlencoded` only). The endpoint runs the built-in dataset against the configured backend and answers with the rendered HTML report directly — nothing is written to disk. It is NOT part of the LibreTranslate-compatible API surface (no JSON/multipart dispatch, no `api_key` field).

- **Disabled by default.** Start the server with `--benchmark-password <value>` (`LTE_BENCHMARK_PASSWORD`) to enable the page. With an empty password the endpoint rejects every submission with **403** `Benchmark is not enabled on this server` and runs nothing.
- **Wrong or missing password** → **403** `Invalid benchmark password` (the same message for both cases — deliberately indistinguishable; the comparison is constant-time).
- **Content-type restriction:** JSON, `text/plain`, and multipart bodies are rejected with **400** `Unsupported content-type`.
- **Single-flight:** while a run is in progress, a second submitter gets **409** `Benchmark is already running` immediately (it is never queued behind a run that can last minutes).
- **No deadline bound:** the run is NOT bounded by `--request-deadline`, so with `--backend-timeout 0` and a hung backend the single-flight lock can be held indefinitely (subsequent `POST /run_benchmark` submissions get 409 until the server restarts).
- **Fail-fast:** a backend failure on any item aborts the whole run; the typed error is mapped to the same status/message `/translate` uses for the same failure (e.g. a backend 401 → **403** `Translation backend error`), and the backend error's payload (URL, model list, raw message) goes to the server log only — never the response.
- **Server settings apply:** the run honors the server-level `--llm-detect` (LLM-based detection with whatlang fallback) and `--translation-syntax` settings exactly like the CLI benchmark mode; it can never take a per-request syntax override or a custom `--dataset` file.
- The report response is served with `X-Frame-Options: DENY` (the
app-wide middleware attaches it to every response) and WITHOUT the
static-handler CSP (whose `frame-ancestors 'none'` directive is the
frontend responses' own anti-framing layer) — the report's inline
`<script>` blocks — a hand-rolled vanilla canvas bar chart (the report
ships no JS libraries) — only execute without that CSP.

### Dataset Format

The built-in default is the FLORES-200 subset documented in
[ltengine/benchmark_dataset.md](ltengine/benchmark_dataset.md). Custom dataset
files use the same format and remain independent of that embedded subset.

Dataset files are JSON arrays of translation pairs:

```json
[
  {
    "source": "Hello, world!",
    "reference": "¡Hola, mundo!",
    "source_language": "en",
    "target_language": "es"
  }
]
```

Field names are exact: the item must carry `source`, `reference`,
`source_language`, and `target_language` (any other name fails to parse
at benchmark startup).

### Client bindings

You can use the LTEngine API using the following bindings (they work due to API compatibility with the original LibreTranslate project):

- Rust: <https://github.com/DefunctLizard/libretranslate-rs>
- Node.js: <https://github.com/franciscop/translate>
- TypeScript: <https://github.com/tderflinger/libretranslate-ts>
- .Net: <https://github.com/sigaloid/LibreTranslate.Net>
- Go: <https://github.com/SnakeSel/libretranslate>
- Python: <https://github.com/argosopentech/LibreTranslate-py>
- PHP: <https://github.com/jefs42/libretranslate>
- C++: <https://github.com/argosopentech/LibreTranslate-cpp>
- Swift: <https://github.com/wacumov/libretranslate>
- Unix: <https://github.com/argosopentech/LibreTranslate-sh>
- Shell: <https://github.com/Hayao0819/Hayao-Tools/tree/master/libretranslate-sh>
- Java: <https://github.com/suuft/libretranslate-java>
- Ruby: <https://github.com/noesya/libretranslate>
- R: <https://github.com/myanesp/libretranslateR>

## Roadmap

 - [x] Remove llama.cpp mutex — concurrent translation requests are now supported via the HTTP provider
 - [x] Cancel inference — HTTP connection drops are now handled by the request cancellation in the provider
 - [x] Retry logic with exponential backoff for transient backend errors
 - [x] Model availability validation at startup
 - [x] Health check endpoints (`/health`, `/health/backend`)
 - [x] Fully static Docker image (musl, no dynamic dependencies)
 - [x] Benchmark mode with BLEU score and HTML reports
 - [x] Add support to select tone for translation
 - [x] Add support for chunking to support larger texts
 - [ ] Add support for `/translate_file` (ability to translate files).
 - [ ] Add support for sentence splitting/line splitting similar to DeepL.
 - [ ] Better language detection for short texts (port [LexiLang](https://github.com/LibreTranslate/LexiLang) to Rust)
 - [ ] Add support for command line inference (run `./ltengine translate` as a command line app separate from `./ltengine server`)
 - [ ] Make ltengine available as a library, possibly creating bindings for other languages like Python.
 - [x] Automated builds / CI
 - [x] Configurable retry logic with exponential backoff
 - [x] Periodic model availability re-checking with auto-recovery
 - [x] Resilience against initial backend unreachability (no crash on startup)
 - [ ] Expand benchmark datasets for more comprehensive model comparison.
 - [ ] Remove `'unsafe-eval'` from the frontend CSP. Vue 2's in-DOM template
   compiler requires `eval()`; pre-compiling the `#app` template with
   `vue-template-compiler` (or adding a small Vite build step) into a
   render-function bundle would let `script-src` drop `'unsafe-eval'`.
   Plan: extract the `#app` template to a file, compile it to
   `render.h.js`, serve that instead of the in-DOM template, verify the
   page under `script-src 'self'` only, then tighten
   `CSP_HEADER` in `src/static_handler.rs` and its test.
 - [ ] Replace the EOL vendored frontend libraries (Vue 2.6.14 → Vue 3;
   Materialize 1.0.0 → a maintained CSS framework) — see
   "[Vendored frontend libraries: accepted risks](#vendored-frontend-libraries-accepted-risks)".
 - [ ] Thinking-truncation boundary: with `syntax=index-translate`, a
   `max_tokens` truncation mid-reasoning on a thinking-class backend
   whose chat template primes the `think` opening
   tag leaves no closing `think` tag to anchor on, so raw reasoning is
   returned as a 200 OK "translation" instead of 502 — the closing-tag
   anchor is the documented, correct decision for the normal
   (non-truncated) case.
 - [ ] Your ideas? We welcome contributions.

## Contributing

We welcome contributions! Just open a pull request.

## Credits

This project uses Rust crates for HTTP communication (reqwest) and language detection (whatlang-rs). Translation quality depends on the fitting AI model configured on your backend.

## License

[GNU Affero General Public License v3](https://www.gnu.org/licenses/agpl-3.0.en.html)
