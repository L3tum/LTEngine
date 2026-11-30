# LTEngine

Free and Open Source Local AI Machine Translation API, written in Rust, entirely self-hosted and **compatible with the LibreTranslate API**. Its translation capabilities are powered by large language models (LLMs) running on an external inference server that supports the OpenAI chat completions API (e.g., [Ollama](https://ollama.com/), [vLLM](https://github.com/vllm-project/vllm), [llama.cpp](https://github.com/ggml-org/llama.cpp) server).

> **Fork with extensive redesign and feature work.** This project was forked from the original [LibreTranslate/LTEngine](https://github.com/LibreTranslate/LTEngine) repository and has been significantly reworked with new features, improvements, and independent development. Public Docker images are available at [`ghcr.io/l3tum/ltengine`](https://github.com/l3tum/LTEngine/pkgs/container/ltengine).

![Translation](https://github.com/user-attachments/assets/37dd4e20-382b-459d-bcc1-5de3ed4b4c18)

> ⚠️ LTEngine is in active development. Check the [Roadmap](#roadmap) for current limitations.

> 💡 **Migration from llama.cpp version:** Previous versions of LTEngine ran llama.cpp directly (with GPU layer offloading). This version uses an external backend (Ollama, vLLM, etc.) via the OpenAI-compatible API. Models must now be loaded on the backend side. To upgrade:
> 1. Set up an external inference server (e.g., `ollama pull gemma3-4b`)
> 2. Run with CLI: `ltengine --backend-host localhost:11434 -m gemma3-4b`
> 3. Or via environment variables: `export LTE_BACKEND_HOST=localhost:11434 LTE_MODEL=gemma3-4b && ltengine`
> 4. The old `--model-file` and `--cpu` options are removed — the backend handles GPU/CPU decisions.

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
./target/release/ltengine --backend-host localhost:11434 -m gemma3-4b
```

To use a different backend or model:

```bash
./target/release/ltengine --backend-host http://localhost:8000 -m meta-llama/Llama-3-8b
```

**Error handling:**
- **Retry logic:** LTEngine automatically retries failed requests with exponential backoff (default: 5 attempts) for transient errors (timeouts, connection issues, HTTP 5xx server errors, HTTP 429 rate limiting, HTTP 408 request timeouts). Client errors (401 auth, 404 model not found) are returned immediately with clear messages. A backend response that is empty after processing (e.g. a thinking-block-only reply) returns 502.
- **Model validation:** On provider initialization (lazy, triggered by first request or periodic recheck), the provider checks if the specified model is available on the backend (queries Ollama's `/api/tags` or `/v1/models`). If the model is not found, it lists available models and fails gracefully without crashing the service.
- **API keys:** Use `--api-key` to require authentication on incoming translation requests. Use `--backend-api-key` to authenticate with the external backend (passed as Bearer token). The keys are never logged; only status codes appear in error messages.

## Models

LTEngine now delegates model loading to the backend server. You can use any model supported by your inference backend. For Ollama, common choices include:

| Model | Notes |
|-------|-------|
| `gemma3-4b` (default) | Good balance of quality/speed |
| `gemma3-12b` | Higher quality, slower |
| `llama3.3-8b` | Well-rounded general model |
| `gemma3-27b` | Best quality, slowest |

See your backend's documentation for the full model list and how to pull/load models.

> **Tip for Docker users:** Run `ollama pull gemma3-4b` in your Ollama container before starting the service, or pull it from the host. The docker-compose setup below handles this automatically.

### Simple

Request:

```javascript
const res = await fetch("http://0.0.0.0:5050/translate", {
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

List of language codes: https://0.0.0.0:5000/languages

### Auto Detect Language

Request:

```javascript
const res = await fetch("http://0.0.0.0:5000/translate", {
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

### Health Check Endpoints

**Service health:** `GET /health`
```javascript
const res = await fetch("http://localhost:5050/health");
console.log(await res.json());
// { "status": "ok", "service": "ltengine", "version": "0.1.1" }
```

**Backend health:** `GET /health/backend` — checks if the translation backend is reachable and returns the backend status (200 or 503).
```javascript
const res = await fetch("http://localhost:5050/health/backend");
console.log(await res.json());
// { "status": "ok", "backend": "Backend is reachable" }
// or { "status": "error", "backend": "Backend is not reachable" }
```

These endpoints are useful for health probes in load balancers and monitoring tools.

## API Notes

### Request Body Formats

`/translate` and `/detect` accept `application/json`, `application/x-www-form-urlencoded`, and `multipart/form-data`. Note the HTTP-layer size limits (actix-web defaults, applied before server-side validation):

- `application/x-www-form-urlencoded` bodies are capped at **32 KiB** (actix-web's default `FormConfig` limit); larger urlencoded bodies get a 413 from the HTTP layer instead of the server's 400 character-limit message. Use JSON or multipart for large texts.
- JSON bodies are subject to actix-web's default 2 MB limit; within that, the server's `--char-limit` validation applies.
- Multipart bodies are read by actix-web's `Multipart` extractor (no equivalent 32 KiB cap); the server's `--char-limit` validation applies to `q`.

### instTrans Constrained Translation (Index-Translate)

For the bilibili Index-Translate model family, requests set `"syntax": "index-translate"` (or the server runs with `--translation-syntax index-translate`) and may include optional constraint fields:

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

If the `source` and `target` parameters are the same (e.g., both `"en"`), the API returns the original text **without** calling the translation backend (in `default` syntax mode). This is a performance optimization to avoid unnecessary LLM calls, but it means that the text is not "improved" or "corrected" in the same language. If you need text improvement in the same language, you should use a different approach (e.g., set the source to `"auto"` or use a different API).

The exception is `syntax: "index-translate"`: same-language requests **do** reach the backend, where they act as a constrained rewrite (the Index-Translate models are trained to rewrite text in the same language under constraints). A response that is empty after stripping the model's thinking block is rejected with 502 rather than echoing the input.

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

### Retry and Reliability

The service will not crash if the backend is initially unreachable. During startup:
- It attempts to connect to the backend with exponential backoff (default: 5 attempts with base delay of 1s)
- If all attempts fail, it logs the error but the service continues running
- The first translation request will retry and attempt to recreate the provider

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
  --model gemma3-4b \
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
| `--model` | `LTE_MODEL` | Model name to use (passed to the backend) | `gemma3-4b` |
| `--backend-host` | `LTE_BACKEND_HOST` | Backend server address (host:port or full URL) | `localhost:11434` |
| `--api-key` | `LTE_API_KEY` | Require this API key on incoming translation requests | *(none)* |
| `--backend-api-key` | `LTE_BACKEND_API_KEY` | API key to send to the external backend as Bearer token | *(none)* |
| `--retry-attempts` | `LTE_RETRY_ATTEMPTS` | Max retry attempts for provider creation and translation | `5` |
| `--retry-delay` | `LTE_RETRY_DELAY` | Base delay in ms for exponential backoff | `1000` |
| `--model-recheck-interval` | `LTE_MODEL_RECHECK_INTERVAL` | Seconds between periodic model availability rechecks (0 to disable) | `30` |
| `--char-limit` | `LTE_CHAR_LIMIT` | Maximum total source text length, in characters (not bytes); requests exceeding this are rejected with 400 | `50000` |
| `--chunk-size` | `LTE_CHUNK_SIZE` | Maximum size, in characters, of individual translation chunks; text longer than this is chunked; must be >= 256 (rejected at startup) | `5000` |
| `--max-parallel` | `LTE_MAX_PARALLEL` | Maximum concurrent backend LLM calls **process-wide**: chunks of a long text, the texts of a batch `q`, detection calls (with `--llm-detect`), and translations from *different* requests all share this single bound | `2` |
| `--batch-limit` | `LTE_BATCH_LIMIT` | Maximum number of strings accepted in JSON `q` arrays | `50` |
| `--translation-syntax` | `LTE_TRANSLATION_SYNTAX` | Prompt format sent to the backend: `default` or `index-translate` (bilibili Index-Translate model family) | `default` |
| `--request-deadline` | `LTE_REQUEST_DEADLINE` | Total wall-clock budget in seconds for one `/translate` request (0 = disabled); when the deadline elapses the request fails with 504 Gateway Timeout | `0` |
| `--backend-timeout` | `LTE_BACKEND_TIMEOUT` | Per-call timeout in seconds for backend HTTP requests (chat completions, model listing, ping); 0 disables the per-call timeout (a hung backend call can then hold its `--max-parallel` slot for an unbounded time) | `120` |
| `--llm-detect` | `LTE_LLM_DETECT` | Use the LLM backend for language detection instead of the local Whatlang heuristic; detection round-trips share the `--max-parallel` bound | *(off)* |
| `--disable-cleanup` | `LTE_DISABLE_CLEANUP` | Skip the post-processing cleanup step (whitespace/paragraph reformatting of backend output); the raw backend text is returned | *(off)* |

> **Logging:** server-side events are emitted via `tracing` to stderr. Set `RUST_LOG` to adjust verbosity (default: `info` for ltengine events with actix worker chatter silenced; e.g. `RUST_LOG=debug` reveals per-attempt retry/backoff chatter and cleanup details).

> **Note:** in `index-translate` syntax the server assembles the Chinese instruction scaffold from the raw `q` plus the `inst_trans_*` fields. For such requests, `--char-limit` and `--chunk-size` are checked against the **assembled prompt** (scaffold + text); requests that don't fit in a single chunk are rejected with 400 before any backend call.
>
> **Note:** batch `q` arrays are translated concurrently (bounded by `--max-parallel`), and `translatedText[i]` always corresponds to `q[i]`. If any text fails, no new backend call is issued for texts not yet started and the request fails with the first error (in input order). A single text may produce at most **2048 chunks** (backend translation calls) per request regardless of `--char-limit`; a text that would exceed this is rejected with 400 before any backend call, so a misconfigured `--char-limit` × `--chunk-size` combination cannot fan one request out into unbounded round-trips.
>
> **Note:** `--max-parallel` is a *process-wide* bound on concurrent backend calls — K concurrent requests share the same semaphore, so the backend is never driven beyond `--max-parallel` simultaneous round-trips regardless of request count.
>
> **Note:** when `--request-deadline` is 0 (the default), requests waiting for a process-wide budget slot can wait without bound if the backend is slow or hung: with a hung backend, one in-flight call can hold a slot up to `--backend-timeout` seconds, times `--retry-attempts` (permits are held only during in-flight calls — provider creation and backoff waits do not hold a slot). For deployments exposed without `--api-key`, set a non-zero `--request-deadline` so queued requests fail with 504 instead of waiting indefinitely.

### Environment Variables Example

You can configure LTEngine entirely via environment variables (useful for Docker/containerized deployments):

```bash
export LTE_BACKEND_HOST="ollama:11434"
export LTE_MODEL="gemma3-4b"
export LTE_PORT="5050"
export LTE_API_KEY="my-secret-key"
./target/release/ltengine
```

## Benchmark Mode

LTEngine includes a benchmark mode that evaluates translation quality and speed against a dataset. This is useful for comparing models and measuring performance.

### Running Benchmarks

The benchmark feature is enabled by default (feature flag `benchmark`). It uses [bleuscore](https://crates.io/crates/bleuscore) for BLEU score calculation.

```bash
# Run with built-in dataset, plain text output
./target/release/ltengine --backend-host localhost:11434 -m gemma3-4b --benchmark text

# Run with custom dataset, generate HTML report
./target/release/ltengine --benchmark html --dataset my_dataset.json

# Or via environment variables
LTE_BENCHMARK=text ./target/release/ltengine --backend-host localhost:11434 -m gemma3-4b

# HTML report
LTE_BENCHMARK=html LTE_DATASET=my_dataset.json ./target/release/ltengine --backend-host localhost:11434 -m gemma3-4b
```

**Options:**
- `--benchmark text|html` — output mode: `text` prints a plain text report to stdout; `html` generates an HTML report (`benchmark_report.html`) in the current directory
- `--dataset <path>` — path to a custom dataset JSON file (optional, uses a built-in default if not provided)

The benchmark runs through a set of source texts with known translations, compares results using BLEU scoring, and reports overall quality metrics. The HTML report includes a table of per-language BLEU scores.

### Dataset Format

Dataset files are JSON arrays of translation pairs:

```json
[
  {
    "source": "Hello, world!",
    "target": "¡Hola, mundo!",
    "source_lang": "en",
    "target_lang": "es"
  }
]
```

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
 - [ ] Your ideas? We welcome contributions.

## Contributing

We welcome contributions! Just open a pull request.

## Credits

This project uses Rust crates for HTTP communication (reqwest) and language detection (whatlang-rs). The underlying language models are trained by various open-source communities (Gemma, Llama, Mistral, etc.).

## License

[GNU Affero General Public License v3](https://www.gnu.org/licenses/agpl-3.0.en.html)
