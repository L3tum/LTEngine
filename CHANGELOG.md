# Changelog

All notable changes to LTEngine are documented in this file.

## [Unreleased]

### Changed

- **Improved the benchmark HTML report layout**: expanded Source, Reference,
  and LLM Translation panels now sit side by side in a responsive three-column
  grid on desktop (stacking on narrow screens), while detail rows retain their
  table-cell layout. The BLEU chart uses a larger 1200×500 drawing surface,
  vertically rotated X-axis language-pair labels, and horizontal scrolling on
  narrow screens. The jsdom DOM test executes the chart with 32 labels and
  pins the non-overlapping label slots and expandable-row table layout.
- **Replaced the hand-written embedded benchmark references** with a
  32-item subset of the public FLORES-200 `devtest` split. Each source and
  reference is copied from the same aligned upstream line, covering four
  source texts in each of English, Spanish, French, German, Danish, Japanese,
  simplified Chinese, and Russian. `ltengine/benchmark_dataset.md` records the
  archive SHA-256, exact line mapping, attribution, and CC BY-SA 4.0 license;
  a MIRI-safe regression test validates the embedded corpus's JSON shape,
  non-empty trimmed fields, and supported language codes.

### Added

- **`index-translate` translation syntax** (index-translate prompt
  format): a new per-request `syntax` field and the server-level
  `--translation-syntax` / `LTE_TRANSLATION_SYNTAX` option
  (`default` | `index-translate`; a per-request value overrides the server
  default). The web UI gained an instTrans constrained-translation panel
  (genre / 硬性要求 / 注意).
- **Server-side instTrans scaffold assembly** (wire change): `/translate`
  accepts first-class `inst_trans_hard` / `inst_trans_soft` / `inst_trans_genre`
  fields (one constraint per line). The server assembles the
  index-translate Chinese instruction scaffold from the raw `q` plus these
  fields; the assembled format matches the index-translate scaffold
  format the models are trained on (byte-pinned by Rust tests). With
  constraints present the scaffold is sent ALONE as the entire instruction
  (its subject line carries the instruction; with `format: "html"` the
  HTML-preservation clause moves into the scaffold header) — the generic
  instruction line is the unconstrained alternative and is never stacked
  on top of the scaffold. The scaffold-only composition was validated
  against the real index-translate checkpoint (clean translations,
  constraints honored, `format=html` tags preserved with the clause in
  the scaffold header; same-language constrained rewrites confirmed). The fields are only accepted
  with `syntax: "index-translate"` and a single (non-batch) `q`; requests
  whose assembled prompt exceeds `--chunk-size` or `--char-limit` are
  rejected with 400 before any backend call.
- **Content-Security-Policy on all frontend responses**
  (`default-src 'self'; script-src 'self' 'unsafe-eval'; style-src 'self';
  connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors
  'none';`). Neither directive allows `'unsafe-inline'`: `script-src` bans
  inline scripts (index.html carries no `<script>` content and no
  `javascript:` anchors) and `style-src` bans inline styles (index.html
  carries no `<style>` block or `style=` attributes; the app's JS sets
  styles via CSSOM property assignment, which `style-src` does not
  govern). `'unsafe-eval'` is required by Vue 2's in-DOM template
  compiler, and `frame-ancestors 'none'` blocks iframe embedding
  (clickjacking). The CSP is pinned by
  `test_static_responses_carry_csp_header`.
- Rust test coverage for the new server-side scaffold: format pin
  (explicit source, auto source, genre-only, no-constraint cases),
  `InstTransConstraints::from_wire` line semantics, an end-to-end wire test
  (`inst_trans_*` fields → captured backend prompt), the
  `PUNCTUATION_CLASSES` table invariants, prompt-fits-limit tests
  (assembled prompt vs `--chunk-size` / `--char-limit`, including the
  exact-boundary case), and error-message sanitization tests (no backend
  URL, model list, or error-chain details in API responses or
  `/health/backend`).
- `inst-trans.test.js` (Node) covers the two pure frontend helpers:
  `instTransConstraintLines` line-splitting semantics and
  `instTransRequestFields` wire rules (blank fields omitted entirely;
  a genre alone does not trigger scaffold fields) — the same rules the
  server's `InstTransConstraints::from_wire` implements. The server-side
  instTrans language names and trailing-punctuation classes are verified
  by the Rust test suite. The suite also carries a regression guard
  pinning the CSP-safe shape of the frontend nav actions (`data-action`
  anchors wired in app.js, no `javascript:` URL anchors).
- The JS helper suite (`resources/static/inst-trans.test.js`) now runs in
  every verification pipeline: `make test-js` (included in `make all`) and a
  GitHub Actions job.
- **Browser-level frontend smoke pipeline** (`make smoke`, plus a GitHub
  Actions job): `smoke/frontend.smoke.js` fetches the exact page and
  scripts served by a running binary, executes them in jsdom (Materialize
  stubbed), and verifies the strict CSP header, the nav click-through
  (API-key anchor writes the key to localStorage and the Vue app; theme
  anchor switches the scheme), and the `/translate` request lifecycle
  (instTrans FormData fields, API-key redaction in the request-code pane,
  stale-cycle guard) — the regression guard for CSP-blocked no-op nav
  actions and for the request lifecycle the server-side instTrans work
  depends on. `smoke/run.sh` starts a debug build on a local port and
  orchestrates the run; CI installs jsdom via the committed
  `smoke/package-lock.json`.
- Rust tests for instTrans oversized constraint fields: a field that
  reaches the scaffold and is longer than `--chunk-size` is rejected with
  400 by the assembled-prompt check (hard and genre fields), and
  whitespace-only oversized fields are accepted (they trigger no
  scaffold).
- End-to-end coverage for the flagship instTrans paths: an actix test
  driving `source: "auto"` + `inst_trans_*` through the full `/translate`
  handler (detection → detected-language Chinese name → scaffold →
  assembled-prompt fits-check), benchmark prompt-shape tests (the
  index-translate instruction carries the item's known source-language
  name; default-syntax prompts get the "from <source>" clause), and an
  extended jsdom smoke that pins the `/translate` FormData (the
  `inst_trans_*` first-class fields plus the persisted API key), the
  request-code pane's API-key redaction, and the stale-cycle
  (ghost-translation) guard.
- Rust tests covering `inst_trans_*` over `multipart/form-data` (the
  server-assembled scaffold must come out identical to the JSON wire
  path) and a byte-exact pin of scaffold-shaped `q` composition (a
  pre-assembled scaffold sent as `q` is wrapped verbatim beneath the
  generic instruction line, like any other content).
- **Chunk-count cap** (`MAX_CHUNKS_PER_TEXT` = 2048): a text that would
  chunk into more than 2048 backend translation calls is rejected with
  400 (naming both the would-be count and the limit) before any backend
  call — the guard against config-driven fan-out (a huge `--char-limit`
  combined with the minimum `--chunk-size` would otherwise mean tens of
  thousands of sequential LLM round-trips per request).
- **CI caching for the browser-smoke job** (`actions/cache`): the Rust
  toolchain + crate registry + `target/` (keyed on `Cargo.lock`) and the
  npm package cache (keyed on `smoke/package-lock.json`) — previously the
  heaviest CI job (uncached rustup install + cold `cargo build` + uncached
  `npm ci`).
- Rust tests for the concurrent execution paths: batch texts run in
  parallel bounded by `--max-parallel` (peak-concurrency plus wall-time
  assertions against the serial regression), `translatedText[i]` ↔ `q[i]`
  order preservation under concurrent translation (prompt-echo provider),
  and the chunk-count cap (400 + message + zero backend calls).
- **Early rejection of oversized instTrans constraint fields.** An
  `inst_trans_*` line that is not shorter than the configured `--chunk-size`
  or `--char-limit` can never produce a prompt that fits (the scaffold
  embeds each line verbatim plus the raw text and overhead), so it is
  rejected with 400 right after the fields are extracted from the parsed
  payload — before payload cloning, LLM detection round-trips, or scaffold
  assembly — instead of only after full request processing (a guaranteed-400
  request with `source=auto` + `--llm-detect` previously spent LLM detection
  round-trips first). This replaced an earlier per-field cap that was
  dropped mid-release when the server took over scaffold assembly: the
  early reject restores that protection at the parse boundary without the
  cap's error-precedence quirk (the syntax-applicability and batch
  rejections now fire first, as they should).
- **Regression tests for the review-fix batch**: alias-pair same-language
  short-circuit (`zh-Hans→zh-Hans`, `zh-Hant→zh-Hant`, `pt-BR→pt-BR`,
  `zh→zh-Hans`), the stop flag at batch-text and chunk granularity
  (no NEW backend call after a failure), punctuation-echo rejection
  (502), `is_content_free`, the LLM detection response parser at unit
  level (in-range/out-of-range scores, parenthesized language names,
  internal-code vs alias-code resolution), the `/health` response shape,
  the `/translate_file` + `/suggest` 501 stubs, and the syntax-aware
  detect-prompt shapes (instruction language + temperature).
- **Smoke startup speedup**: `smoke/run.sh` passes `--retry-attempts 1` —
  the smoke's dead backend host used to make the binary burn ~15 s of
  retry backoff before it binds.
- **`X-Content-Type-Options: nosniff` on every HTTP response.** API answers
  and static files alike now carry the header (actix-web `DefaultHeaders`
  middleware registered in `app.rs`), stopping MIME sniffing from
  reinterpreting response bytes as another (executable) content type.
- **Gzip response compression.** Response bodies are gzip-compressed for
  clients that advertise `Accept-Encoding: gzip` (actix-web `Compress`
  middleware registered in `app.rs`, enabled by actix-web's
  `compress-gzip` feature); clients that do not advertise gzip receive
  responses byte-identical to before the middleware was added.
- **Test coverage for the HTTP-layer body caps, bounded backend-body
  reads, and startup-warning conditions.** New mock-backend variants
  exercise the 1 MiB model-enumeration body cap on both branches (the
  declared-`Content-Length` fast-fail and the chunked-overflow paths);
  the bounded 4 KiB non-2xx error-body read is pinned (classification is
  unchanged for huge error bodies); the `"choices": []` wire variant is
  covered; `/detect` is now exercised via
  `application/x-www-form-urlencoded` and `multipart/form-data`; the
  body-cap registrations are pinned (413 on oversized JSON and
  form-urlencoded bodies, plus a valid ~40 KiB urlencoded request that
  succeeds where actix's old 32 KiB default would have 413'd it);
  `risky_default_warnings` is covered in firing AND silent state for all
  three conditions, including all four (api-key empty/set) ×
  (loopback-host/non-loopback-host) combinations of the polarity-sensitive
  auth-exposure condition; and tone validation is pinned (unknown tone →
  400; the three accepted values → success; unknown tone under
  `index-translate` → 400 even though that mode ignores tone
  semantically).
- **Test coverage for the review's cheap-test list:**
  `ProviderManager::initialize()` semantics (success commits the
  provider to the slot; failure leaves the slot empty with a typed
  error — the distinction behind `/health/backend`'s two 503 messages),
  the batch-`q` performance-report `per_text_ms` arrays (one entry per
  text in input order; `translate.total_ms` equals their sum; the
  detect phase reports an empty array for explicit `source`),
  `Http(408)` on the wire (the retryable-Http arm previously untested
  in the mock status matrix), `--retry-attempts` 1..=20 startup
  rejection (both ends of the clap range plus the boundary values
  parsing cleanly), and the `--backend-timeout 0` factory branch
  (`OpenAiProviderFactory::new(0)` skips `.timeout()` — the same
  2s-slow mock backend that a 200ms-timeout client aborts now completes
  through the production factory's no-timeout client).
- **`source: "auto"` cannot detect `zt`** (README note): whatlang's
  Chinese classifier covers Mandarin as a whole, so detected Chinese
  reports as `zh` at best; the README's Auto Detect Language section now
  says to send `source: "zt"` explicitly for Traditional Chinese.
- **New tooling gates: Prettier lint + vendored-asset checksums.**
  `make lint-js` runs Prettier (`npx prettier --check`; config in
  `.prettierrc.json` — single quotes, tabWidth 4, no trailing commas,
  printWidth 100) over the 5 hand-written JS files (`app.js`,
  `inst-trans.js`, `prism-config.js`, `inst-trans.test.js`,
  `smoke/frontend.smoke.js`) — the vendored/minified files under
  `resources/static/js/` are excluded and must never be formatted — and
  a GitHub Actions step mirrors it (`prettier@3.10.2` pinned). `make
  checksums` verifies the vendored `vue2.js` / `materialize.min.js` /
  `prism.min.js` against their committed `SHA256SUMS` hashes (a new
  integrity pin — no checksums were stored at all before, so a silently
  substituted vendor file would have gone undetected; each file's own
  header comment carries its provenance), and a second GitHub Actions
  step runs the same `sha256sum -c`.
- **Tests for the validation ordering, creation-chain serialization, and
  the observation-only ping lifecycle.** Rust tests pin the
  request-validation order at the wire level (a payload-shape 400
  precedes the API-key 403 — `/translate` scalar `q`, batch `q`, and
  `/detect` missing-`q` variants; the key-enforcement tests use
  well-formed payloads only, so a reordered key gate would have passed
  them all); assert that startup warmup (`initialize()`), the periodic
  rechecker, and a cold first-use translate racing an EMPTY slot
  produce at most ONE full creation chain (factory-creation count
  asserted); and verify the observation-only ping lifecycle (a permanent
  ping error surfaces without dropping the provider, a second ping still
  reaches the in-slot provider, and `is_initialized()` stays true).
- **Docs: ordered request-validation contract + MIRI coverage
  boundaries.** `ltengine/src/request.rs` gains a module-level
  "Request validation" doc block stating the full ordered `/translate`
  rejection contract (wire shape → `q` presence/blankness → required
  scalars → API-key gate → batch/char limits → field values → instTrans
  constraints → language support → assembled-prompt fits → chunk-count
  cap) and where `/detect` diverges from it; `AGENTS.md` gains a "MIRI
  coverage boundaries" section listing every `#[cfg(not(miri))]`
  exclusion individually, with the standing rule that any new gate must
  add its entry there before merge.
- **Expanded regression coverage for previously untested branches:**
  the benchmark dataset error branches (unreadable file, malformed JSON
  — both verified to end the run before any backend call or report
  write), production-`build_app` body-cap tests (a ~2 MiB JSON body →
  413 and an oversized multipart body → 400, proving the extractor
  caps reject before the parameter-validation path), request-deadline
  expiry *while waiting for a `--max-parallel` slot* (504 with the
  deadline message; the queued text is never dispatched), the backoff
  curve's saturation from huge `--retry-delay` values (both the
  saturating-multiply and clamp-only paths, never overflowing),
  HTTP-level cross-request concurrency through the production app
  (four concurrent `/translate` requests bounded by the process-wide
  budget: peak in-flight backend calls ≤ `--max-parallel`, with an
  overlap pin so a serial regression is caught), direct unit pins on
  the benchmark report's HTML escaping, and a CLI-defaults drift guard
  pinning the clap defaults against `ProviderConfig::default()`. Five
  of these are MIRI-gated (filesystem / ~2 MiB-payload / wall-clock
  reasons), each with its own entry in AGENTS.md's MIRI boundaries
  section.
- **Web benchmark page + `POST /run_benchmark` endpoint** (hidden,
  operator-facing; deliberately NOT part of the LibreTranslate-compatible
  API surface). A new `--benchmark-password` / `LTE_BENCHMARK_PASSWORD`
  option gates a hidden page at `/benchmark.html` (linked from the
  homepage footer): a pure static, script-free form POSTing a single
  `password` field (`application/x-www-form-urlencoded` only) to
  `POST /run_benchmark`, which runs the EMBEDDED benchmark dataset against
  the configured backend and answers with the rendered HTML report
  directly (`text/html; charset=utf-8`, no `Content-Security-Policy`
  header — the report's inline script block (a hand-rolled canvas chart) would be killed by
  the static handler's CSP; `X-Frame-Options: DENY` still applies). The
  endpoint is disabled by default: with an empty password every
  submission gets 403 `Benchmark is not enabled on this server` and
  nothing runs. Wrong or absent password → 403 `Invalid benchmark
  password` (byte-identical for both cases, constant-time comparison);
  JSON/text/multipart bodies → 400 `Unsupported content-type`; a
  concurrent submitter while a run is in progress → 409 `Benchmark is
  already running` (single-flight, never queued). Fail-fast on the first
  item's backend failure, mapped through the same
  `map_translation_error` reuse `/translate` uses (identical
  status/message; the backend error's payload stays in the server log
  only). The CLI `--benchmark` mode now shares the extracted
  `run_benchmark_core` (dataset parse + per-item loop + stats, with
  injected output channels and an `ItemErrorPolicy`: `Continue` for the
  CLI's per-item error lines, `Abort` for the web path's fail-fast) and
  `render_html_report` (pure `BenchmarkRun → String`), so the report the
  web path serves is byte-identical in shape to the CLI's file. The web
  path honors `--llm-detect` and `--translation-syntax` (server-level);
  the CLI's `--dataset` file path is never reachable from HTTP.
  `benchmark.html` joins the static handler's `no-cache` project-edited
  class. Pinned by an endpoint gate-polarity matrix (disabled ×
  any-password → 403 not-enabled; enabled × absent/wrong → byte-identical
  403 invalid-password), content-type dispatch, single-flight 409,
  Abort-policy error mapping, the no-CSP HTML report shape (MIRI-gated —
  bleuscore/rayon), frontend shape pins (form `action`/`password`
  input, zero `<script>` tags, footer link), and the config-mapping
  sentinel for the new field.

### Changed

- **`--backend-host` / `LTE_BACKEND_HOST` now reject empty or
  whitespace-only values at startup** with a clap configuration error
  instead of starting with the degenerate base URL `http://` (previously
  every request would burn the full retry chain — instant transport
  failures plus 1+2+4+8 s backoff at defaults — before a misleading 503
  "Backend temporarily unavailable").
- **`/detect` response objects now emit keys in declaration order
  (`language`, `confidence`, `detector`) instead of alphabetical
  order** — same keys/values/shape (always an array); JSON key order is
  semantically insignificant and the new order matches the `/translate`
  `detectedLanguage` items.
- **`/health/backend` now distinguishes its two 503 states in the response body.**
  An empty provider slot (still warming up, or dropped pending recreation)
  reports `{ "status": "error", "backend": "Backend not yet initialized" }`;
  an existing provider whose connectivity probe failed reports
  `{ "status": "error", "backend": "Backend is not reachable" }` (the previous
  single message). Both states stay HTTP 503, so status-keyed
  LibreTranslate-compatible consumers are unaffected.
- **Batch `q` texts are now translated in parallel** (previously a serial
  loop): each text's backend calls acquire permits from the same
  semaphore, so `--max-parallel` now bounds *every* backend call a
  request makes — chunks of a long text, texts of a batch `q`, and
  detection calls under `--llm-detect` (which are likewise parallel
  across the batch). Results keep input order (`translatedText[i]`
  corresponds to `q[i]`). Failure semantics: the texts share a stop flag
  checked before each backend dispatch, so once any text fails no NEW
  backend call is issued for texts not yet started (in-flight texts
  complete), and the request fails with the first error in input order —
  the old serial loop's fail-fast cost behavior, preserved on the
  parallel path. With `--llm-detect` + `source=auto`, an
  N-text batch previously cost 2N sequential backend round-trips
  (N detection + N translation) and now runs both phases concurrently.
- The five trailing body scripts in `index.html` (`materialize.min.js`,
  `prism-config.js`, `inst-trans.js`, `prism.min.js`, `app.js`) are now
  `defer`red — they no longer block first paint. `defer` preserves
  document execution order (after parsing, in order, before
  `DOMContentLoaded`), so the pre-existing load-order dependencies
  (prism-config before prism; inst-trans before app) hold unchanged. The
  pins in `test_index_html_script_order` now assert the defer attribute
  on all five tags plus the full document order.
- `Prompt.system` is now `Option<String>` (`None` omits the system message
  from the backend request) instead of a `String` where the empty string
  acted as the omission sentinel — same wire behavior, no sentinel
  ambiguity (index-translate syntax builds `None`; default/detect syntax
  build `Some(...)`).
- **instTrans wire format** (follows from server-side assembly above): the
  web UI sends the raw text directly in `POST /translate` in a single
  request (`source: "auto"` when the user picked Auto Detect, detected
  server-side) — there is no client-side scaffold assembly and no
  `/detect` pre-call.
- `resources/static/inst-trans.js` is pure helpers
  (`instTransConstraintLines`, plus `instTransRequestFields` which picks
  the request fields under the same wire rules the server's
  `InstTransConstraints::from_wire` implements) plus the Prism `manual`
  configuration (moved out of an inline `<script>` in index.html so the
  script CSP can stay `'unsafe-inline'`-free); trailing-punctuation
  mirroring happens server-side in `improve_formatting` against the raw
  text, so the frontend carries no language-name or punctuation tables.
- **`--char-limit` / `LTE_CHAR_LIMIT` now counts characters, not bytes.**
  A payload of N multi-byte (e.g. CJK) characters now counts as N characters
  instead of its UTF-8 byte length (up to ~3× for CJK), so requests that
  were previously rejected may now be accepted. `--chunk-size` was already
  character-based; the two limits are now unit-consistent.
- **Empty or whitespace-only backend responses now return 502 in all syntax
  modes.** Previously, `default` syntax mode passed the raw (empty) backend
  output through as the translation.
- `improve_formatting` now strips **all** stacked trailing punctuation marks
  the model added (previously at most one), so `text???` no longer renders
  with leftover `??` after cleanup.
- The `Invalid syntax` error message now derives its accepted-syntax list
  directly from the `TranslationSyntax` enum (via clap's
  `value_variants()`), so it cannot drift from the enum; a test pins that
  the hand-written `as_str()` wire values agree with the names clap
  derives for `--translation-syntax`.
- The frontend URL query parameters (`source`, `target`, `tone`, `q`)
  are now updated with `history.replaceState` instead of `pushState`:
  `handleInput` calls the update four times per keystroke, and
  `pushState` would have flooded the browser history stack.
- **`--chunk-size` / `LTE_CHUNK_SIZE` now requires a value >= 256** (rejected
  at startup). Sub-256 values would fan out thousands of chunk requests
  (and, at the extreme, an effectively non-terminating request); the floor
  matches the smallest chunk size at which a translation stays coherent.
- **Updated the actix-web stack (transitive `actix-http` 3.13.1 → 3.22.0,
  `actix-web` 4.14.0 → 4.20.0)** to pick up two upstream security fixes:
  RUSTSEC-2026-0446 / CVE-2026-134342 (request smuggling through malformed
  requests) and RUSTSEC-2026-0448 / CVE-2026-128242 (decompression-bomb
  DoS, CVSS 8.7).
- `--max-parallel` documentation corrected: it bounds concurrent chunk
  translations **per request**.
- **Benchmark translation prompts now set the item's source language
  explicitly** (English name and Chinese name, from the item's
  ground-truth source language) instead of leaving the builder's "auto"
  default — see the Fixed entry below for the index-translate
  instruction this fixes. Benchmark numbers from runs before this change
  are not directly comparable.
- `build.rs` now excludes JS test files from the embedded frontend by
  SUFFIX (`*.test.js`) instead of the exact filename
  `inst-trans.test.js`, so a future test file under `resources/static/`
  cannot leak into the shipped frontend.
- `strip_thinking_block` (postprocess) now returns an explicit
  `StrippedResponse` enum (`Unchanged` / `Stripped` / `Truncated`) instead
  of `Option<Cow<str>>`: both payload variants borrow from the response
  (plain responses never allocate an owned copy), and the truncated
  case is a named variant instead of `None`. Crate-internal API only.
- README: a "Network exposure (threat model)" note documents that there
  is no per-client rate limiting and that the default deployment
  (0.0.0.0, plain HTTP, no API key) lets any local-network client consume
  the backend unbounded — set `--api-key` and/or bind to localhost behind
  a reverse proxy before exposing the service.
- **`/translate` handler de-duplicated (architecture review).** The
  `auto`-source and explicit-source execution paths previously each
  carried their own copy of the chunk/parallel/combine logic (and
  instTrans field validation); a rule added to one branch would silently
  diverge from the other. Both branches now resolve the source language
  up front and share one execution path (`translate_text`); crate-internal
  API only, no wire or behavior change.
- **instTrans prompt is now assembled once per request.** The assembled
  scaffold used to be built for the length check, discarded, and built
  again for the translation. The single assembly is what the check
  validates and what the translation uses — the two can no longer
  disagree in principle. Crate-internal.
- **`StrippedResponse::payload()` choke point for the thinking-block
  policy.** The benchmark scorer (truncated → error score) and the LLM
  language detector (truncated → `whatlang` fallback) now use the
  explicit accessor; the only remaining place that distinguishes the
  three variants is the `/translate` pipeline itself, which keeps its
  dedicated match (502 policy + zero-copy reuse) — documented on the
  enum.
- `improve_formatting`'s case mirroring no longer collects the
  response's alphabetic characters into a `Vec<char>` per call; it
  folds over them in one pass. Same output, less per-call allocation.
- **`inst-trans.js` restructured into pure helpers.** The Prism `manual`
  configuration moved to a new `resources/static/prism-config.js` that
  `index.html` loads before `prism.min.js` (the vendored Prism reads
  `window.Prism.manual` at load time, so the config must precede it);
  `inst-trans.js` is now exactly the two helpers plus nothing else. The
  load-order dependency that was previously implicit in file placement
  is explicit in `index.html` and pinned by the Rust order test.
- **`src/tests.rs` split into `src/tests/` modules by domain.** The
  single ~670-line file (15 tests, unrelated domains interleaved) is now:
  `support` (shared mock providers and helpers), `prompt` (prompt/scaffold
  assembly + syntax wire semantics), `backend` (provider-manager behavior),
  `request` (wire shapes + validation + CLI checks), `translate` (pipeline
  behavior), `detection` (LLM detector fallbacks), `postprocess`
  (thinking-block stripping + formatting), and `frontend` (asset shape
  tests). The split keeps the pre-existing test suite intact; the tests
  added by this change (see Added) live in their domain module.
- `PromptBuilder::build` takes `&str` instead of `&String` (call sites
  no longer force an owned copy).
- `check_params` returns `Result<()>` instead of an always-true
  `Result<bool>` (the bool was never read) — crate-internal API.
- **`--max-parallel` is now a process-wide cap, not a per-request
  one (semantic change).** It previously bounded only *per-request*
  backend calls — there was intentionally no global semaphore, and
  K concurrent requests could drive K×max-parallel simultaneous
  backend round-trips. Now it is a process-wide bound enforced by one
  shared semaphore (`BackendBudget`): chunks of one text, the texts of
  a batch, LLM-detection calls under `--llm-detect`, and translations
  from different requests all compete for the same `--max-parallel`
  slots.
- **LLM detection prompts are syntax-aware.** The detection prompt now
  follows the *effective* syntax of the request (per-request `syntax`
  override on `/translate`, server-level setting on `/detect`): the
  index-translate syntax gets the Chinese instruction (no system
  message) with `temperature: 0` — the same deterministic sampling its
  translation prompts use — instead of an English instruction that is
  out-of-distribution for that model family. The `/detect` endpoint
  issues its (possibly LLM-backed) detection calls concurrently under
  `--max-parallel` (previously serial), results in input order.
- **`/detect` now honors `--request-deadline`.** With a non-zero deadline,
  the detection round-trips (including the LLM-backed ones under
  `--llm-detect`) run inside a wall-clock timeout; expiry returns **504
  Gateway Timeout** instead of holding the request (and its
  `--max-parallel` budget slots) unboundedly. In default (whatlang-direct)
  mode detection is local, so the timeout only fires in pathological
  cases. Previously the deadline applied only to `/translate`.
- **`--retry-attempts` is now bounded to 1..=20** (rejected at startup
  outside the range; the default of 5 is unchanged). The exponential
  backoff now uses saturating arithmetic with each wait clamped at
  **60 s** (`base_delay_ms × 2^(attempt−1)`, capped) — previously an
  unbounded value would overflow the exponent at attempt 64 and, at
  generous attempt counts, queue multi-hour backoff delays.
- **The backend HTTP client no longer follows redirects.** The reqwest
  client used for all backend calls is built with
  `redirect::Policy::none()`: a 3xx answer from the backend surfaces as a
  backend error (or falls through to the next model-enumeration stage)
  instead of being followed — following one would send the backend Bearer
  token and prompt payload to whatever arbitrary host the `Location`
  header names.
- **`backend_timings` removed from the translation wire shape.** The
  `reports.performance` object no longer carries a `backend_timings`
  field, and a `timings` field in backend responses is now silently
  ignored (no backend in use exposed it).
- **Container now runs as non-root.** The Dockerfile adds
  `USER 65534:65534` (a nobody-equivalent numeric uid/gid, valid on
  `scratch` without a passwd database) before `CMD`: port 5050 is
  unprivileged and the static binary writes nothing to the filesystem at
  runtime (logs go to stdout/stderr). `docker-compose.yml` needed no
  changes (the ltengine service has no volume mounts or bind mounts).
- **Frontend MIME types now come from static-files' build-time metadata**
  (`resource.mime_type`) instead of a hand-rolled extension table: `.js`
  files now serve `text/javascript` (was `application/javascript`) and
  `.woff` serves `application/font-woff` (was `font/woff`) — both are
  IANA-registered aliases that browsers treat identically.
- **The form-urlencoded body cap was raised from actix-web's 32 KiB
  default to the shared 2 MiB cap.** The server now explicitly registers
  `FormConfig::default().limit(2 MiB)` in `app.rs`, deliberately raising
  the cap from actix's 32 KiB internal default; JSON bodies' 2 MiB cap
  is now explicitly server-registered too (`JsonConfig` pinning actix's
  current default — no behavior change there). All three accepted content
  types (JSON, form-urlencoded, multipart) now share one **2 MiB** cap,
  so urlencoded clients can use `--char-limit` for large texts (including
  non-Latin scripts) instead of hitting the HTTP layer's 413 at 32 KiB.
  Oversized JSON/form bodies still get **413** from the HTTP layer
  before `--char-limit` validation runs; oversized multipart bodies
  get **400** ("Invalid request payload") instead — actix-multipart's
  `ResponseError` impl maps its `PayloadError::Overflow` to 400
  BAD_REQUEST rather than 413.
- **`--char-limit` / `LTE_CHAR_LIMIT` and `--batch-limit` /
  `LTE_BATCH_LIMIT` now reject 0 at startup** (clap range `1..`). The
  degenerate values were footguns, not settings: with `--char-limit 0`
  every non-empty `/translate` request was rejected with 400, and with
  `--batch-limit 0` every batch `q` (any string array of one or more)
  was rejected with 400 — the service came up healthy but silently could
  never translate anything or accept a batch. Mirrors the existing floors
  on `--chunk-size` (>= 256) and `--retry-attempts` (1..=20).
- **The `tone` request field is now validated (wire behavior change).**
  Previously unknown `tone` values were silently ignored (the request
  proceeded with no tone instruction at all). Unknown values are now
  rejected with **400** (`Invalid tone. Supported tones: neutral, formal,
  informal`); accepted values are `neutral`, `formal`, `informal`. The
  check applies unconditionally — including under
  `syntax: "index-translate"`, which ignores tone semantically (no tone
  slot in its prompt) but rejects unknown values exactly like unknown
  `format`/`syntax` values in that mode.
- **`Language.targets` is now built once and shared across all ~50
  language entries** (each entry used to hold its own permanently-leaked
  copy of the identical wire-code list — ~50 redundant allocations). The
  `/languages` output is byte-identical. Crate-internal, no wire change.
- **`vue2.js` is now `defer`red, and the redundant `main.css`
  cache-buster is gone.** `vue2.js` was the only remaining blocking
  script (in `index.html`'s head); deferring it unblocks first paint.
  Deferred scripts still run in document order before `DOMContentLoaded`,
  so `app.js` still sees `Vue` — this completes the deferral of every
  script on the page (the five trailing body scripts were deferred in an
  earlier entry). The redundant `?v=1.7.2` cache-buster was removed from
  both `main.css` references (the `<link rel="preload">` and the
  stylesheet) — the static handler serves project-edited files
  `no-cache`, which already forces revalidation on every load, so the
  query string added nothing.
- **The 504 deadline wire response is now built by one shared function**
  (`deadline_error_response(secs, stage)` in `deadline.rs`, the module
  already shared by `/translate` and `/detect` for the deadline wrapper)
  instead of inline at both endpoint sites; the stage word ("translation"
  vs "detection") is the only difference between the two messages. Wire
  bytes unchanged. Crate-internal.
- **Startup-warning conditions extracted into a pure, unit-tested
  function** (`risky_default_warnings` in `app.rs`). The three
  risky-default checks (disabled `--request-deadline`, disabled
  `--backend-timeout`, unauthenticated non-loopback bind) now decide
  *which* warnings fire without touching stdout or the tracing
  subscriber, so the polarity of every condition is pinned by tests.
  Warning texts and firing conditions are unchanged. Crate-internal.
- **`serde_json` updated 1.0.150 → 1.0.157** (`Cargo.lock`) to pick up
  two security fixes: RUSTSEC-2026-0649 and RUSTSEC-2026-0650 (restores
  the `make deny` / CI security gate to green).
- **The frontend's pre-settings debounce fallback now matches the
  server.** `app.js`'s initial `frontendTimeout` was 500 ms while
  `/frontend/settings` serves the server's `FRONTEND_DEBOUNCE_MS`
  default (1000 ms) — keystrokes typed before the settings fetch
  resolved (and, on the fetch-error path, forever, since the fetch
  rejects without touching the field) debounced at 500 ms. The initial
  value is now 1000 ms, so the fallback path and the served value agree.
- **The three hand-rolled capped response-body reads now share one
  helper** (`read_body_capped` in `backend/openai.rs`): the
  model-enumeration body read, the non-2xx error-body preview (4 KiB),
  and the 2xx success-path read (4 MiB cap) each had their own loop,
  and the enumeration read's bound (`<= cap` — one extra chunk past the
  cap) had diverged from the other two's (`< cap`). The unified loop
  (`< cap`) preserves all three paths' behavior with one log nuance: in
  the enumeration read's exact-at-cap-with-more-data edge case, the
  overflow warn line is no longer emitted (the stage still fails
  exactly as before — a truncated JSON parse already yields a stage
  fall-through). Crate-internal.
- **Provider creation now probes the candidate directly.** Each
  creation attempt previously constructed two providers: the candidate
  (committed to the slot on success) and a throwaway probe used for
  the model-availability check — probing an object that was never
  committed. `create_with_retry` now probes the candidate itself,
  sharing the `ModelListing` → availability classification (including
  the model-name matching rule) with the pre-creation throwaway probe
  that the periodic recheck still uses: one `factory.create()` per
  attempt, and the probed object is exactly the object that gets
  committed. HTTP calls per attempt are unchanged (the same
  enumeration stages, now on the candidate). (Pinned by a
  counting-factory test asserting probed == committed.)
- **Provider defaults now have a single source of truth.** The five
  provider defaults (`--retry-attempts` 5, `--retry-delay` 1000 ms,
  `--model-recheck-interval` 30 s, `--max-parallel` 2,
  `--backend-timeout` 120 s) are named `DEFAULT_*` constants referenced
  by BOTH the clap attributes and `ProviderConfig`'s `Default` impl
  (which is now documented explicitly as test scaffolding — production
  maps the CLI args in `app::create_provider_manager` and never calls
  `Default`). A drift-guard test parses default-only CLI args and
  asserts parity with `ProviderConfig::default()`, so a future
  divergence between the two fails the suite.
- **Hot-path allocation reductions.** `improve_formatting`'s case
  mirroring is a single char-wise pass into one pre-sized `String`
  (previously up to two full-string reallocations), and its final trim
  allocates only when something is actually trimmed. The `/translate`
  batch futures now borrow their texts instead of cloning them (the
  chunked path no longer clones the manager / prompt-builder /
  stop-flag handles per chunk), and `PromptBuilder`'s system prompt is
  `Cow<'static, str>` — zero allocation in the common no-tone case.
  `validate_q_params` computes the blank-item count and total length
  in a single pass. On the frontend, the four set-and-serialize cycles
  per keystroke are now ONE `URLSearchParams` serialization + ONE
  `replaceState` comparison — completing the earlier entry that made
  the history write conditional (the remaining cost was the four full
  serializations per keystroke, O(n²) in input-text length). All
  outputs are byte-identical and pinned by the existing suite.

### Fixed

- **`--backend-api-key` is now sent on model-enumeration and
  health-probe requests** — previously only the chat-completions call
  carried the Bearer token, so any API-key-authenticated
  OpenAI-compatible backend (vLLM/llama.cpp started with `--api-key`)
  rejected the headerless `/v1/models` probe with 401 and provider
  creation failed permanently with a misleading 403 "Translation
  backend authentication failed (check --backend-api-key)". Enumeration
  stages and the `/health` probe now carry the key; a 401 there
  genuinely means the key was rejected. (pinned by wire-layer
  regression tests)
- **`/health/backend` probes could pile up unboundedly against a degraded
  backend.** Every request pinged the backend directly (no budget permit,
  no caching, no single-flight), so a health checker polling at 1s
  intervals against a backend that accepts TCP but never answers HTTP
  could accumulate ~120 concurrent 120s probes — connection/FD/worker
  exhaustion precisely in the state this endpoint diagnoses. Probes now
  go through `ProviderManager::health_probe()`: the last finished probe
  outcome is cached for a 5-second TTL (served to callers arriving
  inside the window without any backend call), and a single-flight lock
  bounds in-flight probes to one at a time — waiters behind the lock
  re-check the cache and return the fresh outcome instead of issuing
  another probe. The empty-slot outcome ("not yet initialized") is
  still reported directly without caching, and the endpoint keeps
  taking its own fresh slot snapshot to choose the 503 message.
- **The benchmark report's JS-string escaping left `\n`/`\r`/C0 control
  characters unescaped.** `escape_js_string` (which neutralizes
  `</script>` inside the report's `<script>` block) escaped `& < > \\ "`
  but not newlines — a dataset language value containing a raw newline
  put a literal newline inside a JS string literal, a SyntaxError that
  killed the chart and row-click interactivity (the static table still
  rendered). `\n`/`\r` are now escaped as JS escapes and the remaining
  C0 control characters are emitted as `\\u00XX` sequences, so any
  dataset value is safe inside the script block.
- **The pipeline stop flag no longer races provider acquisition.** A
  batch task whose first error arrived while it was still parked behind
  a failing provider-creation chain would burn its own redundant
  creation chain (up to the full `--retry-attempts` × creation-probe
  duration) before ever noticing the stop flag — the flag was only
  re-checked at the budget-permit choke point, AFTER acquisition. The
  pipeline's stop signal is now passed through provider acquisition
  (`get_or_create_provider` checks it on an empty slot before waiting on
  the creation guard, and again right after the guard wait when the slot
  is still empty); a task that finds it set bails with the typed `Stopped`
  sentinel instead of burning its own full creation chain against the
  still-empty slot. `ProviderManager::translate` additionally re-checks
  the flag right after acquisition (a sibling may have failed while the
  task was creating) and before queueing for a budget slot, so the
  documented "checked at every commit point" semantics now hold
  end-to-end.
- **README "Dataset Format" example used field names that don't exist.**
  The example showed `target`/`source_lang`/`target_lang`, but
  `BenchmarkItem` deserializes `reference`/`source_language`/
  `target_language` — a dataset written to the README failed
  `serde_json` at benchmark startup and the benchmark panicked. The
  example now uses the real field names (matching the shipped
  `benchmark_dataset.json`) and states that the names are exact.
- **AGENTS.md Docker section listed stale env vars.** Documented as
  `MODEL`/`BACKEND_HOST`/`HF_HOME`; the actual clap bindings are
  `LTE_MODEL`/`LTE_BACKEND_HOST` (which the Dockerfile and README
  already used), and `HF_HOME` appears nowhere else in the repo.
  The section now names the real bindings and points to the README
  options table for the full `LTE_*` set.
- **AGENTS.md `/translate` wire-body list omitted the report flags.**
  `enable_cleanup_reporting?` and `enable_performance_reporting?` are
  now listed alongside the other optional body fields.
- **`resources/static/icon.svg` (3.6 KB) removed.** It was embedded in
  every binary by the static-file build script but referenced only by a
  commented-out `<img>` line in index.html — dead weight in every
  build.
- **Same-language identity short-circuit regressed for alias-code pairs.**
  The handler compared the source's *internal* code (e.g. `zh`) against
  the target's *raw request* string (e.g. `zh-Hans`), so
  `zh-Hans→zh-Hans`, `zh-Hant→zh-Hant`, `pt-BR→pt-BR` (and mixed
  base/alias pairs like `zh→zh-Hans`) burned an LLM round-trip whose
  output could rewrite the text instead of the classic same-language
  no-op passthrough — a LibreTranslate-compat contract violation.
  Both sides are now resolved to internal codes before the identity
  check.
- **UB data race on the process environment between CLI tests.**
  `test_cli_translation_syntax_parsing` mutates
  `LTE_TRANSLATION_SYNTAX` (`unsafe` env mutation), while the two CLI
  argument tests read that variable through clap's env fallback during
  command construction — a concurrent read/write race under default
  parallel `cargo test` that MIRI and CI cannot observe. The CLI tests
  now pass `--translation-syntax` explicitly; clap only consults the
  env fallback when the flag is absent, so no concurrent read of the
  mutated variable happens at all.
- **Batch `q` partial failure paid for every remaining text.** The
  parallel path waited for all texts to complete (`join_all`) before the
  first error surfaced — on the error path an N-text batch issued up to
  N backend LLM calls (plus N detection calls with `--llm-detect`). A
  stop flag now signals siblings before each backend dispatch, so no
  NEW call happens after the first failure (in-flight calls complete);
  the request still fails with the first error in input order. The
  chunked path (one text split into N chunks) sets the same flag on a
  chunk's failure, so chunks not yet started are skipped the same way —
  previously only the post-`join_all` consumer loop set it for chunks,
  i.e. after every chunk future had already dispatched.
- **Single-punctuation "translations" returned as 200.** A backend reply
  consisting solely of the punctuation mark the source ends in survives
  `improve_formatting`'s trailing-punctuation mirroring (the marks
  match, so nothing is peeled) and was returned as a translation. The
  post-formatting result is now content-checked: a
  whitespace+punctuation-only result is rejected with 502 like any
  other empty response.
- **Backend-down state reported two different 503 messages.** Provider
  *creation* exhaustion returned a bare string error (client-facing
  "Translation backend error") while an in-flight provider hitting a
  down backend returned a `Retryable` error (client-facing "Backend
  temporarily unavailable"). Creation exhaustion now returns
  `BackendError::Retryable`, so a down backend reports the same
  client-facing message regardless of provider lifecycle state.
- **LLM detection responses with parenthesized language names never
  matched.** `match_language` stripped quote/paren characters from the
  response's ends one char at a time, which destroyed names that
  legitimately end in `)` — "Portuguese (Brazil)" is a supported
  language's own display name, and such LLM replies fell back to
  whatlang despite the function's documented intent. At most one layer
  of surrounding quotes/parens is stripped now; the name's own
  parenthetical survives, and the match is pinned by unit tests.
- **`javascript:` URL anchors in the frontend nav.** The API-key and
  theme-toggle nav links (desktop + mobile) and the language-swap button
  used `href="javascript:..."`, which the page's own CSP blocks — the
  actions were no-ops that logged CSP violations. They are now `href="#"`
  anchors wired through `data-action` click handlers in app.js (and
  `@click.prevent` on the Vue-side swap button), so the features work
  under the policy.
- **Backend details leaking into API error responses.** `map_translation_error`
  now returns generic client-facing messages ("Requested model is not
  available on the backend", "Translation backend error"); the full error
  chain — which can include the backend URL, model list, or other
  server-side details — is only written to the server log. The
  `/health/backend` response likewise no longer embeds the backend URL.
- **Panic when chunking long, space-free CJK text.** `fixed_size_chunk` used
  a character count as a byte index and sliced mid-character, aborting the
  request task (connection dropped without an error response).
- **Infinite loop / unbounded memory in `fixed_size_chunk`.** When a chunk
  window's only whitespace sat at its very start, the fallback consumed 0
  characters per iteration and the request spun forever, pinning a worker
  thread.
- **Punctuation-only backend responses were returned as empty
  translations.** A response consisting solely of a trailing-punctuation
  mark (e.g. `。`) is reduced to `""` by `improve_formatting`'s mark
  peeling (the source had no trailing mark); that now returns 502 like
  any other empty response instead of an empty translation.
- **`improve_formatting` case mirroring did not work on ordinary sentences.** The
  "all-lowercase source → lowercase result" rule tested every character with
  `is_lowercase()`, which is `false` for whitespace — so any source text
  containing a space never matched and only the first character's case was
  flipped. The check now considers alphabetic characters only.
- **`--benchmark` with `--translation-syntax index-translate` emitted the
  degraded auto-source instruction.** The benchmark built its translation
  prompt without ever setting the item's (known) source language, so the
  index-translate instruction omitted the source language's Chinese name
  ("请将以下文本翻译为…" instead of "请将以下英语文本翻译为…") and
  default-syntax prompts lost the "from <source>" clause. The benchmark
  now sets the item's ground-truth source language explicitly (English
  name + Chinese name), mirroring what /translate sends for an explicit
  source.
- **404 responses from the static handler now carry the CSP header too.**
  The unknown-file 404 path (and the two index.html-missing 404 paths)
  returned a bare `NotFound` without the header, contradicting the
  "every response carries the CSP header" invariant documented on
  `serve_static`. All paths attach the header now; the invariant — and
  the three-place pinning relationship (source constant, smoke
  exact-string, Rust directive assertions) — is documented on
  `CSP_HEADER`. Pinned by `test_static_responses_carry_csp_header`.
- **Model-enumeration response reads are now byte-capped.**
  `GET /v1/models` and Ollama's `GET /api/tags` during provider creation
  were read with unbounded `resp.json()` buffering — a hostile/misbehaving
  backend could allocate memory at will, and the read was re-amplified on
  every backoff retry. Bodies are now capped at **1 MiB**
  (`MAX_ENUM_RESPONSE_BYTES` in `backend/openai.rs`, via a bounded
  chunked read with a declared-Content-Length pre-check); a cap-exceeded
  body or a parse failure falls through to the next enumeration stage
  exactly like a transport failure already did (cap-exceeded is logged as
  a warn; a plain parse failure stays silent).
- **Multipart request bodies now have a size cap.** Multipart bodies were
  previously uncapped by the server (actix-multipart's 50 MiB library
  default applied) while JSON and form-urlencoded bodies are rejected at
  2 MiB / 32 KiB. The server now registers
  `MultipartFormConfig::default().total_limit(2 MiB)` in `app.rs`, so
  oversized multipart bodies get a **400** ("Invalid request
  payload") from the extractor before `--char-limit` validation runs
  — matching the JSON path's cap (not 413: actix-multipart's
  `ResponseError` impl maps its overflow error to 400 BAD_REQUEST). (Multipart
  `q` remains a single string; batch `q` arrays are JSON-only.)
- **Frontend typing lag: removed no-op Materialize re-initialization on
  every render.** The per-reactive-update `M.FormSelect.init()` calls were
  no-ops on this page — the language selects are `browser-default` native
  `<select>` elements for which Materialize 1.0.0 builds no widget at all
  (its FormSelect constructor returns early) — so they were dropped
  entirely. Following up on the earlier replaceState-vs-pushState entry:
  the URL query string is now parsed once at page load instead of being
  re-parsed on every `getQueryParam` call, and `history.replaceState`
  fires only when the derived query string actually changed (one history
  write per keystroke instead of four).
- **Provider creation could run in parallel across entry points.**
  Previously only the first-use translate path took the creation guard,
  so a startup warmup (`initialize()`) or the periodic rechecker racing
  an empty slot could start a SECOND concurrent full creation chain
  (duplicated factory creations + duplicated model-enumeration
  round-trips against the backend). All three entry points (startup
  warmup, periodic recheck, first-use translate) now serialize through
  the single guarded entry point `create_provider` — at most one
  creation chain in flight, no matter which entry point started it;
  waiters behind the guard double-check the slot and adopt a provider
  committed while they waited instead of running their own chain.
- **`/health/backend` probes could drop the provider as a side effect.**
  A non-retryable ping failure (e.g. the backend answering 401) on the
  polled health endpoint dropped the provider from its slot — so a
  read-only endpoint polled (e.g. every second by an external health
  checker) could mutate provider state. `ProviderManager::ping` is now
  OBSERVATION-ONLY: whatever the provider's ping result (Ok, transient,
  or permanent), it is returned unchanged and the slot is never touched
  (provider drops on permanent failures still happen on the translate
  path only, so the slot self-heals through the normal recreation
  cycle); the `TranslateProvider::ping` trait contract now requires
  side-effect-free implementations.
- **`favicon.ico` reduced from 268 KB to ~15 KB.** The previous file
  carried a single 254×256 32-bit entry; the new one is a standard
  multi-size ICO (16/32/48 px). The static-file build script embeds
  `resources/` in every binary, so the saved ~253 KB lands in every
  build artifact.
- **`Content-Type` media types are now matched
  case-insensitively.** `extract_body` compared the raw header value
  with case-sensitive prefixes, so a legal mixed-case header
  (`Content-Type: Application/JSON` — media types are case-insensitive
  per RFC 9110 §8.3) was rejected with 400 "Unsupported
  content-type". The value is normalized to ASCII lowercase before
  dispatch (parameters like `; charset=…` survive the pass). (Pinned
  by wire tests sending uppercase / mixed-case JSON and form content
  types through both endpoints.)
- **The LLM-detection stop flag now drains sibling detections.** With
  `--llm-detect`, every text's detection previously made its own full
  backend round-trip (own creation chain, own retries) even after a
  sibling detection had already failed against the same backend — a
  50-item `/detect` could serialize up to 50 chains before answering.
  `detection::detect_texts` now creates a request-level stop flag:
  a real provider-error round-trip raises it (the result still falls
  back to whatlang as before, tagged `llm-fallback`), and the
  remaining sibling detections drain at the manager's stop-signal
  choke points without dispatching backend calls (logged at debug
  level, not warn — N−1 drained siblings no longer produce N−1 warn
  lines). An unparseable-but-successful LLM answer does **not** raise
  the flag (the siblings may still get usable answers). (Pinned by a
  fan-out test counting provider calls AND factory constructions —
  both fail without the flag wiring.)
- **Stale member `ltengine/Cargo.lock` removed.** The member directory
  carried its own 41 KB lockfile (a June-era dependency set) that
  Cargo never reads (the workspace-root lock is authoritative) — a
  classic two-lockfiles confusion trap. The workspace lock was also
  updated to clear 8 RustSec advisories on the never-compiled
  quinn-family (`quinn-proto` 0.11.19, `quinn-udp` 0.5.16,
  `pin-project-lite` 0.2.19).
