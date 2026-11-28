# Changelog

All notable changes to LTEngine are documented in this file.

## [Unreleased]

### Added

- **`index-translate` translation syntax** (bilibili Index-Translate model
  family): a new per-request `syntax` field and the server-level
  `--translation-syntax` / `LTE_TRANSLATION_SYNTAX` option
  (`default` | `index-translate`; a per-request value overrides the server
  default). The web UI gained an instTrans constrained-translation panel
  (genre / 硬性要求 / 注意).
- **Server-side instTrans scaffold assembly** (wire change): `/translate`
  accepts first-class `inst_trans_hard` / `inst_trans_soft` / `inst_trans_genre`
  fields (one constraint per line). The server assembles the bilibili
  Index-Translate Chinese instruction scaffold from the raw `q` plus these
  fields; the assembled format matches the Index-Translate scaffold
  format the models are trained on (byte-pinned by Rust tests). With
  constraints present the scaffold is sent ALONE as the entire instruction
  (its subject line carries the instruction; with `format: "html"` the
  HTML-preservation clause moves into the scaffold header) — the generic
  instruction line is the unconstrained alternative and is never stacked
  on top of the scaffold. The scaffold-only composition was validated
  against the real Index-Translate-2B checkpoint (clean translations,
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

### Changed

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
- **No process-wide cap on concurrent backend calls (documented
  semantics).** `--max-parallel` bounds *per-request* backend calls;
  K concurrent requests can still drive K×max-parallel simultaneous
  backend round-trips. There is intentionally no global semaphore —
  unauthenticated deployments should set `--api-key` (see the README
  threat-model note).
- **LLM detection prompts are syntax-aware.** The detection prompt now
  follows the *effective* syntax of the request (per-request `syntax`
  override on `/translate`, server-level setting on `/detect`): the
  Index-Translate family gets the Chinese instruction (no system
  message) with `temperature: 0` — the same deterministic sampling its
  translation prompts use — instead of an English instruction that is
  out-of-distribution for that model family. The `/detect` endpoint
  issues its (possibly LLM-backed) detection calls concurrently under
  `--max-parallel` (previously serial), results in input order.

### Fixed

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
