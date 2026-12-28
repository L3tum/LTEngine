//! Translation pipeline and /translate endpoint.
//!
//! The HTTP handler is a thin boundary: it parses/validates the wire
//! request, runs the domain pipeline ([`run_translation`]), and maps the
//! pipeline's domain error ([`TranslateError`]) to the wire error
//! ([`ErrorResponse`]) exactly once. Domain functions speak
//! `TranslateError` — they know nothing about HTTP statuses.

use actix_web::{HttpRequest, HttpResponse, post, web};
use clap::ValueEnum;
use futures::future;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::backend::{BackendError, ProviderManager};
use crate::chunking::chunk_text;
use crate::config::ServerConfig;
use crate::deadline::{deadline_error_response, run_with_deadline};
use crate::error_response::ErrorResponse;
use crate::languages::{LangDetect, Language, get_language_from_code};
use crate::postprocess::improve_formatting;
use crate::prompt::{InstTransConstraints, Prompt, PromptBuilder, TranslationSyntax};
use crate::request::{QueryText, TranslateRequest, check_params, parse_payload};
use crate::response::{TranslateResponse, TranslatedText, build_response};

/// Error of the translation pipeline (domain level).
///
/// No variant carries an HTTP status: the `/translate` handler is the only
/// place that maps a domain failure to a wire error
/// ([`TranslateError::to_error_response`]), so domain functions can never
/// leak HTTP semantics.
#[derive(Debug)]
pub enum TranslateError {
    /// A request-validation failure (unsupported language, instTrans
    /// misuse, oversized text / assembled prompt). The payload is the
    /// client-facing message, verbatim — these messages carry no
    /// server-side detail.
    InvalidRequest(String),
    /// The backend failed. The boundary maps the typed [`BackendError`] to
    /// a status plus a deliberately generic client message.
    Backend(BackendError),
    /// The backend's response was empty after processing (e.g. a
    /// thinking-block-only reply, or a reply that cleanup empties).
    EmptyResponse,
    /// The backend's reply carried no translatable content (e.g. a lone
    /// punctuation mark mirrored from the source) — something came back,
    /// but it is not a translation.
    NoTranslatableContent,
    /// The backend's response was truncated mid-thinking-block (an opening
    /// tag with no closing tag).
    TruncatedResponse,
    /// The whole request exceeded `--request-deadline` (seconds).
    DeadlineExceeded(u64),
}

impl TranslateError {
    /// Map to the HTTP wire error — the single domain→HTTP translation
    /// point for the `/translate` pipeline. Consumes the error: the
    /// messages below need no second copy of the payload, and the caller
    /// has an owned error (the domain pipeline is fallible exactly once).
    #[allow(clippy::wrong_self_convention)] // deliberate: the caller owns the error and the payload is moved into the message, not copied
    pub fn to_error_response(self) -> ErrorResponse {
        match self {
            TranslateError::InvalidRequest(msg) => ErrorResponse {
                error: msg,
                status: 400,
            },
            TranslateError::Backend(e) => map_translation_error(&e),
            TranslateError::EmptyResponse => ErrorResponse {
                error: "Backend returned an empty response; please try again".to_string(),
                status: 502,
            },
            TranslateError::NoTranslatableContent => ErrorResponse {
                error: "Backend response contained no translatable content; please try again"
                    .to_string(),
                status: 502,
            },
            TranslateError::TruncatedResponse => ErrorResponse {
                error: "Backend returned a truncated response (unclosed thinking block); please try again".to_string(),
                status: 502,
            },
            TranslateError::DeadlineExceeded(secs) => {
                deadline_error_response(secs, "translation")
            }
        }
    }
}

/// Map a typed translation backend error to an HTTP ErrorResponse.
///
/// Client-facing messages are deliberately generic: `BackendError` payloads
/// can include the backend URL, the backend's model list, or other
/// server-side details that belong in the server log (the backend layer
/// logs each failure exactly once at its own layer — this mapper adds no
/// log line of its own), not in API responses.
///
/// `pub(crate)` rather than private: the web benchmark endpoint
/// (`crate::benchmark_endpoint`) reuses exactly this mapping for the
/// typed backend error an `ItemErrorPolicy::Abort`-style run
/// returns — keeping the wire status/message identical to what
/// `/translate` sends for the same failure.
pub(crate) fn map_translation_error(e: &BackendError) -> ErrorResponse {
    let (msg, status) = match e {
        BackendError::Http(status_code) => {
            let http_status = match *status_code {
                401 => 403,
                404 => 404,
                _ => 503,
            };
            // Generic on purpose: which backend status occurred is a
            // server-side detail (our backend's auth/quota state), not
            // client-facing information.
            ("Translation backend error".to_string(), http_status)
        }
        // The `BackendError` message carries the model name plus the
        // backend's full model list — logged at the backend layer, not
        // echoed here.
        BackendError::ModelNotFound(_) => (
            "Requested model is not available on the backend".to_string(),
            404,
        ),
        // Permanent backend authentication failure (401 on model
        // enumeration during provider creation): OUR credentials
        // (`--backend-api-key`) are wrong — not a transient outage and
        // not the client's request key — so report it as an auth-style
        // 403 (like backend HTTP 401) with a message that points at the
        // server-side knob. Without this arm the old "backend down"
        // classification burned the whole retry chain and then reported
        // a permanently misleading 503 "Backend temporarily
        // unavailable".
        BackendError::Auth(_) => (
            "Translation backend authentication failed (check --backend-api-key)".to_string(),
            403,
        ),
        // Defensive-only arm, unreachable in production (the pipeline pre-maps `Stopped` to `PipelineError::Stopped` before it becomes a `TranslateError`; LLM detection consumes the sentinel internally; benchmark sites pass `None`): kept for exhaustiveness if a future call site forgets the pre-mapping — the message reports the honest cause (an earlier operation in THIS request failed; nothing was sent to the backend) and the status stays 503 because the outcome is transient and request-scoped.
        BackendError::Stopped => (
            "Request aborted: an earlier operation in this request failed".to_string(),
            503,
        ),
        BackendError::Retryable(_) => ("Backend temporarily unavailable".to_string(), 503),
        // Catch-all (empty response, malformed JSON): the backend
        // ANSWERED, but the answer is unusable — a permanent wire
        // failure, not a transient outage that waiting would heal. So
        // report it as a 502, distinct from `Retryable`'s 503 (transport
        // outage) and the backend-HTTP-status exhaustion's 503 — keeping
        // the message generic so no payload detail (backend URL, raw
        // body) reaches the client.
        BackendError::Other(_) => (
            "Backend returned an unusable response; please try again".to_string(),
            502,
        ),
    };

    ErrorResponse { error: msg, status }
}

/// Shared stop signal for a parallel translation pipeline.
///
/// Once any task fails, no NEW backend call is dispatched. The flag is
/// checked in two places: (1) at each backend call site in this module
/// (batch texts and chunks re-check it before dispatching), and (2)
/// INSIDE `ProviderManager::translate`, at every choke point where the
/// task would otherwise commit work the request will never use —
/// provider acquisition (before and after the creation-guard wait, so a
/// task parked behind a failing creation chain bails out instead of
/// burning its own redundant chain), before budget acquisition, at the
/// choke point where the budget permit is held (after acquiring the
/// permit and before each backend call), and after each backoff sleep
/// — so a task that passed the entry-side check just before the
/// sibling failed still drains at one of those points without calling
/// the backend (in-flight calls complete — aborting a mid-flight LLM
/// round-trip would require restructuring the provider call). This
/// bounds the wasted work of a failing request to at most
/// `--max-parallel` in-flight calls instead of every remaining
/// text/chunk of the request.
///
/// The backend layer takes the bare [`AtomicBool`] (via
/// [`StopFlag::inner`]), not this wrapper: `ProviderManager` must not
/// depend on the translation pipeline's stop-signal type — it only
/// needs to read the flag at its choke point.
#[derive(Debug, Clone)]
struct StopFlag(Arc<AtomicBool>);

impl StopFlag {
    fn new() -> Self {
        Self(Arc::new(AtomicBool::new(false)))
    }

    fn is_set(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }

    fn set(&self) {
        self.0.store(true, Ordering::Release);
    }

    /// The raw atomic, for passing to `ProviderManager::translate`
    /// (which re-checks the stop signal at its choke points: provider
    /// acquisition, budget acquisition, the held permit, and after
    /// each backoff sleep).
    fn inner(&self) -> &AtomicBool {
        &self.0
    }
}

/// Error of a parallel pipeline stage (batch texts, chunks within a text).
#[derive(Debug)]
enum PipelineError {
    /// A real failure (backend or validation) — user-facing.
    Failed(TranslateError),
    /// Work skipped because a sibling failed first — never user-facing on
    /// its own: whenever `Stopped` is observed, a `Failed` is guaranteed
    /// to be present in the same result set (the flag is only set by a
    /// task that actually failed).
    Stopped,
}

/// One `q` item with its resolved source language.
struct ResolvedText<'a> {
    /// The source text (borrowed from the request's `q`).
    text: &'a String,
    /// The resolved source language.
    source: &'static Language,
    /// The detection result — present only when `source` was `"auto"`.
    detection: Option<LangDetect>,
}

/// Translate a single text chunk with cleanup and post-processing.
///
/// Takes the fully assembled [`Prompt`] (the caller decides which prompt
/// to assemble — instTrans requests reuse their length-checked prompt, so
/// the scaffold is assembled exactly once per request). The prompt carries
/// the syntax it was assembled for, so post-processing branches on
/// `prompt.syntax` rather than a parallel parameter.
///
/// `stop` is this request's shared stop signal (the raw atomic behind
/// [`StopFlag`]); it is handed to `ProviderManager::translate`, which
/// re-checks it at its choke points (provider acquisition — before and
/// after the creation-guard wait — before budget acquisition, at the
/// permit choke point, and after each backoff sleep). When the manager
/// reports the [`BackendError::Stopped`] sentinel (a sibling already
/// failed, so the call was NOT dispatched), this returns
/// `PipelineError::Stopped` WITHOUT setting the flag again — the
/// sibling that actually failed owns the flag, and the user-facing
/// error stays that sibling's FIRST real failure.
///
/// Returns `(final text, cleanup characters removed, cleanup characters
/// replaced)`.
async fn translate_one_with_cleanup(
    q: &str,
    source: &str,
    target: &str,
    prompt: &Prompt,
    provider_manager: &ProviderManager,
    disable_cleanup: bool,
    stop: Option<&AtomicBool>,
) -> Result<(String, usize, usize), PipelineError> {
    // If source equals target, return the original text without translating.
    // `source` and `target` are the INTERNAL codes of the resolved source
    // and target languages (the handler resolves both sides), so alias
    // codes that denote the same language ("zh-Hans" vs "zh") compare
    // equal and short-circuit correctly.
    // Skipped for index-translate: a same-language request is a constrained
    // rewrite (e.g. zh → zh with style constraints) and must reach the
    // backend — echoing `q` would return the Chinese instruction scaffold
    // verbatim instead of a translation.
    //
    // The echo is TRIM-NORMALIZED, not byte-exact: the echoed text still
    // passes through `improve_formatting`, which trims leading/trailing
    // whitespace (and through cleanup, which strips invisible Unicode,
    // unless `--disable-cleanup`). Documented here to pin the behavior —
    // arguably an improvement over echoing the input verbatim.
    let is_identity = source == target && prompt.syntax.same_language_is_identity();
    let translated_text = if is_identity {
        q.to_string()
    } else {
        let result = provider_manager
            .translate(prompt, stop)
            .await
            .map_err(|e| match e {
                // Stopped sentinel (checked at the manager's permit
                // choke point): a sibling failed first — report the
                // skip, do NOT set the flag again, and do NOT wrap it
                // as our own failure.
                BackendError::Stopped => PipelineError::Stopped,
                e => PipelineError::Failed(TranslateError::Backend(e)),
            })?;
        // The index-translate syntax may receive a thinking block; strip it
        // before the cleanup pipeline (index-translate mode only).
        // An opening tag without a closing tag means the response was
        // truncated mid-thought — the remainder is raw reasoning, so
        // fail the request instead of returning it as the translation.
        //
        // This is the only call site that keeps the full three-arm match:
        // on `Unchanged` it consumes the already-owned response String
        // without copying it (the benchmark and LLM-detector sites use
        // `StrippedResponse::payload()` and accept the copy).
        let translated_text = if prompt.syntax.strips_thinking_block() {
            match crate::postprocess::strip_thinking_block(&result.text) {
                // No thinking tags: the payload is `result.text` itself —
                // reuse the already-owned String without copying it.
                crate::postprocess::StrippedResponse::Unchanged(_) => result.text,
                // A thinking block was stripped: the payload is a
                // (possibly empty) substring of the response.
                crate::postprocess::StrippedResponse::Stripped(payload) => payload.to_string(),
                crate::postprocess::StrippedResponse::Truncated => {
                    return Err(PipelineError::Failed(TranslateError::TruncatedResponse));
                }
            }
        } else {
            result.text
        };
        // An empty result (e.g. a thinking-block-only response) is a
        // backend failure: error instead of echoing the source text,
        // which for index-translate is the instruction scaffold, not a
        // translation.
        if translated_text.trim().is_empty() {
            return Err(PipelineError::Failed(TranslateError::EmptyResponse));
        }
        translated_text
    };

    // Apply cleanup unless disabled
    let (translated_text, removed, replaced) = if disable_cleanup {
        (translated_text, 0, 0)
    } else {
        let result = crate::cleanup::cleanup_output(&translated_text);
        if result.removed > 0 || result.replaced > 0 {
            tracing::debug!(
                removed = result.removed,
                replaced = result.replaced,
                "cleanup removed/replaced characters in LLM output"
            );
        }
        (result.cleaned, result.removed, result.replaced)
    };

    // A backend response that cleanup empties (invisible Unicode / control
    // characters only) is a backend failure like an empty response: error
    // instead of letting improve_formatting echo the source text back as
    // the "translation".
    if translated_text.trim().is_empty() {
        return Err(PipelineError::Failed(TranslateError::EmptyResponse));
    }

    // Reject punctuation-only backend responses: improve_formatting peels
    // marks the model added to a source that had none, so e.g.
    // q="hello" + backend reply "。" would otherwise yield "" as the
    // translation. A reply that survives formatting but still carries no
    // content (e.g. q="你好。" + backend reply "。" — a lone mark echoed
    // because the source ended in one) is degenerate model output just
    // like an empty response. The two failure modes keep distinct
    // messages: "empty response" is inaccurate when the backend DID
    // return a reply — it just contained nothing translatable.
    //
    // The guard does NOT apply to the identity path (no backend call was
    // made there): reporting "Backend response contained no translatable
    // content" as a 502 would present user input as a bogus upstream
    // failure. The user's content-free text is echoed back verbatim,
    // which is exactly what the same-language short-circuit promises.
    let final_text = improve_formatting(q, &translated_text);
    if !is_identity && final_text.is_empty() {
        return Err(PipelineError::Failed(TranslateError::EmptyResponse));
    }
    if !is_identity && crate::postprocess::is_content_free(&final_text) {
        return Err(PipelineError::Failed(TranslateError::NoTranslatableContent));
    }

    Ok((final_text, removed, replaced))
}

/// Maximum number of chunks (i.e. backend translation calls) a single text
/// may produce in one request.
///
/// `--char-limit` is the only bound on input size and the `--chunk-size`
/// floor is 256, so an operator misconfiguration (e.g. `--char-limit
/// 5000000`) would otherwise fan one request out into ~19,532 sequential
/// LLM round-trips. 2048 chunks covers any realistic translation task
/// (≥512KB of source at the minimum chunk size) while keeping the
/// worst-case fan-out finite.
const MAX_CHUNKS_PER_TEXT: usize = 2048;

/// Translate one text of a (possibly batch) `q`: chunk it, translate the
/// chunks in parallel (bounded by the process-wide backend-call budget
/// inside `ProviderManager::translate`), and join the results with
/// newlines.
///
/// Returns `(combined translation, cleanup characters removed, cleanup
/// characters replaced, elapsed millis)`.
///
/// `prebuilt`: an already-assembled prompt to reuse for the single-chunk
/// translation (the instTrans path — the caller length-checked exactly
/// this prompt). InstTrans requests are single-chunk by construction: the
/// fits check guarantees assembled length ≤ chunk size, and the assembled
/// prompt contains the raw text verbatim, so `prebuilt` is always usable
/// when provided.
#[allow(clippy::too_many_arguments)] // heterogeneous per-call configuration; bundling into a struct would hide more than it clarifies
async fn translate_text(
    text: &str,
    source_code: &str,
    target: &str,
    pb: &PromptBuilder,
    prebuilt: Option<&Prompt>,
    provider_manager: &ProviderManager,
    chunk_size: usize,
    disable_cleanup: bool,
    stop: &StopFlag,
) -> Result<(String, usize, usize, u64), PipelineError> {
    let start = Instant::now();
    let chunks = chunk_text(text, chunk_size);
    if chunks.len() > MAX_CHUNKS_PER_TEXT {
        // A misconfigured `--char-limit` × `--chunk-size` floor could
        // otherwise fan one request out into tens of thousands of
        // sequential LLM round-trips; the cap keeps worst-case fan-out
        // finite and rejects the request before any backend call.
        return Err(PipelineError::Failed(TranslateError::InvalidRequest(
            format!(
                "text too large for this server's configuration: it would require {} translation chunks (limit {}). Please shorten the text.",
                chunks.len(),
                MAX_CHUNKS_PER_TEXT
            ),
        )));
    }
    // InstTrans requests are single-chunk by construction (the fits check
    // guarantees the assembled prompt length ≤ chunk size, and the
    // assembled prompt contains the raw text verbatim), so a prebuilt
    // prompt must never meet multi-chunk text. Make the invariant
    // structural rather than a caller-discipline one.
    debug_assert!(
        prebuilt.is_none() || chunks.len() == 1,
        "prebuilt prompt provided for multi-chunk text"
    );

    if chunks.len() == 1 {
        // Single backend call: reuse the caller-assembled prompt (instTrans
        // path) or build one here.
        let built;
        let prompt = match prebuilt {
            Some(p) => p,
            None => {
                built = pb.build(text);
                &built
            }
        };
        // The process-wide backend-call budget (inside
        // ProviderManager::translate) bounds concurrent LLM round-trips
        // server-wide, so `--max-parallel` holds even when many texts run
        // in parallel (batch requests) — or many requests run in parallel
        // with each other.
        // A sibling already failed: don't pay for this call.
        if stop.is_set() {
            return Err(PipelineError::Stopped);
        }
        let (translated, removed, replaced) = translate_one_with_cleanup(
            text,
            source_code,
            target,
            prompt,
            provider_manager,
            disable_cleanup,
            Some(stop.inner()),
        )
        .await
        .map_err(|e| match e {
            // Skipped because a sibling already failed (the manager
            // re-checked the flag at one of its choke points): report
            // the skip WITHOUT setting the flag again — the sibling
            // that actually failed owns the flag, and the user-facing
            // error stays that sibling's FIRST real failure.
            PipelineError::Stopped => PipelineError::Stopped,
            PipelineError::Failed(e) => {
                // Signal siblings (other batch texts / chunks of this
                // request) the same way the chunked path does: no NEW
                // backend calls after a failure. Validation failures
                // (chunk-count cap, instTrans fits check) are
                // request-specific and do NOT set the flag.
                stop.set();
                PipelineError::Failed(e)
            }
        })?;
        return Ok((
            translated,
            removed,
            replaced,
            start.elapsed().as_millis() as u64,
        ));
    }

    // Chunked translation — dispatch in parallel (each call serializes
    // through the process-wide budget inside ProviderManager::translate).
    //
    // The chunk futures BORROW everything they share (join_all consumes
    // them in this scope, so no 'static lifetime is needed — the same
    // pattern as the clone-free fan-out in `detection::detect_texts`):
    // `ProviderManager` and `StopFlag` sit behind shared internal state,
    // `PromptBuilder::build` is immutable, and each future OWNS its chunk
    // String (moved in by `chunks.into_iter()`) — so no per-chunk clone
    // of the chunk, the builder, the source code, or the shared handles
    // is needed.
    let futures: Vec<_> = chunks
        .into_iter()
        .map(|chunk| {
            async move {
                // A sibling (chunk or batch text) already failed: don't
                // pay for this call.
                if stop.is_set() {
                    return Err(PipelineError::Stopped);
                }
                let prompt = pb.build(&chunk);
                translate_one_with_cleanup(
                    &chunk,
                    source_code,
                    target,
                    &prompt,
                    provider_manager,
                    disable_cleanup,
                    Some(stop.inner()),
                )
                .await
                .map_err(|e| match e {
                    // Skipped because a sibling already failed (the
                    // manager re-checked the flag at one of its choke
                    // points): report the skip WITHOUT setting the flag
                    // again — the sibling that actually failed owns the
                    // flag, and the user-facing error stays that
                    // sibling's FIRST real failure.
                    PipelineError::Stopped => PipelineError::Stopped,
                    PipelineError::Failed(e) => {
                        // Signal siblings immediately — NOT in the
                        // post-join_all consumer loop, which only runs
                        // after EVERY chunk future of this text has
                        // already completed (too late to stop chunks
                        // #3..N from dispatching real backend calls).
                        // Any chunk failure fails the whole request
                        // anyway, so setting the flag here can only
                        // suppress work that the request would never
                        // report.
                        stop.set();
                        PipelineError::Failed(e)
                    }
                })
            }
        })
        .collect();

    let results = future::join_all(futures).await;
    let mut translated_parts = Vec::new();
    let mut chunk_removed = 0usize;
    let mut chunk_replaced = 0usize;
    let mut any_stopped = false;

    for result in results {
        let (translated, removed, replaced) = match result {
            Ok(v) => v,
            // A sibling chunk failed first; its `Failed` appears earlier
            // in input order and carries the request's error.
            Err(PipelineError::Stopped) => {
                any_stopped = true;
                continue;
            }
            Err(PipelineError::Failed(e)) => {
                // The failing chunk's own error path already set the flag
                // immediately; set it again defensively so the guarantee
                // doesn't rest on a single site.
                stop.set();
                return Err(PipelineError::Failed(e));
            }
        };
        translated_parts.push(translated);
        chunk_removed += removed;
        chunk_replaced += replaced;
    }
    // Some chunks were skipped because a sibling (possibly in another
    // batch text sharing this pipeline's stop flag) failed first — the
    // partial result is unusable; the request fails with that sibling's
    // error (a `Failed` is guaranteed to exist).
    if any_stopped {
        return Err(PipelineError::Stopped);
    }

    let combined = translated_parts.join("\n");
    Ok((
        combined,
        chunk_removed,
        chunk_replaced,
        start.elapsed().as_millis() as u64,
    ))
}

/// Reject instTrans requests whose server-assembled prompt would exceed the
/// configured chunk size or character limit. The constraint scaffold only
/// makes sense for a single-chunk request, and the client cannot check this
/// itself because the scaffold format is server-authoritative.
///
/// This is the authority on instTrans ASSEMBLED-prompt length (the
/// interaction of all fields plus scaffold overhead). The handler
/// additionally rejects at the parse boundary any constraint line that is
/// not shorter than the chunk size / char limit (see
/// [`validate_inst_trans_request`]) — such a line is embedded
/// verbatim in the scaffold, so it guarantees a reject here; rejecting it
/// early skips the assembly (and, with source=auto + --llm-detect, the
/// detection round-trip) the guaranteed-reject request would otherwise pay
/// for first. The prompt checked here is the same object the translation
/// reuses (see the loop in [`run_pipeline`]), so the scaffold is assembled
/// exactly once per request.
fn check_inst_trans_prompt_fits(
    prompt: &Prompt,
    chunk_size: usize,
    char_limit: usize,
) -> Result<(), TranslateError> {
    let assembled = prompt.user.chars().count();
    if assembled > chunk_size {
        return Err(TranslateError::InvalidRequest(format!(
            "instTrans mode: the assembled prompt ({assembled} characters) exceeds the chunk size ({chunk_size}). Shorten the text or turn off instTrans mode."
        )));
    }
    if assembled > char_limit {
        return Err(TranslateError::InvalidRequest(format!(
            "instTrans mode: the assembled prompt ({assembled} characters) exceeds the server's character limit ({char_limit}). Shorten the text or turn off instTrans mode."
        )));
    }
    Ok(())
}

/// Validate the instTrans constraint fields before any scaffold assembly
/// or detection round-trip is paid for.
///
/// Three request-level rules: constraints require the index-translate
/// syntax, they are not supported with batch `q`, and a constraint line
/// that is not shorter than the chunk size / char limit can never produce
/// a prompt that fits (the scaffold embeds each line verbatim plus the
/// raw text and overhead) — reject the guaranteed-reject cases here, at
/// the parse boundary. There are two stages of instTrans length
/// validation: this early per-line reject, and
/// [`check_inst_trans_prompt_fits`] on the ASSEMBLED prompt length (field
/// interactions, scaffold overhead). Fields with no non-whitespace
/// content are no-ops that trigger no scaffold at all (see
/// [`InstTransConstraints::from_wire`]).
fn validate_inst_trans_request(
    inst_trans: &Option<InstTransConstraints>,
    syntax: TranslationSyntax,
    q: &QueryText,
    config: &ServerConfig,
) -> Result<(), TranslateError> {
    if inst_trans.is_some() && !syntax.is_index_translate() {
        return Err(TranslateError::InvalidRequest(
            "inst_trans_* fields require syntax=index-translate".to_string(),
        ));
    }
    if inst_trans.is_some() && q.is_batch() {
        return Err(TranslateError::InvalidRequest(
            "inst_trans constraints are not supported with batch q".to_string(),
        ));
    }
    if let Some(it) = inst_trans {
        // Reject guaranteed-reject constraint lines at the parse boundary:
        // the scaffold embeds each line verbatim plus the raw text and
        // overhead, so a line that is not shorter than the chunk size (or
        // the char limit) can never produce a prompt that fits.
        let overlong = it
            .hard
            .iter()
            .chain(it.soft.iter())
            .chain(std::iter::once(&it.genre))
            .find(|line| {
                let len = line.chars().count();
                len >= config.chunk_size || len >= config.char_limit
            });
        if let Some(line) = overlong {
            let len = line.chars().count();
            // Name BOTH bounds: the reject fires on chunk-size OR
            // char-limit, and operators can configure the char limit
            // below the chunk size, in which case naming only the chunk
            // size would describe a bound the line is under.
            return Err(TranslateError::InvalidRequest(format!(
                "inst_trans mode: a constraint line ({len} characters) is not shorter than the chunk size ({}) or the character limit ({}); it can never produce a prompt that fits. Shorten the constraint or turn off instTrans mode.",
                config.chunk_size, config.char_limit
            )));
        }
    }
    Ok(())
}

/// Defensive re-check of a field [`check_params`] already validated
/// before `run_translation` ran.
///
/// Production cannot reach the `Err` arm — the wire gate rejects the
/// request first (400, same message) — but the request path must not
/// be able to PANIC on an invariant the compiler cannot see, so a
/// `None` degrades to the SAME 400 `TranslateError::InvalidRequest`
/// message the validation path would have produced ("Invalid
/// request: missing {name} parameter", byte-identical to
/// `validate_q_params`' required-scalar message) instead of an
/// `.expect()` abort.
fn required_field<'a, T>(field: &'a Option<T>, name: &str) -> Result<&'a T, TranslateError> {
    field.as_ref().ok_or_else(|| {
        TranslateError::InvalidRequest(format!("Invalid request: missing {name} parameter"))
    })
}

/// Validate the format parameter (text or html).
///
/// Domain-side pipeline validation: returns
/// [`TranslateError::InvalidRequest`] (which the `/translate` boundary
/// maps to 400) rather than the wire [`ErrorResponse`] — the pipeline
/// speaks the domain error end to end, exactly like [`check_tone`].
fn check_format(format: &str) -> Result<(), TranslateError> {
    match format {
        "text" | "html" => Ok(()),
        _ => Err(TranslateError::InvalidRequest(
            "Invalid format. Supported formats: text, html".to_string(),
        )),
    }
}

/// Validate and parse the syntax parameter (default or index-translate).
///
/// The supported-values list in the error message is derived from the
/// `TranslationSyntax` enum's wire values (built only when a request
/// actually sends an invalid value), so it cannot drift from the enum.
/// Domain-side pipeline validation: returns
/// [`TranslateError::InvalidRequest`] (which the `/translate` boundary
/// maps to 400) rather than the wire [`ErrorResponse`] — the pipeline
/// speaks the domain error end to end, exactly like [`check_tone`].
fn check_syntax(syntax: &str) -> Result<TranslationSyntax, TranslateError> {
    TranslationSyntax::from_str(syntax, false).map_err(|_| {
        let supported = TranslationSyntax::value_variants()
            .iter()
            .map(TranslationSyntax::as_str)
            .collect::<Vec<_>>()
            .join(", ");
        TranslateError::InvalidRequest(format!("Invalid syntax. Supported syntaxes: {supported}"))
    })
}

/// Validate the tone parameter (neutral, formal, or informal).
///
/// Validated in the same pipeline style as [`check_format`] and
/// [`check_syntax`]: an unknown value is a client error (400), not a
/// silently-ignored preference — before this check, prompt.rs's tone
/// match only recognized "formal"/"informal"/"neutral" and ignored
/// anything else, so the request would proceed with no tone
/// instruction at all. Applied unconditionally: the index-translate
/// syntax ignores tone semantically (no tone slot in its prompt), but
/// an unknown value is still rejected — exactly how unknown
/// format/syntax values are treated in that mode.
fn check_tone(tone: &str) -> Result<(), TranslateError> {
    match tone {
        "neutral" | "formal" | "informal" => Ok(()),
        _ => Err(TranslateError::InvalidRequest(
            "Invalid tone. Supported tones: neutral, formal, informal".to_string(),
        )),
    }
}

/// Resolve each text's source language.
///
/// With an explicit `source` the lookup happens once; with `source =
/// "auto"` each text is detected independently (a batch can mix
/// languages). Detection runs through the shared orchestration
/// (`detection::detect_texts`): all texts in parallel, input order
/// preserved — with `--llm-detect` each detection is a full backend
/// round-trip that serializes through the process-wide backend-call
/// budget, so a serial loop would serialize 2N round-trips for an N-text
/// batch.
async fn resolve_source_languages<'a>(
    source: &str,
    q: &'a QueryText,
    config: &ServerConfig,
    syntax: TranslationSyntax,
    provider_manager: &Arc<ProviderManager>,
) -> Result<Vec<ResolvedText<'a>>, TranslateError> {
    if source == "auto" {
        // Use LLM-based detection if enabled, otherwise fall back to
        // whatlang.
        let detected_all =
            crate::detection::detect_texts(config, syntax, provider_manager, q.as_slice()).await;
        Ok(q.as_slice()
            .iter()
            .zip(detected_all)
            .map(|(text, detected)| ResolvedText {
                text,
                source: detected.language,
                detection: Some(detected),
            })
            .collect())
    } else {
        let src_lang = get_language_from_code(source)
            .ok_or_else(|| TranslateError::InvalidRequest(format!("{source} is not supported")))?;
        Ok(q.as_slice()
            .iter()
            .map(|text| ResolvedText {
                text,
                source: src_lang,
                detection: None,
            })
            .collect())
    }
}

/// Translate every resolved text in parallel (bounded by the process-wide
/// backend-call budget) and return the per-text results in input order.
///
/// Texts run in parallel (every backend call they make serializes through
/// the process-wide backend-call budget); results are re-joined in input
/// order, so `translatedText[i]` always corresponds to `q[i]`. If any
/// text fails, the whole request fails with the first error in input
/// order. The shared stop flag then prevents NEW backend calls
/// (in-flight ones complete), so a failing batch does not pay for every
/// remaining text.
///
/// This is the single execution path for both auto and explicit sources:
/// a validation or behavior added here applies to both.
///
/// The per-request deadline (`--request-deadline`) is enforced by the
/// CALLER: `run_translation` wraps language detection AND this pipeline
/// in one `tokio::time::timeout`, so this function is not
/// deadline-bounded itself (a deadline around only this join would have
/// excluded the LLM-detection phase that runs before it).
async fn run_pipeline(
    resolved: &[ResolvedText<'_>],
    target_code: &str,
    pb: &PromptBuilder,
    inst_trans: Option<InstTransConstraints>,
    config: &ServerConfig,
    provider_manager: &Arc<ProviderManager>,
) -> Result<Vec<TranslatedText>, TranslateError> {
    let chunk_size = config.chunk_size;
    let char_limit = config.char_limit;
    let disable_cleanup = config.disable_cleanup;

    let stop = StopFlag::new();
    let text_futures: Vec<_> = resolved
        .iter()
        .map(|rt| {
            // Borrow the text instead of cloning it: join_all consumes
            // the futures in this scope, so the borrow never outlives
            // `resolved` (the same pattern as the clone-free fan-out in
            // `detection::detect_texts`). The clone was the one
            // non-trivial allocation per batch text (arbitrary user
            // text).
            let text = rt.text;
            let source_code = rt.source.internal_code;
            let mut pb = pb.clone();
            pb.set_source_language(rt.source.name);
            pb.set_source_language_zh(rt.source.zh_name);
            let inst_trans = inst_trans.clone();
            let provider_manager = provider_manager.clone();
            let stop = stop.clone();
            async move {
                // instTrans constraints: the scaffold only makes sense for a
                // single-chunk request (the assembled prompt is what gets sent, so
                // only the server can measure it), so it is enforced server-side.
                // The prompt is assembled once, length-checked, and then reused for
                // the (single-chunk) translation — no double assembly.
                let prompt = if inst_trans.is_some() {
                    let p = pb.build(text);
                    check_inst_trans_prompt_fits(&p, chunk_size, char_limit)
                        .map_err(PipelineError::Failed)?;
                    Some(p)
                } else {
                    None
                };

                translate_text(
                    text,
                    source_code,
                    target_code,
                    &pb,
                    prompt.as_ref(),
                    &provider_manager,
                    chunk_size,
                    disable_cleanup,
                    &stop,
                )
                .await
            }
        })
        .collect();

    // The per-request deadline (--request-deadline) is enforced by the
    // caller (run_translation wraps detection + this pipeline in one
    // tokio::time::timeout), so this join itself is not deadline-bounded.
    // 504 Gateway Timeout remains the honest status for expiry: the work
    // was dispatched to an upstream that didn't answer in time.
    let results = futures::future::join_all(text_futures).await;

    let mut out: Vec<TranslatedText> = Vec::with_capacity(results.len());
    for result in results {
        let (translated, removed, replaced, ms) = match result {
            Ok(v) => v,
            // A sibling text failed first; its `Failed` appears elsewhere
            // in input order and carries the request's error.
            Err(PipelineError::Stopped) => continue,
            // The first error in input order fails the whole request.
            Err(PipelineError::Failed(e)) => return Err(e),
        };
        out.push(TranslatedText {
            translated,
            cleanup_removed: removed,
            cleanup_replaced: replaced,
            elapsed_ms: ms,
        });
    }
    Ok(out)
}

/// The domain pipeline behind POST /translate: validate instTrans usage,
/// resolve languages (detecting when `source` is `"auto"`), translate
/// every text (chunked, parallel), and assemble the response body.
///
/// With `--request-deadline` set, ONE deadline covers the WHOLE request
/// ("detection + all chunks, all retries"): language resolution and the
/// translation pipeline run inside a single `tokio::time::timeout`, so
/// with `--llm-detect` the detection round-trips — each with its own
/// retry/backoff — cannot burn the request budget before any translation
/// begins. On expiry the request fails with
/// [`TranslateError::DeadlineExceeded`] (504) and the server logs the
/// expiry.
///
/// Returns the response body; on failure a [`TranslateError`] that carries
/// no HTTP status — the handler decides the wire error
/// ([`TranslateError::to_error_response`]).
async fn run_translation(
    body: TranslateRequest,
    config: &ServerConfig,
    provider_manager: &Arc<ProviderManager>,
) -> Result<TranslateResponse, TranslateError> {
    // Defensive re-checks of fields `check_params` already validated
    // (see `required_field`): unreachable in production, but the
    // request path fails with the same 400 message the validation
    // path would produce — never with a panic.
    let q = required_field(&body.q, "q")?;
    let source = required_field(&body.source, "source")?;
    let target = required_field(&body.target, "target")?;
    let format = body.format.as_deref().unwrap_or("text");
    check_format(format)?;

    // Effective syntax: per-request value if present, else the server-level setting.
    let syntax = body
        .syntax
        .as_deref()
        .map(check_syntax)
        .transpose()?
        .unwrap_or(config.translation_syntax);

    // Tone is validated against the accepted set at the same site (and
    // in the same style) as format and syntax above: present and not
    // one of the accepted values -> 400. Unconditional — see
    // `check_tone` for why index-translate rejects unknown tones too.
    if let Some(tone) = body.tone.as_deref() {
        check_tone(tone)?;
    }

    // --- instTrans constraint validation ---
    // Constraints are first-class request fields (not smuggled into `q`);
    // the server assembles them into the instruction scaffold (see
    // PromptBuilder::build_index_translate).
    // Move the constraint fields OUT of the request: `run_translation`
    // owns `body` (the handler's last consumer of it), so no
    // Option<String> clone is paid here.
    let inst_trans = InstTransConstraints::from_wire(
        body.inst_trans_hard,
        body.inst_trans_soft,
        body.inst_trans_genre,
    );
    validate_inst_trans_request(&inst_trans, syntax, q, config)?;

    let tgt_lang = get_language_from_code(target)
        .ok_or_else(|| TranslateError::InvalidRequest(format!("{target} is not supported")))?;

    let mut pb = PromptBuilder::new();
    pb.set_format(format);
    pb.set_syntax(syntax);
    pb.set_inst_trans(inst_trans.clone());
    pb.set_target_language(tgt_lang.name);
    pb.set_target_language_zh(tgt_lang.zh_name);
    pb.set_tone(body.tone.as_deref());

    // ONE deadline over BOTH phases — language detection AND the
    // translation pipeline — so `--request-deadline` means "total
    // wall-clock budget for this request" exactly as the CLI help
    // promises. Without the outer timeout here, `--llm-detect` requests
    // could spend an unbounded amount of time in detection (one backend
    // round-trip per text, each with its own retry/backoff loops) before
    // the pipeline's deadline even started. `run_with_deadline` applies
    // the timeout only when `args.request_deadline > 0` (0 = disabled).
    let (resolved, results) = match run_with_deadline(config.request_deadline, async {
        let resolved =
            resolve_source_languages(source, q, config, syntax, provider_manager).await?;
        let results = run_pipeline(
            &resolved,
            tgt_lang.internal_code,
            &pb,
            inst_trans,
            config,
            provider_manager,
        )
        .await?;
        Ok((resolved, results))
    })
    .await
    {
        Ok(Ok((resolved, results))) => (resolved, results),
        Ok(Err(e)) => return Err(e),
        Err(_deadline_hit) => {
            tracing::warn!(
                deadline_secs = config.request_deadline,
                "request deadline exceeded (detection + translation)"
            );
            return Err(TranslateError::DeadlineExceeded(config.request_deadline));
        }
    };

    let detections: Vec<LangDetect> = resolved
        .iter()
        .filter_map(|r| r.detection.clone())
        .collect();
    // `body` is partially moved (the instTrans fields went to
    // `from_wire`), so its report-related fields — all `Copy` — are
    // read directly.
    Ok(build_response(
        q,
        results,
        &detections,
        body.alternatives,
        body.enable_cleanup_reporting,
        body.enable_performance_reporting,
    ))
}

/// POST /translate — full translation endpoint with optional language detection,
/// chunking, and parallel translation.
///
/// Thin HTTP boundary: parse + validate the wire request (these return
/// HTTP-level errors directly), run the domain pipeline, and map the
/// domain error to the wire error exactly once.
#[post("/translate")]
pub async fn translate(
    req: HttpRequest,
    payload: web::Payload,
    config: web::Data<Arc<ServerConfig>>,
    provider_manager: web::Data<Arc<ProviderManager>>,
) -> Result<HttpResponse, ErrorResponse> {
    let body = parse_payload(req, payload).await?;
    check_params(
        &body,
        &config,
        &[("source", &body.source), ("target", &body.target)],
    )?;

    // `body` is moved into the pipeline: it owns the parsed request, so
    // run_translation can move the instTrans fields out instead of
    // cloning them (the pipeline is the last consumer of the body).
    match run_translation(body, &config, &provider_manager).await {
        Ok(response) => Ok(HttpResponse::Ok().json(response)),
        Err(domain_err) => Err(domain_err.to_error_response()),
    }
}

#[cfg(test)]
mod check_tests {
    use super::{TranslateError, check_format, check_syntax};
    use crate::prompt::TranslationSyntax;

    /// `check_syntax` rejects unknown syntax values with the domain
    /// error (400 at the wire boundary) and accepts both wire values.
    #[test]
    fn test_check_syntax_validation() {
        assert_eq!(check_syntax("default").unwrap(), TranslationSyntax::Default);
        assert_eq!(
            check_syntax("index-translate").unwrap(),
            TranslationSyntax::IndexTranslate
        );
        let err = check_syntax("bogus").unwrap_err();
        match &err {
            TranslateError::InvalidRequest(msg) => assert!(msg.contains("Invalid syntax")),
            other => panic!("expected InvalidRequest, got {other:?}"),
        }
        // The wire mapping keeps the same client-facing answer: 400.
        assert_eq!(err.to_error_response().status, 400);
    }

    /// `check_format` accepts `text`/`html` and rejects anything else
    /// with the exact client-facing message (400 at the wire boundary).
    #[test]
    fn test_check_format_validation() {
        check_format("text").unwrap();
        check_format("html").unwrap();
        let err = check_format("markdown").unwrap_err();
        match &err {
            TranslateError::InvalidRequest(msg) => {
                assert_eq!(msg, "Invalid format. Supported formats: text, html")
            }
            other => panic!("expected InvalidRequest, got {other:?}"),
        }
        assert_eq!(err.to_error_response().status, 400);
    }
}
