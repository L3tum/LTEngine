//! Translation pipeline and /translate endpoint.
//!
//! The HTTP handler is a thin boundary: it parses/validates the wire
//! request, runs the domain pipeline ([`run_translation`]), and maps the
//! pipeline's domain error ([`TranslateError`]) to the wire error
//! ([`ErrorResponse`]) exactly once. Domain functions speak
//! `TranslateError` — they know nothing about HTTP statuses.

use actix_web::{HttpRequest, HttpResponse, post, web};
use futures::future;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::backend::{BackendError, BackendTimings, ProviderManager};
use crate::chunking::chunk_text;
use crate::cli::Args;
use crate::error_response::ErrorResponse;
use crate::languages::{LangDetect, Language, get_language_from_code};
use crate::postprocess::improve_formatting;
use crate::prompt::{InstTransConstraints, Prompt, PromptBuilder, TranslationSyntax};
use crate::request::{
    QueryText, TranslateRequest, check_format, check_params, check_syntax, parse_payload,
};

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
            TranslateError::DeadlineExceeded(secs) => ErrorResponse {
                error: format!(
                    "Request timed out after {}s waiting on the translation backend (see --request-deadline); try a smaller payload or a faster backend",
                    secs
                ),
                status: 504,
            },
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
fn map_translation_error(e: &BackendError) -> ErrorResponse {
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
/// Once any task fails, no NEW backend call is dispatched: every backend
/// call site re-checks the flag before dispatching, so work queued behind
/// the budget permit drains without calling the backend (in-flight calls
/// complete — aborting a mid-flight LLM round-trip would require
/// restructuring the provider call). This bounds the wasted work of a
/// failing request to at most `--max-parallel` in-flight calls
/// instead of every remaining text/chunk of the request.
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

/// The translation result for one `q` item.
struct TranslatedText {
    /// The final translated text.
    translated: String,
    /// Characters removed by cleanup.
    cleanup_removed: usize,
    /// Characters replaced by cleanup.
    cleanup_replaced: usize,
    /// Backend timing information, when the backend reported it.
    backend_timings: Option<BackendTimings>,
    /// Wall-clock milliseconds spent translating this text.
    elapsed_ms: u64,
}

/// Translate a single text chunk with cleanup and post-processing.
///
/// Takes the fully assembled [`Prompt`] (the caller decides which prompt
/// to assemble — instTrans requests reuse their length-checked prompt, so
/// the scaffold is assembled exactly once per request). The prompt carries
/// the syntax it was assembled for, so post-processing branches on
/// `prompt.syntax` rather than a parallel parameter.
///
/// Returns `(final text, cleanup characters removed, cleanup characters
/// replaced, backend timing)`.
async fn translate_one_with_cleanup(
    q: &str,
    source: &str,
    target: &str,
    prompt: &Prompt,
    provider_manager: &ProviderManager,
    disable_cleanup: bool,
) -> Result<(String, usize, usize, Option<BackendTimings>), TranslateError> {
    // If source equals target, return the original text without translating.
    // `source` and `target` are the INTERNAL codes of the resolved source
    // and target languages (the handler resolves both sides), so alias
    // codes that denote the same language ("zh-Hans" vs "zh") compare
    // equal and short-circuit correctly.
    // Skipped for index-translate: a same-language request is a constrained
    // rewrite (e.g. zh → zh with style constraints) and must reach the
    // backend — echoing `q` would return the Chinese instruction scaffold
    // verbatim instead of a translation.
    let is_identity = source == target && prompt.syntax.same_language_is_identity();
    let (translated_text, backend_timings) = if is_identity {
        (q.to_string(), None)
    } else {
        let result = provider_manager
            .translate(prompt)
            .await
            .map_err(TranslateError::Backend)?;
        // Index-Translate models may prepend a thinking block; strip it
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
                    return Err(TranslateError::TruncatedResponse);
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
            return Err(TranslateError::EmptyResponse);
        }
        (translated_text, result.backend_timings)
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
        return Err(TranslateError::EmptyResponse);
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
        return Err(TranslateError::EmptyResponse);
    }
    if !is_identity && crate::postprocess::is_content_free(&final_text) {
        return Err(TranslateError::NoTranslatableContent);
    }

    Ok((final_text, removed, replaced, backend_timings))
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
/// characters replaced, last chunk's backend timing, elapsed millis)`.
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
) -> Result<(String, usize, usize, Option<BackendTimings>, u64), PipelineError> {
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
        let (translated, removed, replaced, timing) = translate_one_with_cleanup(
            text,
            source_code,
            target,
            prompt,
            provider_manager,
            disable_cleanup,
        )
        .await
        .map_err(|e| {
            // Signal siblings (other batch texts / chunks of this request)
            // the same way the chunked path does: no NEW backend calls after
            // a failure. Validation failures (chunk-count cap, instTrans
            // fits check) are request-specific and do NOT set the flag.
            stop.set();
            PipelineError::Failed(e)
        })?;
        return Ok((
            translated,
            removed,
            replaced,
            timing,
            start.elapsed().as_millis() as u64,
        ));
    }

    // Chunked translation — dispatch in parallel (each call serializes
    // through the process-wide budget inside ProviderManager::translate)
    let pm_for_chunks = provider_manager.clone();
    let pb_for_chunks = pb.clone();
    let source_owned = source_code.to_string();
    let stop_for_chunks = stop.clone();
    let futures: Vec<_> = chunks
        .into_iter()
        .map(|chunk| {
            let pm = pm_for_chunks.clone();
            let pb = pb_for_chunks.clone();
            let source_clone = source_owned.clone();
            let stop_flag = stop_for_chunks.clone();
            async move {
                // A sibling (chunk or batch text) already failed: don't
                // pay for this call.
                if stop_flag.is_set() {
                    return Err(PipelineError::Stopped);
                }
                let prompt = pb.build(&chunk);
                translate_one_with_cleanup(
                    &chunk,
                    &source_clone,
                    target,
                    &prompt,
                    &pm,
                    disable_cleanup,
                )
                .await
                .map_err(|e| {
                    // Signal siblings immediately — NOT in the post-join_all
                    // consumer loop, which only runs after EVERY chunk future
                    // of this text has already completed (too late to stop
                    // chunks #3..N from dispatching real backend calls).
                    // Any chunk failure fails the whole request anyway, so
                    // setting the flag here can only suppress work that the
                    // request would never report.
                    stop_flag.set();
                    PipelineError::Failed(e)
                })
            }
        })
        .collect();

    let results = future::join_all(futures).await;
    let mut translated_parts = Vec::new();
    let mut chunk_timings: Vec<Option<BackendTimings>> = Vec::new();
    let mut chunk_removed = 0usize;
    let mut chunk_replaced = 0usize;
    let mut any_stopped = false;

    for result in results {
        let (translated, removed, replaced, timing) = match result {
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
        chunk_timings.push(timing);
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
    let last_timing = chunk_timings.last().cloned().flatten();
    Ok((
        combined,
        chunk_removed,
        chunk_replaced,
        last_timing,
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
    args: &Args,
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
                len >= args.chunk_size || len >= args.char_limit
            });
        if let Some(line) = overlong {
            let len = line.chars().count();
            // Name BOTH bounds: the reject fires on chunk-size OR
            // char-limit, and operators can configure the char limit
            // below the chunk size, in which case naming only the chunk
            // size would describe a bound the line is under.
            return Err(TranslateError::InvalidRequest(format!(
                "inst_trans mode: a constraint line ({len} characters) is not shorter than the chunk size ({}) or the character limit ({}); it can never produce a prompt that fits. Shorten the constraint or turn off instTrans mode.",
                args.chunk_size, args.char_limit
            )));
        }
    }
    Ok(())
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
    args: &Args,
    syntax: TranslationSyntax,
    provider_manager: &Arc<ProviderManager>,
) -> Result<Vec<ResolvedText<'a>>, TranslateError> {
    if source == "auto" {
        // Use LLM-based detection if enabled, otherwise fall back to
        // whatlang.
        let detected_all =
            crate::detection::detect_texts(args, syntax, provider_manager, q.as_slice()).await;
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
    args: &Args,
    provider_manager: &Arc<ProviderManager>,
) -> Result<Vec<TranslatedText>, TranslateError> {
    let chunk_size = args.chunk_size;
    let char_limit = args.char_limit;
    let disable_cleanup = args.disable_cleanup;

    let stop = StopFlag::new();
    let text_futures: Vec<_> = resolved
        .iter()
        .map(|rt| {
            let text = rt.text.clone();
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
                    let p = pb.build(&text);
                    check_inst_trans_prompt_fits(&p, chunk_size, char_limit)
                        .map_err(PipelineError::Failed)?;
                    Some(p)
                } else {
                    None
                };

                translate_text(
                    &text,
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
        let (translated, removed, replaced, timing, ms) = match result {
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
            backend_timings: timing,
            elapsed_ms: ms,
        });
    }
    Ok(out)
}

/// Assemble the LibreTranslate-shaped JSON response body.
///
/// `detections` is empty iff `source` was not `"auto"` — the
/// `detectedLanguage` field is present exactly in the auto case (and the
/// performance report's `detect` timings come from the same data).
fn build_response(
    q: &QueryText,
    results: &[TranslatedText],
    detections: &[LangDetect],
    body: &TranslateRequest,
) -> serde_json::Value {
    let translated_texts: Vec<String> = results.iter().map(|r| r.translated.clone()).collect();
    let mut response =
        serde_json::json!({"translatedText": q.shaped_translated_text(translated_texts)});

    // For API compatibility with LibreTranslate.
    if body.alternatives.is_some_and(|v| v > 0) {
        response["alternatives"] = q.shaped_empty_alternatives();
    }

    if !detections.is_empty() {
        let detected_lang_array = if q.is_batch() {
            serde_json::Value::Array(
                detections
                    .iter()
                    .map(|d| {
                        serde_json::json!({
                            "language": d.language.code,
                            "confidence": d.confidence
                        })
                    })
                    .collect(),
            )
        } else {
            serde_json::json!({
                "language": detections[0].language.code,
                "confidence": detections[0].confidence
            })
        };
        response["detectedLanguage"] = detected_lang_array;
    }

    // Add cleanup report if requested
    let mut reports = serde_json::Map::new();
    if body.enable_cleanup_reporting == Some(true) {
        let total_cleanup_removed: usize = results.iter().map(|r| r.cleanup_removed).sum();
        let total_cleanup_replaced: usize = results.iter().map(|r| r.cleanup_replaced).sum();
        reports.insert(
            "cleanup".to_string(),
            serde_json::json!({
                "removed": total_cleanup_removed,
                "replaced": total_cleanup_replaced
            }),
        );
    }

    // Add performance report if requested
    if body.enable_performance_reporting == Some(true) {
        let total_detect_ms: u64 = detections.iter().map(|d| d.detect_time_ms).sum();
        let total_translate_ms: u64 = results.iter().map(|r| r.elapsed_ms).sum();

        let backend_timings_json: Vec<serde_json::Value> = results
            .iter()
            .map(|r| match &r.backend_timings {
                Some(bt) => serde_json::to_value(bt).unwrap_or(serde_json::Value::Null),
                None => serde_json::Value::Null,
            })
            .collect();

        reports.insert(
            "performance".to_string(),
            serde_json::json!({
                "detect": {
                    "total_ms": total_detect_ms,
                    "per_text_ms": detections.iter().map(|d| d.detect_time_ms).collect::<Vec<_>>()
                },
                "translate": {
                    "total_ms": total_translate_ms,
                    "per_text_ms": results.iter().map(|r| r.elapsed_ms).collect::<Vec<_>>()
                },
                "backend_timings": backend_timings_json
            }),
        );
    }

    if !reports.is_empty() {
        response["reports"] = serde_json::Value::Object(reports);
    }

    response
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
/// Returns the response JSON; on failure a [`TranslateError`] that carries
/// no HTTP status — the handler decides the wire error
/// ([`TranslateError::to_error_response`]).
async fn run_translation(
    body: &TranslateRequest,
    args: &Args,
    provider_manager: &Arc<ProviderManager>,
) -> Result<serde_json::Value, TranslateError> {
    let q = body.q.as_ref().expect("q was validated by check_params");
    let source = body
        .source
        .as_ref()
        .expect("source was validated by check_params");
    let target = body
        .target
        .as_ref()
        .expect("target was validated by check_params");
    let format = body.format.as_deref().unwrap_or("text");
    check_format(format).map_err(|e| TranslateError::InvalidRequest(e.error))?;

    // Effective syntax: per-request value if present, else the server-level setting.
    let syntax = match body.syntax.as_deref().map(check_syntax).transpose() {
        Ok(v) => v.unwrap_or(args.translation_syntax),
        Err(e) => return Err(TranslateError::InvalidRequest(e.error)),
    };

    // --- instTrans constraint validation ---
    // Constraints are first-class request fields (not smuggled into `q`);
    // the server assembles them into the instruction scaffold (see
    // PromptBuilder::build_index_translate).
    let inst_trans = InstTransConstraints::from_wire(
        body.inst_trans_hard.clone(),
        body.inst_trans_soft.clone(),
        body.inst_trans_genre.clone(),
    );
    validate_inst_trans_request(&inst_trans, syntax, q, args)?;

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
    // the pipeline's deadline even started.
    let (resolved, results) = if args.request_deadline > 0 {
        match tokio::time::timeout(Duration::from_secs(args.request_deadline), async {
            let resolved =
                resolve_source_languages(source, q, args, syntax, provider_manager).await?;
            let results = run_pipeline(
                &resolved,
                tgt_lang.internal_code,
                &pb,
                inst_trans,
                args,
                provider_manager,
            )
            .await?;
            Ok((resolved, results))
        })
        .await
        {
            Ok(Ok((resolved, results))) => (resolved, results),
            Ok(Err(e)) => return Err(e),
            Err(_elapsed) => {
                tracing::warn!(
                    deadline_secs = args.request_deadline,
                    "request deadline exceeded (detection + translation)"
                );
                return Err(TranslateError::DeadlineExceeded(args.request_deadline));
            }
        }
    } else {
        let resolved = resolve_source_languages(source, q, args, syntax, provider_manager).await?;
        let results = run_pipeline(
            &resolved,
            tgt_lang.internal_code,
            &pb,
            inst_trans,
            args,
            provider_manager,
        )
        .await?;
        (resolved, results)
    };

    let detections: Vec<LangDetect> = resolved
        .iter()
        .filter_map(|r| r.detection.clone())
        .collect();
    Ok(build_response(q, &results, &detections, body))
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
    args: web::Data<Arc<Args>>,
    provider_manager: web::Data<Arc<ProviderManager>>,
) -> Result<HttpResponse, ErrorResponse> {
    let body = parse_payload(req, payload).await?;
    check_params(
        &body,
        &args,
        &[("source", &body.source), ("target", &body.target)],
    )?;

    match run_translation(&body, &args, &provider_manager).await {
        Ok(response) => Ok(HttpResponse::Ok().json(response)),
        Err(domain_err) => Err(domain_err.to_error_response()),
    }
}
