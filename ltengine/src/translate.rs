//! Translation pipeline and /translate endpoint.

use actix_web::{HttpRequest, HttpResponse, post, web};
use futures::future;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::backend::{BackendError, BackendTimings, ProviderManager};
use crate::chunking::chunk_text;
use crate::cli::Args;
use crate::detection::create_detector;
use crate::error_response::ErrorResponse;
use crate::languages::{Language, get_language_from_code};
use crate::postprocess::improve_formatting;
use crate::prompt::{InstTransConstraints, Prompt, PromptBuilder};
use crate::request::{check_format, check_params, check_syntax, parse_payload};

/// Map a translation backend error to an HTTP ErrorResponse.
///
/// Client-facing messages are deliberately generic: the anyhow chain (and
/// some `BackendError` variants) can include the backend URL, the
/// backend's model list, or other server-side details that belong in the
/// server log (printed above), not in API responses.
fn map_translation_error(e: anyhow::Error) -> ErrorResponse {
    eprintln!("translation error: {}", e);

    let (msg, status) = if let Some(backend_err) = e.downcast_ref::<BackendError>() {
        match backend_err {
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
            // backend's full model list — logged above, not echoed.
            BackendError::ModelNotFound(_) => (
                "Requested model is not available on the backend".to_string(),
                404,
            ),
            BackendError::Retryable(_) => ("Backend temporarily unavailable".to_string(), 503),
        }
    } else {
        // Unknown error type: full chain logged above, generic message only.
        ("Translation backend error".to_string(), 503)
    };

    ErrorResponse { error: msg, status }
}

/// Shared stop signal for a parallel translation pipeline.
///
/// Once any task fails, no NEW backend call is dispatched: every backend
/// call site re-checks the flag after acquiring its semaphore permit, so
/// work queued behind the permit drains without calling the backend
/// (in-flight calls complete — aborting a mid-flight LLM round-trip would
/// require restructuring the provider call). This bounds the wasted work
/// of a failing request to at most `--max-parallel` in-flight calls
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
    Failed(ErrorResponse),
    /// Work skipped because a sibling failed first — never user-facing on
    /// its own: whenever `Stopped` is observed, a `Failed` is guaranteed
    /// to be present in the same result set (the flag is only set by a
    /// task that actually failed).
    Stopped,
}

/// Translate a single text chunk with cleanup and post-processing.
///
/// Takes the fully assembled [`Prompt`] (the caller decides which prompt
/// to assemble — instTrans requests reuse their length-checked prompt, so
/// the scaffold is assembled exactly once per request). The prompt carries
/// the syntax it was assembled for, so post-processing branches on
/// `prompt.syntax` rather than a parallel parameter.
pub async fn translate_one_with_cleanup(
    q: &str,
    source: &str,
    target: &str,
    prompt: &Prompt,
    provider_manager: &ProviderManager,
    disable_cleanup: bool,
) -> Result<(String, usize, usize, Option<BackendTimings>), ErrorResponse> {
    // If source equals target, return the original text without translating.
    // `source` and `target` are the INTERNAL codes of the resolved source
    // and target languages (the handler resolves both sides), so alias
    // codes that denote the same language ("zh-Hans" vs "zh") compare
    // equal and short-circuit correctly.
    // Skipped for index-translate: a same-language request is a constrained
    // rewrite (e.g. zh → zh with style constraints) and must reach the
    // backend — echoing `q` would return the Chinese instruction scaffold
    // verbatim instead of a translation.
    let (translated_text, backend_timings) = if source == target
        && prompt.syntax.same_language_is_identity()
    {
        (q.to_string(), None)
    } else {
        let result = provider_manager
            .translate(prompt)
            .await
            .map_err(map_translation_error)?;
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
                crate::postprocess::StrippedResponse::Stripped(payload) => {
                    payload.to_string()
                }
                crate::postprocess::StrippedResponse::Truncated => {
                    return Err(ErrorResponse {
                        error: "Backend returned a truncated response (unclosed thinking block); please try again".to_string(),
                        status: 502,
                    })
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
            return Err(ErrorResponse {
                error: "Backend returned an empty response; please try again".to_string(),
                status: 502,
            });
        }
        (translated_text, result.backend_timings)
    };

    // Apply cleanup unless disabled
    let (translated_text, removed, replaced) = if disable_cleanup {
        (translated_text, 0, 0)
    } else {
        let result = crate::cleanup::cleanup_output(&translated_text);
        if result.removed > 0 || result.replaced > 0 {
            eprintln!(
                "cleanup: {} characters removed, {} characters replaced from LLM output",
                result.removed, result.replaced
            );
        }
        (result.cleaned, result.removed, result.replaced)
    };

    // A backend response that cleanup empties (invisible Unicode / control
    // characters only) is a backend failure like an empty response: error
    // instead of letting improve_formatting echo the source text back as
    // the "translation".
    if translated_text.trim().is_empty() {
        return Err(ErrorResponse {
            error: "Backend returned an empty response; please try again".to_string(),
            status: 502,
        });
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
    let final_text = improve_formatting(q, &translated_text);
    if final_text.is_empty() {
        return Err(ErrorResponse {
            error: "Backend returned an empty response; please try again".to_string(),
            status: 502,
        });
    }
    if crate::postprocess::is_content_free(&final_text) {
        return Err(ErrorResponse {
            error: "Backend response contained no translatable content; please try again"
                .to_string(),
            status: 502,
        });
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
/// chunks in parallel (bounded by `semaphore`), and join the results with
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
    semaphore: &Arc<tokio::sync::Semaphore>,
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
        return Err(PipelineError::Failed(ErrorResponse {
            error: format!(
                "text too large for this server's configuration: it would require {} translation chunks (limit {}). Please shorten the text.",
                chunks.len(),
                MAX_CHUNKS_PER_TEXT
            ),
            status: 400,
        }));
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
        // Same permit discipline as the chunked path: every backend call
        // for this request holds a semaphore permit, so `--max-parallel`
        // bounds concurrent LLM round-trips even when many texts run in
        // parallel (batch requests). No task ever holds one permit while
        // acquiring another, so this cannot deadlock.
        let _permit = semaphore.acquire().await;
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

    // Chunked translation — dispatch in parallel
    let pm_for_chunks = provider_manager.clone();
    let pb_for_chunks = pb.clone();
    let source_owned = source_code.to_string();
    let stop_for_chunks = stop.clone();
    let futures: Vec<_> = chunks
        .into_iter()
        .map(|chunk| {
            let permit = Arc::clone(semaphore);
            let pm = pm_for_chunks.clone();
            let pb = pb_for_chunks.clone();
            let source_clone = source_owned.clone();
            let stop_flag = stop_for_chunks.clone();
            async move {
                let _permit = permit.acquire().await;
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
/// not shorter than the chunk size / char limit — such a line is embedded
/// verbatim in the scaffold, so it guarantees a 400 here; rejecting it
/// early skips the assembly (and, with source=auto + --llm-detect, the
/// detection round-trip) the guaranteed-400 request would otherwise pay
/// for first. The prompt checked here is the same object the translation
/// reuses (see the loop in `translate`), so the scaffold is assembled
/// exactly once per request.
fn check_inst_trans_prompt_fits(
    prompt: &Prompt,
    chunk_size: usize,
    char_limit: usize,
) -> Result<(), ErrorResponse> {
    let assembled = prompt.user.chars().count();
    if assembled > chunk_size {
        return Err(ErrorResponse {
            error: format!(
                "instTrans mode: the assembled prompt ({assembled} characters) exceeds the chunk size ({chunk_size}). Shorten the text or turn off instTrans mode."
            ),
            status: 400,
        });
    }
    if assembled > char_limit {
        return Err(ErrorResponse {
            error: format!(
                "instTrans mode: the assembled prompt ({assembled} characters) exceeds the server's character limit ({char_limit}). Shorten the text or turn off instTrans mode."
            ),
            status: 400,
        });
    }
    Ok(())
}

/// POST /translate — full translation endpoint with optional language detection,
/// chunking, and parallel translation.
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
    check_format(format)?;

    // Effective syntax: per-request value if present, else the server-level setting.
    let syntax = body
        .syntax
        .as_deref()
        .map(check_syntax)
        .transpose()?
        .unwrap_or(args.translation_syntax);

    // --- instTrans constraint validation ---
    // Constraints are first-class request fields (not smuggled into `q`);
    // the server assembles them into the instruction scaffold (see
    // PromptBuilder::build_index_translate).
    //
    // There are two stages of instTrans length validation. The early
    // per-line reject below catches the guaranteed-400 cases (a line at
    // or over the chunk size / char limit can never produce a prompt
    // that fits — the scaffold embeds each line verbatim) BEFORE the
    // scaffold is assembled and, with source=auto + --llm-detect, before
    // any detection round-trip is paid for. `check_inst_trans_prompt_fits`
    // (in the execution loop below) remains the single authority on the
    // ASSEMBLED prompt length (field interactions, scaffold overhead) and
    // rejects the server-assembled prompt when it would exceed
    // `--chunk-size` or `--char-limit`, before any backend call. Fields
    // with no non-whitespace content are no-ops that trigger no scaffold
    // at all.
    let inst_trans = InstTransConstraints::from_wire(
        body.inst_trans_hard.clone(),
        body.inst_trans_soft.clone(),
        body.inst_trans_genre.clone(),
    );
    if inst_trans.is_some() && !syntax.is_index_translate() {
        return Err(ErrorResponse {
            error: "inst_trans_* fields require syntax=index-translate".to_string(),
            status: 400,
        });
    }
    if inst_trans.is_some() && q.is_batch() {
        return Err(ErrorResponse {
            error: "inst_trans constraints are not supported with batch q".to_string(),
            status: 400,
        });
    }
    if let Some(it) = &inst_trans {
        // Reject guaranteed-400 constraint lines at the parse boundary:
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
            return Err(ErrorResponse {
                error: format!(
                    "inst_trans mode: a constraint line ({len} characters) is not shorter than the chunk size ({}) or the character limit ({}); it can never produce a prompt that fits. Shorten the constraint or turn off instTrans mode.",
                    args.chunk_size, args.char_limit
                ),
                status: 400,
            });
        }
    }

    let tgt_lang = get_language_from_code(target).ok_or_else(|| ErrorResponse {
        error: format!("{} is not supported", target),
        status: 400,
    })?;

    let mut pb = PromptBuilder::new();
    pb.set_format(format);
    pb.set_syntax(syntax);
    pb.set_inst_trans(inst_trans.clone());
    pb.set_target_language(tgt_lang.name);
    pb.set_target_language_zh(tgt_lang.zh_name);
    pb.set_tone(body.tone.as_deref());

    // Resolve the source language per text. With `source = "auto"` each
    // text is detected independently (a batch can mix languages); with an
    // explicit source the lookup happens once.
    let mut resolved: Vec<(&String, &'static Language)> = Vec::with_capacity(q.as_slice().len());
    let mut detected_languages = Vec::with_capacity(q.as_slice().len());
    let mut detect_per_text_ms: Vec<u64> = Vec::with_capacity(q.as_slice().len());

    // Bounded fan-out for every backend call this request makes: chunks of
    // a long text, the texts of a batch `q`, and (with --llm-detect)
    // detection calls all acquire a permit, so concurrent LLM round-trips
    // never exceed `--max-parallel` regardless of batch size. No task
    // ever holds one permit while acquiring another, so the semaphore can
    // never deadlock.
    let semaphore = Arc::new(tokio::sync::Semaphore::new(args.max_parallel));

    if source == "auto" {
        // Use LLM-based detection if enabled, otherwise fall back to whatlang.
        // Detection calls run in parallel (bounded by the same semaphore —
        // with --llm-detect each call is a full backend round-trip, so a
        // serial loop would serialize 2N round-trips for an N-text batch).
        let detector = Arc::new(create_detector(&args, syntax, &provider_manager));
        let detect_futures: Vec<_> = q
            .as_slice()
            .iter()
            .map(|text| {
                let detector = Arc::clone(&detector);
                let semaphore = Arc::clone(&semaphore);
                let text = text.clone();
                async move {
                    let _permit = semaphore.acquire().await;
                    detector.detect(&text).await
                }
            })
            .collect();
        let detected_all = future::join_all(detect_futures).await;
        for (text, detected) in q.as_slice().iter().zip(detected_all) {
            detect_per_text_ms.push(detected.detect_time_ms);
            detected_languages.push(detected.clone());
            resolved.push((text, detected.language));
        }
    } else {
        let src_lang = get_language_from_code(source).ok_or_else(|| ErrorResponse {
            error: format!("{} is not supported", source),
            status: 400,
        })?;
        for text in q.as_slice() {
            resolved.push((text, src_lang));
        }
    }

    let mut translated_texts = Vec::with_capacity(q.as_slice().len());
    let mut total_cleanup_removed = 0usize;
    let mut total_cleanup_replaced = 0usize;
    let mut translate_per_text_ms: Vec<u64> = Vec::with_capacity(q.as_slice().len());
    let mut backend_timings: Vec<Option<BackendTimings>> = Vec::with_capacity(q.as_slice().len());

    // The single execution path for both auto and explicit sources: a
    // validation or behavior added here applies to both (the two branches
    // that used to duplicate the chunk/parallel/combine logic are gone).
    //
    // Texts run in parallel (bounded by the shared semaphore — every
    // backend call they make acquires a permit); results are re-joined in
    // input order, so `translatedText[i]` always corresponds to `q[i]`.
    // If any text fails, the whole request fails with the first error in
    // input order. The shared stop flag then prevents NEW backend calls
    // (in-flight ones complete), so a failing batch does not pay for
    // every remaining text.
    let stop = StopFlag::new();
    let chunk_size = args.chunk_size;
    let char_limit = args.char_limit;
    let disable_cleanup = args.disable_cleanup;
    let text_futures: Vec<_> = resolved
        .iter()
        .map(|(text, src_lang)| {
            let text = (*text).clone();
            let mut pb = pb.clone();
            pb.set_source_language(src_lang.name);
            pb.set_source_language_zh(src_lang.zh_name);
            let inst_trans = inst_trans.clone();
            let semaphore = Arc::clone(&semaphore);
            let provider_manager = Arc::clone(&provider_manager);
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
                    src_lang.internal_code,
                    tgt_lang.internal_code,
                    &pb,
                    prompt.as_ref(),
                    &provider_manager,
                    chunk_size,
                    &semaphore,
                    disable_cleanup,
                    &stop,
                )
                .await
            }
        })
        .collect();
    let results = future::join_all(text_futures).await;

    for result in results {
        let (translated, removed, replaced, timing, ms) = match result {
            Ok(v) => v,
            // A sibling text failed first; its `Failed` appears later in
            // input order and carries the request's error.
            Err(PipelineError::Stopped) => continue,
            Err(PipelineError::Failed(e)) => return Err(e),
        };
        translated_texts.push(translated);
        total_cleanup_removed += removed;
        total_cleanup_replaced += replaced;
        translate_per_text_ms.push(ms);
        backend_timings.push(timing);
    }

    let mut response =
        serde_json::json!({"translatedText": q.shaped_translated_text(translated_texts)});

    // For API compatibility with LibreTranslate.
    if body.alternatives.is_some_and(|v| v > 0) {
        response["alternatives"] = q.shaped_empty_alternatives();
    }

    if source == "auto" {
        let detected_lang_array = if q.is_batch() {
            serde_json::Value::Array(
                detected_languages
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
                "language": detected_languages[0].language.code,
                "confidence": detected_languages[0].confidence
            })
        };
        response["detectedLanguage"] = detected_lang_array;
    }

    // Add cleanup report if requested
    let mut reports = serde_json::Map::new();
    if body.enable_cleanup_reporting == Some(true) {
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
        let total_detect_ms: u64 = detect_per_text_ms.iter().sum();
        let total_translate_ms: u64 = translate_per_text_ms.iter().sum();

        let backend_timings_json: Vec<serde_json::Value> = backend_timings
            .iter()
            .map(|t| match t {
                Some(bt) => serde_json::to_value(bt).unwrap_or(serde_json::Value::Null),
                None => serde_json::Value::Null,
            })
            .collect();

        reports.insert(
            "performance".to_string(),
            serde_json::json!({
                "detect": {
                    "total_ms": total_detect_ms,
                    "per_text_ms": detect_per_text_ms
                },
                "translate": {
                    "total_ms": total_translate_ms,
                    "per_text_ms": translate_per_text_ms
                },
                "backend_timings": backend_timings_json
            }),
        );
    }

    if !reports.is_empty() {
        response["reports"] = serde_json::Value::Object(reports);
    }

    Ok(HttpResponse::Ok().json(response))
}
