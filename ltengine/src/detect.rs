//! Language detection endpoint.

use actix_web::{HttpRequest, HttpResponse, post, web};
use std::sync::Arc;

use crate::backend::ProviderManager;
use crate::config::ServerConfig;
use crate::deadline::{deadline_error_response, run_with_deadline};
use crate::detection::detect_texts;
use crate::error_response::ErrorResponse;
use crate::request::{MISSING_Q_ERROR, check_detect_params, parse_detect_payload};
use crate::response::DetectedLanguage;

/// POST /detect — detect language(s) of input text.
///
/// The provider manager is required app data, registered unconditionally
/// by app.rs (a missing registration surfaces as actix's own extractor
/// error, not a hand-built response).
#[post("/detect")]
pub async fn detect(
    req: HttpRequest,
    payload: web::Payload,
    config: web::Data<Arc<ServerConfig>>,
    provider_manager: web::Data<Arc<ProviderManager>>,
) -> Result<HttpResponse, ErrorResponse> {
    let body = parse_detect_payload(req, payload).await?;
    check_detect_params(&body, &config)?;

    // Defensive re-check of a field `check_detect_params` already
    // validated above (unreachable in production — the wire gate
    // rejects the request first): the request path fails with the
    // SAME 400 message the validation path would produce (both sites
    // share `crate::request::MISSING_Q_ERROR`) — never with a panic.
    let q = body.q.as_ref().ok_or_else(|| ErrorResponse {
        error: MISSING_Q_ERROR.to_string(),
        status: 400,
    })?;

    // Honor `--request-deadline` exactly like the /translate pipeline
    // (see `run_translation` in translate.rs): when a deadline is set,
    // wrap the detection round-trips in ONE timeout and answer 504 on
    // expiry (`run_with_deadline` applies the timeout only when
    // `config.request_deadline > 0`). The deadline matters with
    // `--llm-detect`, where each detection is a backend round-trip that
    // serializes through the process-wide backend-call budget (a stuck
    // backend could otherwise hold this request — and its budget slots
    // — unboundedly); in default (whatlang-direct) mode detection is
    // local and instant, so the timeout only fires in pathological cases.
    let detected = match run_with_deadline(
        config.request_deadline,
        detect_texts(
            &config,
            config.translation_syntax,
            &provider_manager,
            q.as_slice(),
        ),
    )
    .await
    {
        Ok(results) => results,
        Err(_deadline_hit) => {
            tracing::warn!(
                deadline_secs = config.request_deadline,
                "detection request deadline exceeded"
            );
            return Err(deadline_error_response(
                config.request_deadline,
                "detection",
            ));
        }
    };

    // Typed items (shared wire shape with the `/translate` response's
    // `detectedLanguage` field): `detector` is present only when
    // `--llm-detect` produced the result ("llm" = the LLM's answer
    // parsed; "llm-fallback" = the LLM path failed and whatlang
    // produced the result). In default mode the field is absent,
    // keeping the wire shape unchanged.
    let items: Vec<DetectedLanguage> = detected
        .iter()
        .map(|d| DetectedLanguage {
            language: d.language.code,
            confidence: d.confidence,
            detector: d.detector,
        })
        .collect();

    Ok(HttpResponse::Ok().json(items))
}
