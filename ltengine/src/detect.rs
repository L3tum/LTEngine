//! Language detection endpoint.

use actix_web::{HttpRequest, HttpResponse, post, web};
use std::sync::Arc;

use crate::cli::Args;
use crate::detection::detect_texts;
use crate::error_response::ErrorResponse;
use crate::request::{check_params, parse_payload};

/// POST /detect — detect language(s) of input text.
#[post("/detect")]
pub async fn detect(
    req: HttpRequest,
    payload: web::Payload,
    args: web::Data<Arc<Args>>,
    provider_manager: Option<web::Data<Arc<crate::backend::ProviderManager>>>,
) -> Result<HttpResponse, ErrorResponse> {
    let body = parse_payload(req, payload).await?;
    check_params(&body, &args, &[])?;

    let q = body.q.as_ref().expect("q was validated by check_params");

    // In BOTH server modes the provider manager is required: app.rs
    // always registers it as app data, and `detect_texts` takes it
    // unconditionally (even when whatlang would run locally, the
    // orchestration hands the manager through). A deployment without it
    // cannot serve /detect at all, so this is a server misconfiguration,
    // not a missing optional feature.
    let provider_manager = provider_manager.as_ref().ok_or_else(|| ErrorResponse {
        error: "Provider manager not available; cannot detect languages".to_string(),
        status: 500,
    })?;

    let detected = detect_texts(
        &args,
        args.translation_syntax,
        provider_manager,
        q.as_slice(),
    )
    .await;

    let results = detected
        .iter()
        .map(|d| {
            serde_json::json!({
                "language": d.language.code,
                "confidence": d.confidence
            })
        })
        .collect();

    Ok(HttpResponse::Ok().json(serde_json::Value::Array(results)))
}
