//! Language detection endpoint.

use actix_web::{HttpRequest, HttpResponse, post, web};
use futures::future;
use std::sync::Arc;

use crate::cli::Args;
use crate::detection::create_detector;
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

    let detector: Box<dyn crate::detection::LanguageDetector> = if args.llm_detect {
        if let Some(pm) = provider_manager {
            create_detector(&args, args.translation_syntax, &pm)
        } else {
            return Err(ErrorResponse {
                error: "Provider manager not available; cannot use LLM detection".to_string(),
                status: 500,
            });
        }
    } else {
        Box::new(crate::detection::WhatlangDetector)
    };
    let detector = Arc::new(detector);

    // Texts run in parallel (bounded by the same semaphore discipline as
    // /translate — with --llm-detect each call is a full backend
    // round-trip, so a serial loop would serialize N round-trips for an
    // N-text batch). join_all preserves input order, so `result[i]`
    // corresponds to `q[i]`.
    let semaphore = Arc::new(tokio::sync::Semaphore::new(args.max_parallel));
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
    let detected = future::join_all(detect_futures).await;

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
