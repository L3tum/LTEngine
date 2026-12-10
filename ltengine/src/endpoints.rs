//! Miscellaneous endpoints: health, languages, settings, stubs.

use actix_web::{HttpResponse, Responder, get, post, web};
use std::sync::{Arc, LazyLock};

use crate::backend::ProviderManager;
use crate::config::ServerConfig;
use crate::error_response::ErrorResponse;
use crate::languages::LANGUAGES;

/// GET /health — service health check.
#[get("/health")]
pub async fn health() -> impl Responder {
    HttpResponse::Ok().json(serde_json::json!({
        "status": "ok",
        "service": "ltengine",
        "version": env!("CARGO_PKG_VERSION")
    }))
}

/// GET /health/backend — backend connectivity check.
///
/// HTTP statuses stay LibreTranslate-compatible (200 = reachable, 503
/// = problem), but the body distinguishes the two 503 states so an
/// operator can tell them apart: an EMPTY provider slot (provider not
/// yet initialized — still warming up, or dropped pending recreation)
/// answers "Backend not yet initialized", while an occupied slot whose
/// probe failed (a dead backend) answers "Backend is not reachable".
///
/// The probe is OBSERVATION-ONLY: polling this endpoint never mutates
/// the provider slot (it can neither drop nor create a provider), so
/// external health checkers may poll it as often as they like without
/// side effects. Provider drops on permanent failures happen on the
/// translate path only.
///
/// The probe itself goes through [`ProviderManager::health_probe`] —
/// single-flight + last-result cached (see that method's docs): this
/// endpoint is what external health checkers poll on a timer, and
/// without the single-flight + cache, N pollers against a degraded
/// backend would pile up N concurrent multi-minute probes.
#[get("/health/backend")]
pub async fn backend_health(provider_manager: web::Data<Arc<ProviderManager>>) -> impl Responder {
    // Snapshot the slot state BEFORE probing: the snapshot labels the
    // state that PRODUCED the probe outcome. The probe is observation-
    // only (it never mutates the slot), so a post-probe read would give
    // the same answer when nothing else runs concurrently — but a
    // concurrent translate-path provider drop between the probe and a
    // post-probe read would mislabel a "not yet initialized" outcome as
    // "not reachable".
    let initialized = provider_manager.is_initialized().await;

    let result = provider_manager.health_probe().await;

    match result {
        Ok(_) => HttpResponse::Ok().json(serde_json::json!({
            "status": "ok",
            "backend": "Backend is reachable"
        })),
        Err(e) => {
            // The error includes the backend URL — keep it in the server
            // log, not in the API response.
            tracing::warn!(error = %e, "backend health check failed");
            // The pre-ping slot snapshot selects the body message (both
            // states stay HTTP 503 — LibreTranslate-compatible
            // consumers key off the status code, not the body):
            // occupied slot = a live provider whose connectivity probe
            // just failed; empty slot = the provider has not
            // (re)created yet.
            let backend_message = if initialized {
                "Backend is not reachable"
            } else {
                "Backend not yet initialized"
            };
            HttpResponse::ServiceUnavailable().json(serde_json::json!({
                "status": "error",
                "backend": backend_message
            }))
        }
    }
}

/// POST /translate_file — not implemented.
#[post("/translate_file")]
pub async fn translate_file() -> Result<HttpResponse, ErrorResponse> {
    Err(ErrorResponse {
        error: "Not implemented".to_string(),
        status: 501,
    })
}

/// POST /suggest — not implemented.
#[post("/suggest")]
pub async fn suggest() -> Result<HttpResponse, ErrorResponse> {
    Err(ErrorResponse {
        error: "Not implemented".to_string(),
        status: 501,
    })
}

/// GET /languages — list all supported languages.
///
/// Every entry embeds `targets` = the FULL set of all wire codes (each
/// of the ~50 entries carries all ~50 codes). This denormalization is
/// deliberate: it is the LibreTranslate `/languages` wire shape — the
/// LibreTranslate-derived frontend (app.js) reads `lang.targets` per
/// entry to build its target-language list and to validate language
/// swaps, and other LibreTranslate-compatible clients do the same. It
/// is the full set for every language, so client-side filtering on it
/// is vacuous; shrinking it would be a wire-breaking change.
///
/// The language table is static for the process lifetime, so the JSON
/// body is serialized ONCE (previously every request re-serialized the
/// same 50-language array).
#[get("/languages")]
pub async fn get_languages() -> impl Responder {
    static LANGUAGES_JSON: LazyLock<String> =
        LazyLock::new(|| serde_json::to_string(&*LANGUAGES).expect("LANGUAGES is serializable"));
    HttpResponse::Ok()
        .content_type("application/json")
        .body(LANGUAGES_JSON.as_str())
}

/// Translation-request debounce delay (ms) exposed to the frontend as
/// the `frontendTimeout` settings field: app.js waits this long after
/// the last input event before firing /translate (3x for instTrans
/// constraint-panel events). It is a request-trigger delay, not an
/// HTTP fetch timeout.
const FRONTEND_DEBOUNCE_MS: u64 = 1000;

/// GET /frontend/settings — frontend configuration.
///
/// `apiKeys` reports whether this server has API-key authentication
/// configured (`--api-key` non-empty): a LibreTranslate-derived frontend
/// uses it to show/hide its API-key input. `keyRequired` carries the same
/// value with the endpoint's "you must send an `api_key` field" semantics.
#[get("/frontend/settings")]
pub async fn get_frontend_settings(config: web::Data<Arc<ServerConfig>>) -> impl Responder {
    HttpResponse::Ok().json(serde_json::json!({
        "apiKeys": !config.api_key.is_empty(),
        "charLimit": config.char_limit,
        "chunkSize": config.chunk_size,
        "frontendTimeout": FRONTEND_DEBOUNCE_MS,
        "keyRequired": !config.api_key.is_empty(),
        "language": {
            "source": {
                "code": "auto",
                "name": "Auto Detect"
            },
            "target": {
                "code": "en",
                "name": "English"
            }
        },
        "tone": ["neutral", "formal", "informal"],
        "translationSyntax": config.translation_syntax.to_string()
    }))
}
