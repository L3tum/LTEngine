//! `OpenAiProvider` HTTP-layer tests against an in-process mock backend
//! (this layer was completely untested — the mock providers in
//! [`super::support`] never cross the wire, and it is the
//! status→`BackendError` mapping in this layer that let the "5xx is never
//! retried" bug survive: the mapping itself plus `is_retryable()` decide
//! everything).
//!
//! The mock is a real actix server on 127.0.0.1 with an ephemeral port
//! (`reqwest` needs an actual socket; `actix_web::test::init_service`
//! does not bind one). Scenario selection is by server instance (each
//! variant gets its own base URL) plus `MARK:` markers in the chat
//! request content for the chat-endpoint response shapes.

use actix_web::{App, HttpResponse, HttpServer, web};
use serde_json::Value;
use std::sync::Arc;

use crate::backend::{
    BackendError, OpenAiProvider, ProviderConfig, ProviderManager, TranslateProvider,
};
use crate::prompt::{Prompt, TranslationSyntax};

/// Which wire behavior a spawned mock backend exhibits.
#[derive(Clone, Copy)]
enum MockVariant {
    /// `/health` 200; `/v1/models` lists two models; chat echoes content
    /// or returns the `MARK:`-selected failure shape.
    Standard,
    /// `/v1/models` 404; Ollama's `/api/tags` lists one model.
    OllamaTags,
    /// `/v1/models` succeeds with an EMPTY list (fresh backend, no models
    /// pulled) — must be authoritative, not "enumeration failed".
    EmptyModelList,
    /// Both enumeration endpoints 404; `/health` 200 → reachability-only
    /// probe succeeds.
    NoEnumeration,
    /// `/health` 503 (ping failure shape).
    Unhealthy,
}

/// Spawn a mock backend on an ephemeral port; returns its base URL. The
/// server runs for the remainder of the test process (a few ephemeral
/// ports are harmless; no test needs to stop it).
fn spawn_mock_backend(variant: MockVariant) -> String {
    let app = move || {
        let mut app = App::new();
        match variant {
            MockVariant::Standard | MockVariant::EmptyModelList | MockVariant::NoEnumeration => {
                app = app
                    .route(
                        "/health",
                        web::get().to(|| async { HttpResponse::Ok().body("ok") }),
                    )
                    .route("/v1/chat/completions", web::post().to(mock_chat));
            }
            MockVariant::OllamaTags => {
                app = app
                    .route(
                        "/health",
                        web::get().to(|| async { HttpResponse::Ok().body("ok") }),
                    )
                    .route("/v1/chat/completions", web::post().to(mock_chat));
            }
            MockVariant::Unhealthy => {
                app = app.route(
                    "/health",
                    web::get().to(|| async { HttpResponse::ServiceUnavailable().finish() }),
                );
            }
        }

        match variant {
            MockVariant::Standard => {
                app = app.route(
                    "/v1/models",
                    web::get().to(|| async {
                        HttpResponse::Ok().json(serde_json::json!({
                            "data": [{"id": "mock-model"}, {"id": "other-model"}]
                        }))
                    }),
                );
            }
            MockVariant::OllamaTags => {
                app = app
                    .route(
                        "/v1/models",
                        web::get().to(|| async { HttpResponse::NotFound().finish() }),
                    )
                    .route(
                        "/api/tags",
                        web::get().to(|| async {
                            HttpResponse::Ok().json(serde_json::json!({
                                "models": [{"name": "ollama-model"}]
                            }))
                        }),
                    );
            }
            MockVariant::EmptyModelList => {
                app = app.route(
                    "/v1/models",
                    web::get()
                        .to(|| async { HttpResponse::Ok().json(serde_json::json!({"data": []})) }),
                );
            }
            MockVariant::NoEnumeration => {
                app = app
                    .route(
                        "/v1/models",
                        web::get().to(|| async { HttpResponse::NotFound().finish() }),
                    )
                    .route(
                        "/api/tags",
                        web::get().to(|| async { HttpResponse::NotFound().finish() }),
                    );
            }
            MockVariant::Unhealthy => {}
        }
        app
    };

    let server = HttpServer::new(app)
        .bind("127.0.0.1:0")
        .expect("bind mock backend");
    let addr = server.addrs()[0];
    tokio::spawn(server.run());
    format!("http://{addr}")
}

/// Chat-completions mock: responds by `MARK:` prefix in the user content,
/// echoing content otherwise.
async fn mock_chat(body: web::Json<Value>) -> HttpResponse {
    let marker = body["messages"]
        .as_array()
        .and_then(|m| m.last())
        .and_then(|m| m["content"].as_str())
        .unwrap_or("");

    if let Some(marker) = marker.strip_prefix("MARK:") {
        return match marker {
            "500" => HttpResponse::InternalServerError().finish(),
            "429" => HttpResponse::TooManyRequests().finish(),
            "401" => HttpResponse::Unauthorized().finish(),
            "404" => HttpResponse::NotFound().finish(),
            "null" => HttpResponse::Ok().json(serde_json::json!({
                "choices": [{"message": {"content": null}}]
            })),
            "garbage" => HttpResponse::Ok()
                .content_type("text/plain")
                .body("not json {"),
            "timings" => HttpResponse::Ok().json(serde_json::json!({
                "choices": [{"message": {"content": "with timings"}}],
                "timings": {"predicted_ms": 42}
            })),
            _ => HttpResponse::Ok().json(serde_json::json!({
                "choices": [{"message": {"content": marker}}]
            })),
        };
    }

    HttpResponse::Ok().json(serde_json::json!({
        "choices": [{"message": {"content": format!("echo:{marker}")}}]
    }))
}

fn prompt(user: &str) -> Prompt {
    Prompt {
        system: None,
        user: user.to_string(),
        temperature: None,
        syntax: TranslationSyntax::Default,
    }
}

/// Build a test HTTP client with the same settings as the production
/// client built by `OpenAiProviderFactory::new`: a 5-second connect
/// timeout plus the per-call timeout (`timeout_secs == 0` would mean NO
/// per-call timeout, mirroring `--backend-timeout 0`; the tests here all
/// pass a concrete timeout).
fn test_client(timeout_secs: u64) -> reqwest::Client {
    let mut builder = reqwest::Client::builder().connect_timeout(std::time::Duration::from_secs(5));
    if timeout_secs > 0 {
        builder = builder.timeout(std::time::Duration::from_secs(timeout_secs));
    }
    builder.build().expect("Failed to build test HTTP client")
}

/// The status→`BackendError` mapping and its retryability (every
/// non-2xx became `Http(status)` and the old `is_retryable()` treated
/// that as permanent — a 500 failed after ONE backend hit and dropped
/// the provider).
#[tokio::test]
async fn test_openai_translate_status_mapping_and_retryability() {
    let url = spawn_mock_backend(MockVariant::Standard);
    let provider = OpenAiProvider::new(&url, "mock-model", None, test_client(30));

    let r = provider.translate(&prompt("MARK:500")).await;
    let err = match r {
        Ok(_) => panic!("expected Http(500)"),
        Err(e) => e,
    };
    assert!(matches!(err, BackendError::Http(500)));
    assert!(err.is_retryable(), "5xx must be retryable");

    let err = provider
        .translate(&prompt("MARK:429"))
        .await
        .expect_err("429");
    assert!(matches!(err, BackendError::Http(429)));
    assert!(err.is_retryable(), "429 must be retryable");

    let err = provider
        .translate(&prompt("MARK:401"))
        .await
        .expect_err("401");
    assert!(matches!(err, BackendError::Http(401)));
    assert!(!err.is_retryable(), "401 is permanent (auth)");

    let err = provider
        .translate(&prompt("MARK:404"))
        .await
        .expect_err("404");
    assert!(matches!(err, BackendError::Http(404)));
    assert!(!err.is_retryable(), "404 is permanent (routing)");
}

/// Success path: the response content is returned with backend timings
/// captured from the `timings` field (llama.cpp-style).
#[tokio::test]
async fn test_openai_translate_success_with_timings() {
    let url = spawn_mock_backend(MockVariant::Standard);
    let provider = OpenAiProvider::new(&url, "mock-model", None, test_client(30));

    let plain = provider.translate(&prompt("hello")).await.unwrap();
    assert_eq!(plain.text, "echo:hello");
    assert!(plain.backend_timings.is_none());

    let timed = provider.translate(&prompt("MARK:timings")).await.unwrap();
    assert_eq!(timed.text, "with timings");
    assert!(timed.backend_timings.is_some());
}

/// 200 with `content: null` (a degenerate model output) is `Other`, NOT
/// a status error — and NOT retryable: a backend persistently emitting
/// this shape will not recover by retrying.
#[tokio::test]
async fn test_openai_translate_null_content_is_other() {
    let url = spawn_mock_backend(MockVariant::Standard);
    let provider = OpenAiProvider::new(&url, "mock-model", None, test_client(30));

    let err = provider
        .translate(&prompt("MARK:null"))
        .await
        .expect_err("null content");
    assert!(matches!(err, BackendError::Other(_)));
    assert!(!err.is_retryable());
}

/// 200 with a non-JSON body is `Other` (JSON parse failure), not a
/// status error.
#[tokio::test]
async fn test_openai_translate_garbage_body_is_other() {
    let url = spawn_mock_backend(MockVariant::Standard);
    let provider = OpenAiProvider::new(&url, "mock-model", None, test_client(30));

    let err = provider
        .translate(&prompt("MARK:garbage"))
        .await
        .expect_err("garbage body");
    assert!(matches!(err, BackendError::Other(_)));
    assert!(!err.is_retryable());
}

/// Transport-level failure (connection refused on a closed port) is
/// `Retryable` — "backend not up yet" is exactly what creation is meant
/// to wait out.
#[tokio::test]
async fn test_openai_translate_transport_failure_is_retryable() {
    // Nothing listens on this port (ephemeral range, not spawned).
    let provider = OpenAiProvider::new("127.0.0.1:1", "m", None, test_client(5));
    let err = provider
        .translate(&prompt("anything"))
        .await
        .expect_err("connection refused");
    assert!(matches!(err, BackendError::Retryable(_)));
    assert!(err.is_retryable());
}

/// `ping_backend`: `/health` 200 → Ok.
#[tokio::test]
async fn test_ping_backend_healthy() {
    let url = spawn_mock_backend(MockVariant::Standard);
    let provider = OpenAiProvider::new(&url, "mock-model", None, test_client(30));
    provider.ping_backend().await.unwrap();
}

/// `ping_backend`: non-2xx /health → `Retryable` (missing /health or a
/// refusal is the "backend not up yet" state).
#[tokio::test]
async fn test_ping_backend_unhealthy_is_retryable() {
    let url = spawn_mock_backend(MockVariant::Unhealthy);
    let provider = OpenAiProvider::new(&url, "mock-model", None, test_client(30));
    let err = provider.ping_backend().await.expect_err("503");
    assert!(matches!(err, BackendError::Retryable(_)));
    assert!(err.is_retryable());
}

/// `check_model_availability` stage 1: `/v1/models` with a `data` list is
/// authoritative — including an EMPTY list (a fresh backend with no
/// models pulled announces itself that way; the pre-fix fall-through to
/// `/health` made the empty list mean "assume available" and the missing
/// model was only discovered at chat time as a generic 404 +
/// drop/recreate loop).
#[tokio::test]
async fn test_check_model_availability_openai_list_and_empty_list() {
    let url = spawn_mock_backend(MockVariant::Standard);
    let provider = OpenAiProvider::new(&url, "mock-model", None, test_client(30));
    let listing = provider.check_model_availability().await;
    match listing {
        crate::backend::openai::ModelListing::Models(list) => {
            assert_eq!(list, vec!["mock-model", "other-model"]);
        }
        other => panic!("expected Models, got {other:?}"),
    }

    let url = spawn_mock_backend(MockVariant::EmptyModelList);
    let provider = OpenAiProvider::new(&url, "mock-model", None, test_client(30));
    let listing = provider.check_model_availability().await;
    match listing {
        crate::backend::openai::ModelListing::Models(list) => {
            assert!(list.is_empty(), "empty list must be authoritative");
        }
        other => panic!("expected empty Models, got {other:?}"),
    }
}

/// Stage 2: `/v1/models` 404 → Ollama's `/api/tags`.
#[tokio::test]
async fn test_check_model_availability_ollama_tags_fallback() {
    let url = spawn_mock_backend(MockVariant::OllamaTags);
    let provider = OpenAiProvider::new(&url, "ollama-model", None, test_client(30));
    let listing = provider.check_model_availability().await;
    match listing {
        crate::backend::openai::ModelListing::Models(list) => {
            assert_eq!(list, vec!["ollama-model"]);
        }
        other => panic!("expected Models via /api/tags, got {other:?}"),
    }
}

/// Stage 3: both enumeration endpoints absent but `/health` answers →
/// `Reachable` (availability unknown, assume available).
#[tokio::test]
async fn test_check_model_availability_reachable_only() {
    let url = spawn_mock_backend(MockVariant::NoEnumeration);
    let provider = OpenAiProvider::new(&url, "mystery-model", None, test_client(30));
    let listing = provider.check_model_availability().await;
    assert!(
        matches!(listing, crate::backend::openai::ModelListing::Reachable),
        "expected Reachable, got {listing:?}"
    );
}

/// Every probe fails at the transport level → `Unreachable`.
#[tokio::test]
async fn test_check_model_availability_unreachable() {
    let provider = OpenAiProvider::new("127.0.0.1:1", "m", None, test_client(5));
    let listing = provider.check_model_availability().await;
    assert!(
        matches!(listing, crate::backend::openai::ModelListing::Unreachable),
        "expected Unreachable, got {listing:?}"
    );
}

/// ProviderManager lifecycle: a manager with no provider
/// yet creates one on first `translate` — `create_with_retry` runs the
/// model-availability check against the real wire path, finds the model in
/// the `/v1/models` list, and the subsequent translation succeeds.
#[tokio::test]
async fn test_provider_manager_creates_provider_on_first_translate() {
    let url = spawn_mock_backend(MockVariant::Standard);
    let host = url.trim_start_matches("http://");
    let config = ProviderConfig {
        max_attempts: 3,
        base_delay_ms: 1,
        ..Default::default()
    };
    let manager = ProviderManager::new(host, "mock-model", None, config);

    let result = manager.translate(&prompt("hello")).await;
    assert!(result.is_ok(), "expected creation + translation to succeed");
    assert_eq!(result.unwrap().text, "echo:hello");

    // The provider survives: the second call translates without
    // re-creation (no enumeration round-trip in the success path).
    let second = manager.translate(&prompt("again")).await.unwrap();
    assert_eq!(second.text, "echo:again");
}

/// ProviderManager lifecycle: model not on the backend's list →
/// `create_with_retry` returns `ModelNotFound` (NOT retried — the list is
/// authoritative) and the client gets the 404-classified error.
#[tokio::test]
async fn test_provider_manager_model_not_found_not_retried() {
    let url = spawn_mock_backend(MockVariant::Standard);
    let host = url.trim_start_matches("http://");
    let config = ProviderConfig {
        max_attempts: 3,
        base_delay_ms: 1,
        ..Default::default()
    };
    let manager = ProviderManager::new(host, "missing-model", None, config);

    let err = manager
        .translate(&prompt("x"))
        .await
        .expect_err("ModelNotFound");
    assert!(matches!(err, BackendError::ModelNotFound(_)));
    assert!(!err.is_retryable());
}

/// ProviderManager lifecycle: backend fully down → `create_with_retry`
/// exhausts attempts with typed `Retryable` (the client-facing
/// "Backend temporarily unavailable" / 503 mode), not a bare string or a
/// fake HTTP error.
#[tokio::test]
async fn test_provider_manager_dead_backend_reports_retryable() {
    let config = ProviderConfig {
        max_attempts: 2,
        base_delay_ms: 1,
        ..Default::default()
    };
    let manager = ProviderManager::new("127.0.0.1:1", "m", None, config);
    let err = manager
        .translate(&prompt("x"))
        .await
        .expect_err("dead backend");
    assert!(matches!(err, BackendError::Retryable(_)));
    assert!(err.is_retryable());
}

/// ProviderManager thundering-herd guard: two
/// simultaneous first-time `translate` calls against a dead backend must
/// both fail cleanly with the same typed `Retryable` — no deadlock on
/// the creation guard, no corrupted provider slot, and neither call
/// masquerades as a backend HTTP error.
#[tokio::test]
async fn test_provider_manager_thundering_herd_both_fail_cleanly() {
    let config = ProviderConfig {
        max_attempts: 2,
        base_delay_ms: 1,
        ..Default::default()
    };
    let manager = Arc::new(ProviderManager::new("127.0.0.1:1", "m", None, config));
    let m1 = manager.clone();
    let m2 = manager.clone();

    let f1 = tokio::spawn(async move { m1.translate(&prompt("x")).await });
    let f2 = tokio::spawn(async move { m2.translate(&prompt("y")).await });

    let e1 = f1.await.unwrap().expect_err("dead backend");
    let e2 = f2.await.unwrap().expect_err("dead backend");
    assert!(matches!(e1, BackendError::Retryable(_)));
    assert!(matches!(e2, BackendError::Retryable(_)));
}
