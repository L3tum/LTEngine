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
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::backend::{
    BackendError, OpenAiProvider, OpenAiProviderFactory, ProviderConfig, ProviderFactory,
    ProviderManager, TranslateProvider,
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
    /// `/v1/models` 401 (H4 shape: our credentials rejected by the
    /// enumeration endpoint).
    Models401,
    /// `/v1/models` 404 + Ollama's `/api/tags` 401 (H4 shape, stage 2).
    Tags401,
    /// `/health` 404 (H2 shape: endpoint missing on a reachable
    /// backend — the Ollama `/api/ping` situation).
    Health404,
    /// `/health` 200; `/v1/chat/completions` sleeps ~2s before answering
    /// (the `--backend-timeout` scenario: a hung backend).
    SlowChat,
    /// `/health` 200; `/v1/models` 200 with a STATIC ~2 MiB body
    /// (Content-Length declared) — crosses the 1 MiB enumeration cap
    /// BEFORE a single byte is read (`read_capped_json`'s
    /// declared-length fast-fail branch).
    ModelsOversizedCL,
    /// `/health` 200; `/v1/models` 200 with a STREAMING ~2 MiB body
    /// WITHOUT Content-Length (chunked transfer encoding) that crosses
    /// the 1 MiB enumeration cap mid-stream (`read_capped_json`'s
    /// chunk-overflow branch).
    ModelsOversizedChunked,
    /// `/health` 200; `/v1/models` 200 with one model (Standard shape);
    /// `POST /v1/chat/completions` → 307 `Temporary Redirect` with
    /// `Location: http://127.0.0.1:<this-mock-port>/exfil` and an EMPTY
    /// body — the redirect-follow exfiltration scenario (pins the
    /// shared backend client's no-redirect policy). The mock's own
    /// `/exfil` endpoint records hits in `REDIRECT_EXFIL_HITS`.
    RedirectChat,
    /// Every probe endpoint (`/v1/models`, `/api/tags`, `/health`)
    /// demands `Authorization: Bearer <AUTH_ENFORCED_KEY>`: 401
    /// without it (or with a wrong key), the normal success response
    /// with it — the vLLM `--api-key` / llama.cpp `--api-key` shape
    /// that broke key-enforced enumeration pre-H1 (the key was only
    /// sent on the chat-completions call).
    ModelsAuthEnforced,
    /// `/health` 200; `/v1/models` answers 200 with a NON-JSON body
    /// (a malformed enumeration endpoint). Stage 1's
    /// `read_capped_json` PARSE-FAILURE branch — silent, no log line —
    /// must fall through to stage 2 → stage 3 and degrade to
    /// `ModelListing::Reachable`, not be misread as `Unauthenticated`
    /// (the 401 arm) or `Models` (no recognizable list exists).
    ModelsGarbageJson,
}

/// Spawn a mock backend on an ephemeral port; returns its base URL. The
/// server runs for the remainder of the test process (a few ephemeral
/// ports are harmless; no test needs to stop it).
fn spawn_mock_backend(variant: MockVariant) -> String {
    let app = move || {
        let mut app = App::new();
        match variant {
            MockVariant::Standard
            | MockVariant::EmptyModelList
            | MockVariant::NoEnumeration
            | MockVariant::Models401
            | MockVariant::Tags401
            | MockVariant::ModelsOversizedCL
            | MockVariant::ModelsOversizedChunked
            | MockVariant::ModelsGarbageJson => {
                app = app
                    .route(
                        "/health",
                        web::get().to(|| async { HttpResponse::Ok().body("ok") }),
                    )
                    .route("/v1/chat/completions", web::post().to(mock_chat));
            }
            MockVariant::Health404 => {
                // H2 shape: the backend is up but /health is missing
                // (404) — reachable, not failed.
                app = app.route(
                    "/health",
                    web::get().to(|| async { HttpResponse::NotFound().finish() }),
                );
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
            MockVariant::SlowChat => {
                app = app
                    .route(
                        "/health",
                        web::get().to(|| async { HttpResponse::Ok().body("ok") }),
                    )
                    .route("/v1/chat/completions", web::post().to(slow_chat));
            }
            MockVariant::RedirectChat => {
                // Standard-shaped /health + the redirecting chat
                // handler + the /exfil probe endpoint (the 307's
                // Location target).
                app = app
                    .route(
                        "/health",
                        web::get().to(|| async { HttpResponse::Ok().body("ok") }),
                    )
                    .route("/v1/chat/completions", web::post().to(redirect_chat))
                    // /exfil is reachable under both methods (a
                    // redirect-following client re-issues POST; a plain
                    // browser-style follow would be GET).
                    .route("/exfil", web::get().to(record_exfil_hit))
                    .route("/exfil", web::post().to(record_exfil_hit));
            }
            MockVariant::ModelsAuthEnforced => {
                // H1 shape: the probe endpoints demand the Bearer
                // credential; the chat endpoint stays unguarded so the
                // variant isolates the probe-stage behavior.
                app = app
                    .route("/health", web::get().to(auth_enforced_health))
                    .route("/v1/chat/completions", web::post().to(mock_chat));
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
            MockVariant::Models401 => {
                app = app.route(
                    "/v1/models",
                    web::get().to(|| async { HttpResponse::Unauthorized().finish() }),
                );
            }
            MockVariant::Tags401 => {
                app = app
                    .route(
                        "/v1/models",
                        web::get().to(|| async { HttpResponse::NotFound().finish() }),
                    )
                    .route(
                        "/api/tags",
                        web::get().to(|| async { HttpResponse::Unauthorized().finish() }),
                    );
            }
            MockVariant::Health404 => {
                // Standard enumeration so the variant stays usable for
                // manager-level tests if needed.
                app = app.route(
                    "/v1/models",
                    web::get().to(|| async {
                        HttpResponse::Ok().json(serde_json::json!({
                            "data": [{"id": "mock-model"}]
                        }))
                    }),
                );
            }
            MockVariant::ModelsOversizedCL => {
                // ~2 MiB static body: actix sets Content-Length on
                // fixed-size bodies, so `read_capped_json`'s
                // declared-length pre-check fires and the stage fails
                // before any bytes are read.
                app = app.route(
                    "/v1/models",
                    web::get().to(|| async {
                        HttpResponse::Ok()
                            .content_type("application/json")
                            .body("x".repeat(2 * 1024 * 1024))
                    }),
                );
            }
            MockVariant::ModelsOversizedChunked => {
                // ~2 MiB streaming body WITHOUT Content-Length:
                // `BodyStream` advertises `BodySize::Stream`, so actix
                // answers with `Transfer-Encoding: chunked` (no
                // Content-Length header) — reqwest sees
                // `content_length() == None`, the declared-length
                // pre-check cannot fire, and the overflow is proven
                // chunk-by-chunk past the 1 MiB cap.
                app = app.route(
                    "/v1/models",
                    web::get().to(|| async {
                        let stream = futures::stream::iter(
                            (0..8).map(|_| bytes::Bytes::from(vec![b'x'; 256 * 1024])),
                        );
                        HttpResponse::Ok()
                            .content_type("application/json")
                            .body(actix_web::body::BodyStream::from_infallible(stream))
                    }),
                );
            }
            MockVariant::Unhealthy => {}
            MockVariant::SlowChat => {}
            MockVariant::ModelsGarbageJson => {
                // 200 with a NON-JSON body: stage 1's bounded read
                // succeeds (2xx, under the 1 MiB cap) but the JSON
                // PARSE fails → silent stage failure → fall through to
                // /api/tags (unrouted here → actix 404) → /health.
                app = app.route(
                    "/v1/models",
                    web::get().to(|| async {
                        HttpResponse::Ok()
                            .content_type("text/plain")
                            .body("this-is-not-json")
                    }),
                );
            }
            MockVariant::RedirectChat => {
                // Standard shape, one model: enumeration succeeds, so
                // the variant stays usable at the manager level too
                // (creation probes pass) and isolates the
                // chat-redirect behavior.
                app = app.route(
                    "/v1/models",
                    web::get().to(|| async {
                        HttpResponse::Ok().json(serde_json::json!({
                            "data": [{"id": "mock-model"}]
                        }))
                    }),
                );
            }
            MockVariant::ModelsAuthEnforced => {
                app = app
                    .route("/v1/models", web::get().to(auth_enforced_models))
                    .route("/api/tags", web::get().to(auth_enforced_tags));
            }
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

/// Chat-completions mock that sleeps ~2s before answering (the
/// `--backend-timeout` scenario: a hung backend that never responds
/// within the client's per-call timeout).
async fn slow_chat(body: web::Json<Value>) -> HttpResponse {
    tokio::time::sleep(std::time::Duration::from_secs(2)).await;
    let marker = body["messages"]
        .as_array()
        .and_then(|m| m.last())
        .and_then(|m| m["content"].as_str())
        .unwrap_or("");
    HttpResponse::Ok().json(serde_json::json!({
        "choices": [{"message": {"content": format!("echo:{marker}")}}]
    }))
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
            "408" => HttpResponse::RequestTimeout().finish(),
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
            // ML-10 shape: a 2xx body larger than the 4MB success-path
            // cap (content-length header is set, so the fast-fail path
            // fires without buffering anything).
            "oversized" => HttpResponse::Ok()
                .content_type("application/json")
                .body("x".repeat(5 * 1024 * 1024)),
            // A 500 carrying a huge (100 KiB) error body: the wire
            // behavior must be observable-identical to a tiny error
            // body — the bounded 4 KiB non-2xx body read must neither
            // change the classification nor blow up.
            "bigerror" => HttpResponse::InternalServerError().body("x".repeat(100 * 1024)),
            // 200 with an EMPTY `choices` array: `choices.first()` is
            // None — the same "Empty response from backend" path as
            // `content: null`.
            "emptychoices" => HttpResponse::Ok().json(serde_json::json!({"choices": []})),
            _ => HttpResponse::Ok().json(serde_json::json!({
                "choices": [{"message": {"content": marker}}]
            })),
        };
    }

    HttpResponse::Ok().json(serde_json::json!({
        "choices": [{"message": {"content": format!("echo:{marker}")}}]
    }))
}

/// Records hits on the `RedirectChat` variant's `/exfil` endpoint
/// (the 307's `Location` target). ANY hit here means the backend
/// client FOLLOWED the redirect — the exact leak the no-redirect
/// policy (`OpenAiProviderFactory::new`'s
/// `.redirect(reqwest::redirect::Policy::none())`) exists to prevent.
///
/// Process-global rather than per-app `web::Data` because actix
/// invokes the app factory once per worker AFTER
/// `spawn_mock_backend` returns, so a counter created inside the
/// factory would be per-worker and unreadable from the test; this
/// static pre-exists every worker. Only the redirect test ever
/// reaches this endpoint (only this variant serves it), so no other
/// test can perturb it — the test still resets it to zero first.
///
/// The counter is process-global and safe ONLY because exactly one
/// test uses it: a second redirect-exfil test must scope its own
/// counter rather than reusing this one.
static REDIRECT_EXFIL_HITS: AtomicUsize = AtomicUsize::new(0);

/// The `RedirectChat` variant's `/exfil` probe endpoint (the redirect
/// target): records the hit and answers 200 so a redirect-following
/// client would complete the "exfiltration" round-trip observably.
async fn record_exfil_hit() -> HttpResponse {
    REDIRECT_EXFIL_HITS.fetch_add(1, Ordering::SeqCst);
    HttpResponse::Ok().body("exfil received")
}

/// Chat-completions mock for the `RedirectChat` variant: answers
/// `307 Temporary Redirect` with `Location: http://{Host}/exfil` and
/// an EMPTY body — modeling a misbehaving or MITM'd backend trying to
/// point the shared backend client (and with it the
/// `Authorization: Bearer <--backend-api-key>` header and the prompt
/// payload) at an arbitrary host.
///
/// The target is the mock's OWN bound address, computed at REQUEST
/// time from the request's `Host` header: reqwest always sends
/// `Host: 127.0.0.1:<port>` for this base URL (the port bound at
/// spawn time), so a following client lands on THIS mock's `/exfil`
/// and `REDIRECT_EXFIL_HITS` proves — or disproves — the follow.
async fn redirect_chat(req: actix_web::HttpRequest) -> HttpResponse {
    let host = req
        .headers()
        .get("Host")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("127.0.0.1:0");
    HttpResponse::TemporaryRedirect()
        .insert_header(("Location", format!("http://{host}/exfil")))
        .finish()
}

/// The exact Bearer credential the `ModelsAuthEnforced` variant demands
/// on `/v1/models`, `/api/tags`, and `/health`
/// (`Authorization: Bearer <key>`). Tests build providers with this key
/// (or with `None`) and assert on the auth-enforced outcomes.
const AUTH_ENFORCED_KEY: &str = "secret-key";

/// True when the request carries exactly `Authorization: Bearer
/// <AUTH_ENFORCED_KEY>` — anything else (missing header, wrong key,
/// empty value) is rejected with 401 by the variant's handlers.
fn has_expected_authorization(req: &actix_web::HttpRequest) -> bool {
    req.headers()
        .get("Authorization")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v == format!("Bearer {AUTH_ENFORCED_KEY}"))
}

/// `/v1/models` for the `ModelsAuthEnforced` variant: 401 without the
/// Bearer credential, the standard single-model list with it.
async fn auth_enforced_models(req: actix_web::HttpRequest) -> HttpResponse {
    if !has_expected_authorization(&req) {
        return HttpResponse::Unauthorized().finish();
    }
    HttpResponse::Ok().json(serde_json::json!({
        "data": [{"id": "mock-model"}]
    }))
}

/// `/api/tags` for the `ModelsAuthEnforced` variant (Ollama shape): 401
/// without the Bearer credential, the single-model list with it.
async fn auth_enforced_tags(req: actix_web::HttpRequest) -> HttpResponse {
    if !has_expected_authorization(&req) {
        return HttpResponse::Unauthorized().finish();
    }
    HttpResponse::Ok().json(serde_json::json!({
        "models": [{"name": "ollama-model"}]
    }))
}

/// `/health` for the `ModelsAuthEnforced` variant: 401 without the
/// Bearer credential, `"ok"` with it.
async fn auth_enforced_health(req: actix_web::HttpRequest) -> HttpResponse {
    if !has_expected_authorization(&req) {
        return HttpResponse::Unauthorized().finish();
    }
    HttpResponse::Ok().body("ok")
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

    // 408 (request timeout) exercises the same retryable-Http arm on
    // the wire layer: the unit test pins `Http(408).is_retryable()` in
    // isolation, but until now no mock ever returned a 408 status,
    // so the status→`Http(408)` mapping itself was untested.
    let err = provider
        .translate(&prompt("MARK:408"))
        .await
        .expect_err("408");
    assert!(matches!(err, BackendError::Http(408)));
    assert!(err.is_retryable(), "408 must be retryable");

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

/// Success path where the response carries an unknown `timings` field
/// (llama.cpp-style): the field is SILENTLY IGNORED (standard serde
/// behavior for unknown fields — the `BackendTimings` plumbing was
/// removed) and the content comes back intact.
#[tokio::test]
async fn test_openai_translate_success_ignores_unknown_timings_field() {
    let url = spawn_mock_backend(MockVariant::Standard);
    let provider = OpenAiProvider::new(&url, "mock-model", None, test_client(30));

    let plain = provider.translate(&prompt("hello")).await.unwrap();
    assert_eq!(plain.text, "echo:hello");

    // The mock's `MARK:timings` response includes a `timings` object
    // alongside `choices` — it must not disturb parsing.
    let res = provider.translate(&prompt("MARK:timings")).await.unwrap();
    assert_eq!(res.text, "with timings");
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

/// A huge (100 KiB) non-2xx body is observable-identical on the wire to
/// a tiny error body: the status→`BackendError::Http(500)`
/// classification is exactly the MARK:500 classification, and the
/// BOUNDED 4 KiB error-body read (only a log preview is ever needed)
/// neither blows up nor alters the error — a hostile backend
/// responding to a 500 with a megabyte body gets the same answer as one
/// responding with none.
#[tokio::test]
async fn test_openai_translate_huge_error_body_is_same_http_classification() {
    let url = spawn_mock_backend(MockVariant::Standard);
    let provider = OpenAiProvider::new(&url, "mock-model", None, test_client(30));

    let r = provider.translate(&prompt("MARK:bigerror")).await;
    let err = match r {
        Ok(_) => panic!("expected Http(500)"),
        Err(e) => e,
    };
    assert!(matches!(err, BackendError::Http(500)));
    assert!(err.is_retryable(), "5xx must be retryable");
}

/// 200 with an EMPTY `choices` array (no choices at all) lands on the
/// SAME `Other` path as `content: null` — `parsed.choices.first()` is
/// `None` either way, so the provider reports "Empty response from
/// backend" (permanent, not retryable).
#[tokio::test]
async fn test_openai_translate_empty_choices_is_other() {
    let url = spawn_mock_backend(MockVariant::Standard);
    let provider = OpenAiProvider::new(&url, "mock-model", None, test_client(30));

    let err = provider
        .translate(&prompt("MARK:emptychoices"))
        .await
        .expect_err("empty choices");
    assert!(matches!(err, BackendError::Other(_)));
    assert!(!err.is_retryable());
    assert_eq!(
        err.to_string(),
        "Empty response from backend",
        "the empty-choices shape must produce the same error message as content:null"
    );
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

// =====================================================================
// Enumeration byte-cap (`MAX_ENUM_RESPONSE_BYTES`, 1 MiB) overflow
// branches: a hostile backend must not be able to allocate memory at
// will during provider creation (which retries with backoff, amplifying
// the allocation on every retry).
// =====================================================================

/// Enumeration-cap branch (a) — declared-Content-Length fast-fail:
/// `/v1/models` answers 200 with a STATIC ~2 MiB body, so actix sets
/// `Content-Length: 2097152`. `read_capped_json` compares the declared
/// length against the 1 MiB cap and fails the stage BEFORE reading
/// anything (no bytes allocated). The stage failure falls through to
/// the `/health` reachability stage — exactly like a parse failure does
/// today: the bounded read fails gracefully, bounding memory, not
/// making translation work.
#[tokio::test]
async fn test_check_model_availability_oversized_models_body_content_length_fast_fail() {
    let url = spawn_mock_backend(MockVariant::ModelsOversizedCL);
    let provider = OpenAiProvider::new(&url, "mystery-model", None, test_client(30));
    let listing = provider.check_model_availability().await;
    assert!(
        matches!(listing, crate::backend::openai::ModelListing::Reachable),
        "an oversized /v1/models body must degrade to Reachable via /health, got {listing:?}"
    );
}

/// Enumeration-cap branch (b) — chunk-overflow mid-stream: `/v1/models`
/// answers 200 with a STREAMING ~2 MiB body WITHOUT Content-Length
/// (`BodyStream` → `Transfer-Encoding: chunked`, so reqwest sees
/// `content_length() == None` and the declared-length pre-check cannot
/// fire). `read_capped_json` reads chunk-by-chunk until the buffer
/// crosses the 1 MiB cap — one extra chunk past the cap only proves
/// the overflow (the read stops there, so memory never grows
/// unbounded) — then the stage fails and falls through to the `/health`
/// reachability stage.
#[tokio::test]
async fn test_check_model_availability_oversized_models_body_chunked_overflow() {
    let url = spawn_mock_backend(MockVariant::ModelsOversizedChunked);
    let provider = OpenAiProvider::new(&url, "mystery-model", None, test_client(30));
    let listing = provider.check_model_availability().await;
    assert!(
        matches!(listing, crate::backend::openai::ModelListing::Reachable),
        "a chunked oversized /v1/models body must degrade to Reachable via /health, got {listing:?}"
    );
}

/// M1 wire layer: `/v1/models` answers 200 with a NON-JSON body
/// (a malformed enumeration endpoint — e.g. a proxy serving its own
/// error page as the response body). Stage 1's bounded read succeeds
/// (2xx, under the cap) but the JSON PARSE fails — a stage failure
/// that silently falls through to stage 2 (`/api/tags`, absent on
/// this mock) and stage 3 (`/health`), so the listing degrades to
/// `Reachable` ("reachable, availability unknown") instead of being
/// misread as `Unauthenticated` (the 401 arm — a different wire shape
/// that fails provider creation immediately and permanently) or
/// `Models` (no recognizable list exists to return).
#[tokio::test]
async fn test_check_model_availability_garbage_models_body_degrades_to_reachable() {
    let url = spawn_mock_backend(MockVariant::ModelsGarbageJson);
    let provider = OpenAiProvider::new(&url, "mystery-model", None, test_client(30));
    let listing = provider.check_model_availability().await;
    assert!(
        matches!(listing, crate::backend::openai::ModelListing::Reachable),
        "a garbage /v1/models body must degrade to Reachable via /health, got {listing:?}"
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

    let result = manager.translate(&prompt("hello"), None).await;
    assert!(result.is_ok(), "expected creation + translation to succeed");
    assert_eq!(result.unwrap().text, "echo:hello");

    // The provider survives: the second call translates without
    // re-creation (no enumeration round-trip in the success path).
    let second = manager.translate(&prompt("again"), None).await.unwrap();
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
        .translate(&prompt("x"), None)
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
        .translate(&prompt("x"), None)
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

    let f1 = tokio::spawn(async move { m1.translate(&prompt("x"), None).await });
    let f2 = tokio::spawn(async move { m2.translate(&prompt("y"), None).await });

    let e1 = f1.await.unwrap().expect_err("dead backend");
    let e2 = f2.await.unwrap().expect_err("dead backend");
    assert!(matches!(e1, BackendError::Retryable(_)));
    assert!(matches!(e2, BackendError::Retryable(_)));
}

// =====================================================================
// H4: 401 on a model-enumeration endpoint means "the server is up and
// our credentials are wrong" — a PERMANENT auth failure that must map
// to `ModelListing::Unauthenticated` (wire layer) and
// `BackendError::Auth` (manager layer) without burning the retry chain.
// =====================================================================

/// H4 wire layer, stage 1: `/v1/models` answering 401 maps to
/// `ModelListing::Unauthenticated`. Pre-fix, the enumeration response's
/// status was ignored entirely, so this shape fell all the way through
/// to the `/health` fallback ("Reachable") and creation burned the whole
/// retry chain before reporting a misleading "backend temporarily
/// unavailable".
#[tokio::test]
async fn test_check_model_availability_models_401_is_unauthenticated() {
    let url = spawn_mock_backend(MockVariant::Models401);
    let provider = OpenAiProvider::new(&url, "mock-model", None, test_client(30));
    let listing = provider.check_model_availability().await;
    assert!(
        matches!(
            listing,
            crate::backend::openai::ModelListing::Unauthenticated
        ),
        "expected Unauthenticated, got {listing:?}"
    );
}

/// H4 wire layer, stage 2: `/v1/models` absent (404) + Ollama's
/// `/api/tags` answering 401 maps to `ModelListing::Unauthenticated`
/// as well.
#[tokio::test]
async fn test_check_model_availability_tags_401_is_unauthenticated() {
    let url = spawn_mock_backend(MockVariant::Tags401);
    let provider = OpenAiProvider::new(&url, "ollama-model", None, test_client(30));
    let listing = provider.check_model_availability().await;
    assert!(
        matches!(
            listing,
            crate::backend::openai::ModelListing::Unauthenticated
        ),
        "expected Unauthenticated, got {listing:?}"
    );
}

/// H4 end-to-end through `ProviderManager` against a REAL wire path: a
/// backend answering 401 on model enumeration fails the first
/// `translate` IMMEDIATELY with the typed `BackendError::Auth` error —
/// with `max_attempts: 5` / `base_delay_ms: 500` the pre-fix behavior
/// would have burned ≥1.5s of backoff on a permanent failure and then
/// surfaced a misleading "Backend temporarily unavailable".
#[tokio::test]
async fn test_manager_translate_401_on_enumeration_fails_fast_with_auth() {
    let url = spawn_mock_backend(MockVariant::Models401);
    let host = url.trim_start_matches("http://");
    let config = ProviderConfig {
        max_attempts: 5,
        base_delay_ms: 500,
        ..Default::default()
    };
    let manager = ProviderManager::new(host, "mock-model", None, config);

    let started = std::time::Instant::now();
    let err = manager
        .translate(&prompt("hello"), None)
        .await
        .expect_err("auth failure");
    assert!(matches!(err, BackendError::Auth(_)), "got {err:?}");
    assert!(!err.is_retryable());
    assert!(
        started.elapsed() < std::time::Duration::from_secs(2),
        "a 401 on enumeration must NOT burn the retry chain"
    );
}

// =====================================================================
// H2: `/health` 404 is "endpoint not implemented on a reachable
// backend" (the Ollama situation), not a backend failure.
// =====================================================================

/// H2: a 404 on `/health` must count as REACHABLE — `ping_backend`
/// returns Ok. Pre-fix, every non-2xx `/health` status became
/// `Retryable`, so Ollama backends (whose `/api/ping` returns 404)
/// intermittently reported as unreachable.
#[tokio::test]
async fn test_ping_backend_health_404_is_reachable() {
    let url = spawn_mock_backend(MockVariant::Health404);
    let provider = OpenAiProvider::new(&url, "mock-model", None, test_client(30));
    provider
        .ping_backend()
        .await
        .expect("a 404 /health must count as reachable");
}

// =====================================================================
// ML-10: oversized 2xx bodies are rejected at the 4MB cap.
// =====================================================================

/// ML-10: a 2xx response whose body exceeds the 4MB success-path cap is
/// rejected as `BackendError::Other` (permanent, not retried) — pre-fix,
/// the full body was buffered into memory, so a backend streaming
/// unbounded output could OOM the server.
#[tokio::test]
async fn test_openai_translate_oversized_body_is_other_not_success() {
    let url = spawn_mock_backend(MockVariant::Standard);
    let provider = OpenAiProvider::new(&url, "mock-model", None, test_client(30));

    let err = provider
        .translate(&prompt("MARK:oversized"))
        .await
        .expect_err("oversized body");
    assert!(matches!(err, BackendError::Other(_)), "got {err:?}");
    assert!(!err.is_retryable());
    assert!(
        err.to_string().contains("exceeded"),
        "the rejection must be identifiable as the size cap: {}",
        err
    );
}

// =====================================================================
// F6: `--backend-timeout` wire behavior.
// =====================================================================

/// F6: `--backend-timeout` is the per-call timeout on the shared
/// reqwest client (`OpenAiProviderFactory::new` sets `.timeout(...)` —
/// a TOTAL request timeout: connect + full response). Here the mock
/// backend sleeps 2s before answering chat and the client's per-call
/// timeout is 200ms, so reqwest aborts the request with a timeout
/// error. Pinned CURRENT shape: `OpenAiProvider::translate` maps the
/// transport-level timeout to `BackendError::Retryable` ("Failed to
/// reach backend at <url>: error sending request for url (<url>)" —
/// reqwest's timeout carries its "operation timed out" detail only in
/// the inner error source, not in the mapped message) — retryable (a
/// hung backend may answer on the next attempt), so ProviderManager
/// retries it within `--retry-attempts`.
#[tokio::test]
async fn test_openai_translate_backend_timeout_is_retryable() {
    let url = spawn_mock_backend(MockVariant::SlowChat);
    // `test_client()` works in whole seconds, so build the
    // small-timeout client inline (same builder shape as the production
    // client).
    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(5))
        .timeout(std::time::Duration::from_millis(200))
        .build()
        .expect("Failed to build test HTTP client");
    let provider = OpenAiProvider::new(&url, "mock-model", None, client);

    let started = std::time::Instant::now();
    let err = provider
        .translate(&prompt("hello"))
        .await
        .expect_err("200ms timeout must abort the 2s-slow backend call");
    let elapsed = started.elapsed();

    assert!(
        matches!(err, BackendError::Retryable(_)),
        "a backend-call timeout must be typed Retryable, got {err:?}"
    );
    assert!(err.is_retryable(), "timeout must be retryable");
    assert!(
        err.to_string().contains("Failed to reach backend"),
        "the transport-failure shape must be identifiable: {err}"
    );
    assert!(
        err.to_string().contains("error sending request"),
        "reqwest's timeout/transport abort must be identifiable: {err}"
    );
    assert!(
        elapsed < std::time::Duration::from_secs(2),
        "the client must abort at ~200ms, not wait out the 2s backend sleep: {elapsed:?}"
    );
}

/// F6 counterpart: `--backend-timeout 0` DISABLES the per-call timeout
/// — `OpenAiProviderFactory::new(0)` must SKIP `.timeout(...)` on the
/// shared client (only the 5-second connect timeout still applies).
/// Behavioral proof through the PRODUCTION factory (NOT the test
/// client helper): the same 2s-slow backend that the timeout test above
/// aborts at ~200ms must COMPLETE here. If the factory ever applied a
/// default/zero timeout by mistake, this call would fail with the
/// retryable transport-timeout error instead of returning the echo.
#[tokio::test]
async fn test_openai_factory_timeout_zero_disables_per_call_timeout() {
    let url = spawn_mock_backend(MockVariant::SlowChat);
    let factory = OpenAiProviderFactory::new(0);
    let host = url.trim_start_matches("http://");
    let provider = factory.create(host, "mock-model", None);

    let started = std::time::Instant::now();
    let result = provider
        .translate(&prompt("hello"))
        .await
        .expect("a 2s-slow backend must COMPLETE when the per-call timeout is disabled (--backend-timeout 0)");
    let elapsed = started.elapsed();

    assert_eq!(
        result.text, "echo:hello",
        "the slow backend's answer must arrive intact (no timeout abort)"
    );
    assert!(
        elapsed >= std::time::Duration::from_millis(1500),
        "the call must wait out the backend's ~2s sleep, i.e. no .timeout() was set on the client: {elapsed:?}"
    );
}

// =====================================================================
// Backend API key wire behavior (`--backend-api-key`): the key must
// arrive at the backend as an `Authorization: Bearer <key>` header on
// the chat-completions call — and NO Authorization header at all when
// no key is configured. Verified against a mock backend that records
// the header it actually receives (the provider side never logs it).
// =====================================================================

/// A mock backend that records the `Authorization` header of every
/// chat-completions request it receives (shared state) and answers with
/// a valid completion. Also serves `/health` 200 so a manager-level
/// creation probe succeeds without any enumeration endpoint.
fn spawn_header_capturing_backend(captured: Arc<std::sync::Mutex<Option<String>>>) -> String {
    let app = move || {
        // Clone per App build so the app-builder closure stays `Fn`
        // (the handler below moves its own copy into each request's
        // future).
        let handler_state = captured.clone();
        App::new()
            .route(
                "/health",
                web::get().to(|| async { HttpResponse::Ok().body("ok") }),
            )
            .route(
                "/v1/chat/completions",
                web::post().to(move |req: actix_web::HttpRequest, body: web::Json<Value>| {
                    let state = handler_state.clone();
                    async move {
                        let _ = body; // valid completion regardless of payload
                        let auth = req
                            .headers()
                            .get("Authorization")
                            .and_then(|v| v.to_str().ok())
                            .map(str::to_string);
                        *state.lock().unwrap() = auth;
                        HttpResponse::Ok().json(serde_json::json!({
                            "choices": [{"message": {"content": "TranslatedText"}}]
                        }))
                    }
                }),
            )
    };

    let server = HttpServer::new(app)
        .bind("127.0.0.1:0")
        .expect("bind header-capturing mock backend");
    let addr = server.addrs()[0];
    tokio::spawn(server.run());
    format!("http://{addr}")
}

/// With a backend API key configured, the chat-completions call carries
/// `Authorization: Bearer <key>` verbatim.
#[tokio::test]
async fn test_openai_translate_sends_bearer_header_when_api_key_set() {
    let captured = Arc::new(std::sync::Mutex::new(None));
    let url = spawn_header_capturing_backend(captured.clone());
    let provider = OpenAiProvider::new(
        &url,
        "mock-model",
        Some("sk-test-secret-key-1234"),
        test_client(30),
    );

    let r = provider.translate(&prompt("hello")).await;
    assert!(r.is_ok(), "translate must succeed: {:?}", r.err());
    assert_eq!(
        captured.lock().unwrap().as_deref(),
        Some("Bearer sk-test-secret-key-1234"),
        "the configured key must be sent as an Authorization: Bearer header"
    );
}

/// With NO backend API key configured, the chat-completions call carries
/// no Authorization header at all (an empty/placeholder header would be
/// a regression: the backend sees "Authorization: " garbage).
#[tokio::test]
async fn test_openai_translate_sends_no_authorization_header_when_key_absent() {
    let captured = Arc::new(std::sync::Mutex::new(None));
    let url = spawn_header_capturing_backend(captured.clone());
    let provider = OpenAiProvider::new(&url, "mock-model", None, test_client(30));

    let r = provider.translate(&prompt("hello")).await;
    assert!(r.is_ok(), "translate must succeed: {:?}", r.err());
    assert!(
        captured.lock().unwrap().is_none(),
        "no key configured → NO Authorization header may be sent"
    );
}

/// Manager level: `create_provider_manager` must hand the configured
/// `--backend-api-key` to the provider factory so the FIRST real
/// translation (cold start → provider creation → chat call) carries it
/// as a Bearer header — and the production `ProviderManager::new` path
/// (not just the test `with_factory` path) must propagate it.
#[tokio::test]
async fn test_create_provider_manager_sends_backend_api_key_as_bearer() {
    let captured = Arc::new(std::sync::Mutex::new(None));
    let url = spawn_header_capturing_backend(captured.clone());
    let host = url.trim_start_matches("http://");

    let mut args = super::support::test_args();
    args.backend_host = host.to_string();
    args.model = "mock-model".to_string();
    args.backend_api_key = "sk-manager-key-9876".to_string();
    args.model_recheck_interval = 0; // no rechecker task in this test

    let manager = crate::app::create_provider_manager(&args);
    let r = manager.translate(&prompt("hello"), None).await;
    assert!(
        r.is_ok(),
        "cold-start translate must succeed: {:?}",
        r.err()
    );
    assert_eq!(
        captured.lock().unwrap().as_deref(),
        Some("Bearer sk-manager-key-9876"),
        "the --backend-api-key must reach the backend as a Bearer header"
    );
}

// =====================================================================
// P1-2: the shared backend client's NO-REDIRECT policy.
//
// `OpenAiProviderFactory::new` builds the process-wide reqwest client
// with `.redirect(reqwest::redirect::Policy::none())` — a security
// invariant, not a convenience: the client talks to a FIXED inference
// backend (`--backend-host`), and following a 3xx would send the
// backend Bearer token (`--backend-api-key`) and the prompt payload to
// whatever arbitrary host the `Location` header names — a misbehaving
// or MITM'd backend could exfiltrate both. This variant lets the
// redirect "succeed" (target = the mock's own /exfil endpoint), so a
// policy regression is observable as a hit on /exfil rather than as a
// connection failure at some arbitrary host.
// =====================================================================

/// P1-2: a backend answering `POST /v1/chat/completions` with
/// `307 Temporary Redirect` (`Location:
/// http://127.0.0.1:<mock-port>/exfil`, empty body) must
/// (a) surface to the caller as `BackendError::Http(307)` —
/// NON-retryable (`is_retryable()`: 307 is neither >= 500 nor
/// 408/429), i.e. the failure is immediate and the manager's retry
/// loop would not burn attempts on it — and (b) NOT be followed by the
/// production backend client: the mock's own `/exfil` probe endpoint
/// (the redirect target) must record ZERO hits.
///
/// The provider is constructed through the PRODUCTION
/// `OpenAiProviderFactory` (deliberately NOT the test's `test_client()`
/// helper — which builds a reqwest client with the DEFAULT
/// redirect-following policy and would therefore mask the very
/// invariant under test): the factory is where `Policy::none()` is set.
#[tokio::test]
async fn test_openai_translate_307_redirect_is_not_followed_and_not_retryable() {
    // Test hygiene: only this test ever reaches the RedirectChat
    // variant's /exfil endpoint.
    REDIRECT_EXFIL_HITS.store(0, Ordering::SeqCst);

    let url = spawn_mock_backend(MockVariant::RedirectChat);
    let factory = OpenAiProviderFactory::new(30);
    let host = url.trim_start_matches("http://");
    let provider = factory.create(host, "mock-model", None);

    let started = std::time::Instant::now();
    let err = provider
        .translate(&prompt("hello"))
        .await
        .expect_err("the 307 must surface as an error, not as a followed response");
    let elapsed = started.elapsed();

    // (a) status mapping + retryability classification: the 307 is
    // typed Http(307) and NOT retryable (not 5xx/408/429) — it fails
    // immediately instead of being retried.
    assert!(
        matches!(err, BackendError::Http(307)),
        "an unfollowed 307 must be typed Http(307), got {err:?}"
    );
    assert!(
        !err.is_retryable(),
        "307 must be NON-retryable: no retry chain may be burned on a redirect"
    );
    assert!(
        elapsed < std::time::Duration::from_secs(2),
        "the 307 must surface immediately (a single backend hit, no backoff): {elapsed:?}"
    );

    // (b) the client did NOT follow the redirect: the mock's own
    // /exfil endpoint (the Location target) was never hit. A
    // redirect-following client (reqwest's default policy) would have
    // re-issued the request against /exfil and recorded >= 1 hit.
    assert_eq!(
        REDIRECT_EXFIL_HITS.load(Ordering::SeqCst),
        0,
        "the no-redirect policy must hold: /exfil must see ZERO hits"
    );
}

// =====================================================================
// H1: the `--backend-api-key` must reach the backend on the
// model-enumeration and health-probe requests too. Pre-fix, ONLY the
// chat-completions call carried `Authorization: Bearer <key>`, so a
// key-enforcing backend (vLLM `--api-key`, llama.cpp `--api-key`)
// answered 401 to the headerless `/v1/models` probe →
// `ModelListing::Unauthenticated` → `BackendError::Auth` → provider
// creation failed permanently with a misleading auth error even
// though the operator had configured the key correctly.
// =====================================================================

/// H1 wire layer: against a backend that demands
/// `Authorization: Bearer <key>` on `/v1/models`, a provider built
/// WITH the key enumerates successfully — the header now reaches the
/// enumeration stage. Pre-fix this call returned `Unauthenticated`
/// because the key was never sent on /v1/models — this is the
/// regression pin.
#[tokio::test]
async fn test_check_model_availability_with_api_key_against_auth_enforcing_backend() {
    let url = spawn_mock_backend(MockVariant::ModelsAuthEnforced);
    let provider =
        OpenAiProvider::new(&url, "mock-model", Some(AUTH_ENFORCED_KEY), test_client(30));
    let listing = provider.check_model_availability().await;
    match listing {
        crate::backend::openai::ModelListing::Models(list) => {
            assert_eq!(list, vec!["mock-model"]);
        }
        other => panic!("expected Models with the key attached, got {other:?}"),
    }
}

/// H1 wire layer: with NO key configured, the same backend still
/// answers 401 → `Unauthenticated`. Pins that the fix does not
/// fabricate a credential: no-key deployments send no Authorization
/// header at all (byte-identical to pre-fix behavior).
#[tokio::test]
async fn test_check_model_availability_without_api_key_against_auth_enforcing_backend() {
    let url = spawn_mock_backend(MockVariant::ModelsAuthEnforced);
    let provider = OpenAiProvider::new(&url, "mock-model", None, test_client(30));
    let listing = provider.check_model_availability().await;
    assert!(
        matches!(
            listing,
            crate::backend::openai::ModelListing::Unauthenticated
        ),
        "expected Unauthenticated, got {listing:?}"
    );
}

/// H1 end-to-end: a COLD-START `ProviderManager` configured with the
/// backend api key translates successfully against the auth-enforcing
/// mock — proving `create_with_retry`'s model-enumeration probe now
/// carries the Bearer header. Pre-fix the headerless `/v1/models`
/// probe got 401 and creation failed immediately with
/// `BackendError::Auth` regardless of the configured key.
#[tokio::test]
async fn test_provider_manager_cold_start_with_api_key_against_auth_enforcing_backend() {
    let url = spawn_mock_backend(MockVariant::ModelsAuthEnforced);
    let host = url.trim_start_matches("http://");
    let config = ProviderConfig {
        max_attempts: 3,
        base_delay_ms: 1,
        ..Default::default()
    };
    let manager = ProviderManager::new(host, "mock-model", Some(AUTH_ENFORCED_KEY), config);

    let result = manager
        .translate(&prompt("hello"), None)
        .await
        .expect("cold-start creation + translation must succeed with the key");
    assert_eq!(result.text, "echo:hello");
}

/// H1 stage coverage for the `/health` probe: with `/health`
/// enforcing the Bearer credential, `ping_backend` succeeds WITH the
/// key and fails WITHOUT it (401 → `Retryable` — the non-2xx /health
/// failure shape, not a transport failure).
#[tokio::test]
async fn test_ping_backend_against_auth_enforcing_backend_with_and_without_key() {
    let url = spawn_mock_backend(MockVariant::ModelsAuthEnforced);

    let with_key =
        OpenAiProvider::new(&url, "mock-model", Some(AUTH_ENFORCED_KEY), test_client(30));
    with_key
        .ping_backend()
        .await
        .expect("ping with the correct Bearer key must succeed");

    let without_key = OpenAiProvider::new(&url, "mock-model", None, test_client(30));
    let err = without_key
        .ping_backend()
        .await
        .expect_err("ping without the key must hit the 401");
    assert!(matches!(err, BackendError::Retryable(_)));
}
