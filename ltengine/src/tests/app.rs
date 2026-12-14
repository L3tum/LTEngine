//! Server-setup behavior: the production app wiring (`build_app`'s
//! routes, body caps, and security response headers —
//! `X-Content-Type-Options: nosniff`, `Referrer-Policy`,
//! `X-Frame-Options`), the graceful-shutdown drain window, the pinned
//! request body-size caps (JSON/form-urlencoded/multipart), the
//! risky-default startup-warning conditions, and the CLI-args →
//! `ProviderConfig` mapping in `create_provider_manager`.

use super::support::{ConcurrencyProvider, ENV_LOCK, MockProvider, test_args, test_server_config};
use crate::backend::{ProviderConfig, ProviderManager};
use crate::detect::detect;
use crate::translate::translate;
use actix_web::{App, web};
use clap::Parser;
use std::sync::Arc;

/// The `X-Content-Type-Options: nosniff` header is registered on the app
/// (app.rs's `DefaultHeaders` middleware) so it must ride EVERY response
/// shape the server produces — not just successful API answers: the
/// 400 error path (hand-built `ErrorResponse`) and the static-file path
/// (embedded frontend success + miss) included. The test app mirrors
/// app.rs's middleware + service wiring for the response shapes under
/// test.
#[actix_web::test]
async fn test_nosniff_header_on_api_error_and_static_responses() {
    let args = Arc::new(test_args());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
        ProviderConfig::default(),
    ));

    let app = actix_web::test::init_service(
        App::new()
            .wrap(
                actix_web::middleware::DefaultHeaders::new()
                    .add(("X-Content-Type-Options", "nosniff")),
            )
            .app_data(web::Data::new(test_server_config(&args)))
            .app_data(web::Data::new(provider_manager))
            .service(crate::endpoints::health)
            .service(translate)
            .service(detect)
            .default_service(actix_web::web::to(crate::static_handler::serve_static)),
    )
    .await;

    fn nosniff(h: &actix_web::http::header::HeaderMap) -> Option<&str> {
        h.get("X-Content-Type-Options")
            .and_then(|v| v.to_str().ok())
    }

    // API success: 200 /health.
    let resp = actix_web::test::call_service(
        &app,
        actix_web::test::TestRequest::get()
            .uri("/health")
            .to_request(),
    )
    .await;
    assert_eq!(resp.status(), 200, "/health must be 200");
    assert_eq!(
        nosniff(resp.response().headers()),
        Some("nosniff"),
        "successful API response must carry nosniff"
    );

    // API error: /translate with no `q` → 400 (hand-built ErrorResponse).
    let resp = actix_web::test::call_service(
        &app,
        actix_web::test::TestRequest::post()
            .uri("/translate")
            .insert_header(("Content-Type", "application/json"))
            .set_payload(r#"{"source":"en","target":"es"}"#)
            .to_request(),
    )
    .await;
    assert_eq!(resp.status(), 400, "missing q must be a 400");
    assert_eq!(
        nosniff(resp.response().headers()),
        Some("nosniff"),
        "error responses must carry nosniff too"
    );

    // Static success: the embedded frontend index.html.
    let resp = actix_web::test::call_service(
        &app,
        actix_web::test::TestRequest::get().uri("/").to_request(),
    )
    .await;
    assert_eq!(resp.status(), 200, "/ must serve index.html");
    assert_eq!(
        nosniff(resp.response().headers()),
        Some("nosniff"),
        "static file responses must carry nosniff"
    );

    // Static miss: unknown path → 404 from the static handler.
    let resp = actix_web::test::call_service(
        &app,
        actix_web::test::TestRequest::get()
            .uri("/does-not-exist-xyz.js")
            .to_request(),
    )
    .await;
    assert_eq!(resp.status(), 404, "unknown static path must be a 404");
    assert_eq!(
        nosniff(resp.response().headers()),
        Some("nosniff"),
        "the static 404 response must carry nosniff"
    );
}

/// `shutdown_drain_secs` boundary semantics: `--backend-timeout 0` (no
/// per-call timeout) falls back to the fixed 30 s window, and a
/// user-configured timeout is capped at 120 s so process shutdown cannot
/// be held for an hour.
#[test]
fn test_shutdown_drain_secs_boundaries() {
    // 0 = disabled per-call timeout → fixed 30 s fallback (also
    // actix-server's own default worker shutdown timeout).
    assert_eq!(crate::app::shutdown_drain_secs(0), 30);
    // Below the cap: the window equals the configured per-call timeout
    // (one in-flight call's worth).
    assert_eq!(crate::app::shutdown_drain_secs(45), 45);
    // Exactly at the cap.
    assert_eq!(crate::app::shutdown_drain_secs(120), 120);
    // Above the cap: clamped at 120 s.
    assert_eq!(crate::app::shutdown_drain_secs(3600), 120);
}

/// `create_provider_manager` maps every tunable CLI arg onto the
/// `ProviderConfig` the manager actually runs with (a silent drop of one
/// of these fields would make the CLI flag a no-op). Distinct values per
/// field so an un-mapped (defaulted) field cannot pass by coincidence.
#[tokio::test]
async fn test_create_provider_manager_maps_args_to_provider_config() {
    let mut args = test_args();
    args.retry_attempts = 3;
    args.retry_delay = 777;
    args.model_recheck_interval = 9;
    args.max_parallel = 11;
    args.backend_timeout = 41;
    args.backend_api_key = "backend-key-123".to_string();

    let manager = crate::app::create_provider_manager(&args);
    let config = manager.config();
    assert_eq!(
        config.max_attempts, args.retry_attempts,
        "--retry-attempts must map to max_attempts"
    );
    assert_eq!(
        config.base_delay_ms, args.retry_delay,
        "--retry-delay must map to base_delay_ms"
    );
    assert_eq!(
        config.recheck_interval_secs, args.model_recheck_interval,
        "--model-recheck-interval must map to recheck_interval_secs"
    );
    assert_eq!(
        config.max_parallel, args.max_parallel,
        "--max-parallel must map to max_parallel"
    );
    assert_eq!(
        config.timeout_secs, args.backend_timeout,
        "--backend-timeout must map to timeout_secs"
    );
}

/// Drift guard for the provider defaults: the five numbers baked into
/// the clap attributes in `cli.rs` (`--retry-attempts`, `--retry-delay`,
/// `--model-recheck-interval`, `--max-parallel`, `--backend-timeout`) and
/// the five fields of `ProviderConfig::default()` (built from the
/// `DEFAULT_*` constants in `backend/mod.rs`) are the SAME production
/// defaults — the README/AGENTS prose documents them once, but the
/// values could silently drift between the two code sites. This test
/// parses CLI args with NO user-provided values (defaults only) and
/// asserts the effective values equal `ProviderConfig::default()`'s
/// fields, so any future drift between the clap defaults and the
/// `Default` impl fails the suite.
///
/// Env hygiene: the five flags have `LTE_*` env bindings, and
/// `test_cli_env_vars_flow_into_parsed_args` (tests/request.rs)
/// temporarily writes `LTE_MODEL_RECHECK_INTERVAL` (and a developer
/// shell may export any of them), so the relevant bindings are removed
/// up front — otherwise a user value could land in the "defaults-only"
/// parse and masquerade as a (correct or incorrect) clap default.
/// Edition 2024 makes `remove_var` unsafe; it is safe here because the
/// test only REMOVES bindings (never writes values). Race safety comes
/// from `ENV_LOCK` (tests/support.rs): both this test and
/// `test_cli_env_vars_flow_into_parsed_args` hold it across their
/// ENTIRE mutation + parse + assertion window, so they can never
/// interleave — in particular the writer's
/// `set_var("LTE_MODEL_RECHECK_INTERVAL", "42")` can never land
/// between this test's `remove_var` and `try_parse_from`.
/// `--translation-syntax default` is passed explicitly to avoid racing
/// `test_cli_translation_syntax_parsing`'s
/// `env::remove_var("LTE_TRANSLATION_SYNTAX")` mutation (house pattern —
/// `LTE_TRANSLATION_SYNTAX` does not affect any of the five fields
/// under test).
#[test]
fn test_cli_default_values_match_provider_config_default() {
    // Serialized against test_cli_env_vars_flow_into_parsed_args
    // (tests/request.rs) via ENV_LOCK; the guard lives until
    // end-of-function, covering remove_var → try_parse_from →
    // assertions.
    let _env_lock = ENV_LOCK.lock().unwrap();

    unsafe {
        std::env::remove_var("LTE_MAX_PARALLEL");
        std::env::remove_var("LTE_RETRY_ATTEMPTS");
        std::env::remove_var("LTE_RETRY_DELAY");
        std::env::remove_var("LTE_MODEL_RECHECK_INTERVAL");
        std::env::remove_var("LTE_BACKEND_TIMEOUT");
    }

    let args =
        crate::cli::Args::try_parse_from(["ltengine", "--translation-syntax", "default"]).unwrap();
    let expected = ProviderConfig::default();

    assert_eq!(
        args.retry_attempts, expected.max_attempts,
        "--retry-attempts clap default must equal ProviderConfig::default().max_attempts"
    );
    assert_eq!(
        args.retry_delay, expected.base_delay_ms,
        "--retry-delay clap default must equal ProviderConfig::default().base_delay_ms"
    );
    assert_eq!(
        args.model_recheck_interval, expected.recheck_interval_secs,
        "--model-recheck-interval clap default must equal ProviderConfig::default().recheck_interval_secs"
    );
    assert_eq!(
        args.max_parallel, expected.max_parallel,
        "--max-parallel clap default must equal ProviderConfig::default().max_parallel"
    );
    assert_eq!(
        args.backend_timeout, expected.timeout_secs,
        "--backend-timeout clap default must equal ProviderConfig::default().timeout_secs"
    );
}

/// `ServerConfig::from_args` must map EVERY CLI field it carries, verbatim:
/// a field silently dropped from the mapping (or mapped from the wrong
/// source field) would turn the corresponding CLI flag into a silent
/// no-op across the whole domain layer (request validation, chunking
/// limits, detector selection, request deadline, frontend settings).
/// Distinct sentinels per field so each mapping fails independently.
#[test]
fn test_server_config_from_args_maps_every_field() {
    use crate::config::ServerConfig;
    use crate::prompt::TranslationSyntax;

    let mut args = test_args();
    args.api_key = "sentinel-key".to_string();
    args.batch_limit = 7;
    args.char_limit = 1234;
    args.chunk_size = 512;
    args.disable_cleanup = true;
    args.llm_detect = true;
    args.request_deadline = 17;
    args.translation_syntax = TranslationSyntax::IndexTranslate;
    args.benchmark_password = "sentinel-bench-pass".to_string();

    let config = ServerConfig::from_args(&args);

    assert_eq!(config.api_key, "sentinel-key");
    assert_eq!(config.batch_limit, 7);
    assert_eq!(config.char_limit, 1234);
    assert_eq!(config.chunk_size, 512);
    assert!(config.disable_cleanup);
    assert!(config.llm_detect);
    assert_eq!(config.request_deadline, 17);
    assert_eq!(config.translation_syntax, TranslationSyntax::IndexTranslate);
    assert_eq!(config.benchmark_password, "sentinel-bench-pass");
}

/// `risky_default_warnings` fires exactly the conditions it documents
/// and nothing else: each of the three warnings in its firing AND
/// silent state, and for the polarity-sensitive
/// `UnauthenticatedNonLoopback` condition ALL FOUR combinations of
/// (api_key empty vs set) x (host loopback vs non-loopback) — only
/// (empty key, non-loopback host) must fire. An accidental `||` instead
/// of `&&` in the condition would make the safe loopback deployment
/// (or a key-configured non-loopback bind) warn; this test pins the
/// firing set to exactly one matrix corner.
#[test]
fn test_risky_default_warnings_conditions_and_polarity() {
    use crate::app::{RiskyDefault, risky_default_warnings};

    // Base state (test_args defaults: deadline 0, timeout 120, empty
    // key, loopback host): only the disabled-deadline warning fires.
    let mut args = test_args();
    assert_eq!(
        risky_default_warnings(&args),
        vec![RiskyDefault::RequestDeadlineDisabled],
        "deadline 0 alone must fire RequestDeadlineDisabled"
    );

    // request_deadline: nonzero → silent (everything else still base
    // state: timeout nonzero, empty key, loopback host).
    args.request_deadline = 30;
    assert!(
        risky_default_warnings(&args).is_empty(),
        "no risky condition present must fire nothing"
    );

    // backend_timeout: 0 → fires; restored to nonzero → silent.
    args.backend_timeout = 0;
    assert_eq!(
        risky_default_warnings(&args),
        vec![RiskyDefault::BackendTimeoutDisabled],
        "timeout 0 alone must fire BackendTimeoutDisabled"
    );
    args.backend_timeout = 120;

    // Polarity-sensitive condition (c): ALL FOUR (key x host)
    // combinations, with conditions (a) and (b) silenced above so
    // only the corner under test can fire.
    //
    // (empty key, loopback host): safe local deployment — silent.
    args.api_key = String::new();
    args.host = "127.0.0.1".to_string();
    assert!(
        risky_default_warnings(&args).is_empty(),
        "empty key + loopback host is the safe local deployment: no warning"
    );
    //
    // (empty key, non-loopback host): THE exposed deployment — must
    // warn.
    args.host = "0.0.0.0".to_string();
    assert_eq!(
        risky_default_warnings(&args),
        vec![RiskyDefault::UnauthenticatedNonLoopback],
        "empty key + non-loopback host is the exposed deployment that must warn"
    );
    //
    // (key set, non-loopback host): authenticated exposure — silent.
    args.api_key = "some-key".to_string();
    assert!(
        risky_default_warnings(&args).is_empty(),
        "key set + non-loopback host is authenticated: no warning"
    );
    //
    // (key set, loopback host): safest deployment — silent.
    args.host = "127.0.0.1".to_string();
    assert!(
        risky_default_warnings(&args).is_empty(),
        "key set + loopback host is the safest deployment: no warning"
    );

    // All three conditions at once: all three warnings, in fixed
    // order (deadline, timeout, auth exposure).
    args.request_deadline = 0;
    args.backend_timeout = 0;
    args.api_key = String::new();
    args.host = "0.0.0.0".to_string();
    assert_eq!(
        risky_default_warnings(&args),
        vec![
            RiskyDefault::RequestDeadlineDisabled,
            RiskyDefault::BackendTimeoutDisabled,
            RiskyDefault::UnauthenticatedNonLoopback
        ],
        "all three risky conditions must all fire, in fixed order"
    );
}

/// A `application/x-www-form-urlencoded` body LARGER than the pinned
/// 2 MiB `FormConfig` cap gets 413 from actix's extractor before any
/// application code runs (i.e. before `--char-limit` validation could
/// produce its 400). The test app mirrors app.rs's body-cap
/// registrations (`JsonConfig`/`FormConfig`/`MultipartFormConfig`)
/// and the middleware wraps, backed by a `MockProvider`
/// `ProviderManager` like the nosniff test above.
#[actix_web::test]
async fn test_form_urlencoded_oversized_body_is_413() {
    let args = Arc::new(test_args());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
        ProviderConfig::default(),
    ));

    let app = actix_web::test::init_service(
        App::new()
            .wrap(
                actix_web::middleware::DefaultHeaders::new()
                    .add(("X-Content-Type-Options", "nosniff")),
            )
            .wrap(actix_web::middleware::Compress::default())
            .app_data(web::Data::new(test_server_config(&args)))
            .app_data(web::Data::new(provider_manager))
            .app_data(web::JsonConfig::default().limit(2 * 1024 * 1024))
            .app_data(web::FormConfig::default().limit(2 * 1024 * 1024))
            .app_data(
                actix_multipart::form::MultipartFormConfig::default().total_limit(2 * 1024 * 1024),
            )
            .service(translate)
            .service(crate::endpoints::health),
    )
    .await;

    // ~2.5 MiB body ("q=" + 2,500,000 'a' chars): over the 2 MiB
    // (2,097,152-byte) FormConfig cap, so the extractor rejects it
    // with 413 before the pipeline ever sees the text.
    let body = format!("q={}", "a".repeat(2_500_000));
    let resp = actix_web::test::call_service(
        &app,
        actix_web::test::TestRequest::post()
            .uri("/translate")
            .insert_header(("Content-Type", "application/x-www-form-urlencoded"))
            .set_payload(body)
            .to_request(),
    )
    .await;
    assert_eq!(
        resp.status(),
        413,
        "form-urlencoded body over the pinned 2 MiB cap must be a 413"
    );
}

/// A ~40 KiB `application/x-www-form-urlencoded` body carrying a
/// VALID request PASSES the HTTP layer under the raised 2 MiB cap and
/// completes with 200 — under actix-web's old 32 KiB internal default
/// this exact shape was a 413 at the extractor, before `--char-limit`
/// (50000 chars) could have accepted it. This pins the deliberate
/// wire-behavior change of registering `FormConfig::default().limit(2
/// MiB)` in app.rs: LibreTranslate-compatible clients posting
/// urlencoded forms can now reach the char limit for non-Latin
/// scripts (CJK chars are ~9 bytes percent-encoded, so the old 32 KiB
/// cap 413'd at ~3600 CJK characters).
#[actix_web::test]
async fn test_form_urlencoded_40_kib_valid_request_succeeds() {
    let args = Arc::new(test_args());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
        ProviderConfig::default(),
    ));

    let app = actix_web::test::init_service(
        App::new()
            .wrap(
                actix_web::middleware::DefaultHeaders::new()
                    .add(("X-Content-Type-Options", "nosniff")),
            )
            .wrap(actix_web::middleware::Compress::default())
            .app_data(web::Data::new(test_server_config(&args)))
            .app_data(web::Data::new(provider_manager))
            .app_data(web::JsonConfig::default().limit(2 * 1024 * 1024))
            .app_data(web::FormConfig::default().limit(2 * 1024 * 1024))
            .app_data(
                actix_multipart::form::MultipartFormConfig::default().total_limit(2 * 1024 * 1024),
            )
            .service(translate)
            .service(crate::endpoints::health),
    )
    .await;

    // q= + 40,000 'a' chars + &source=en&target=es ≈ 40,018 bytes:
    // over actix's old 32,768-byte form default, under the pinned 2
    // MiB cap, and under --char-limit (50000 chars) — so the
    // MockProvider-backed pipeline must complete with 200.
    let body = format!("q={}&source=en&target=es", "a".repeat(40_000));
    let resp = actix_web::test::call_service(
        &app,
        actix_web::test::TestRequest::post()
            .uri("/translate")
            .insert_header(("Content-Type", "application/x-www-form-urlencoded"))
            .set_payload(body)
            .to_request(),
    )
    .await;
    assert_ne!(
        resp.status(),
        413,
        "~40 KiB form body must no longer hit the HTTP-layer cap"
    );
    assert_eq!(
        resp.status(),
        200,
        "~40 KiB valid form request must pass the HTTP layer AND the pipeline"
    );
}

/// A JSON body LARGER than the pinned 2 MiB `JsonConfig` cap gets 413
/// from actix's extractor before any application code runs. The
/// registration pins actix's current internal default (a no-op on the
/// wire today) so a future actix upgrade cannot silently move the
/// documented boundary.
#[actix_web::test]
async fn test_json_oversized_body_is_413() {
    let args = Arc::new(test_args());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
        ProviderConfig::default(),
    ));

    let app = actix_web::test::init_service(
        App::new()
            .wrap(
                actix_web::middleware::DefaultHeaders::new()
                    .add(("X-Content-Type-Options", "nosniff")),
            )
            .wrap(actix_web::middleware::Compress::default())
            .app_data(web::Data::new(test_server_config(&args)))
            .app_data(web::Data::new(provider_manager))
            .app_data(web::JsonConfig::default().limit(2 * 1024 * 1024))
            .app_data(web::FormConfig::default().limit(2 * 1024 * 1024))
            .app_data(
                actix_multipart::form::MultipartFormConfig::default().total_limit(2 * 1024 * 1024),
            )
            .service(translate)
            .service(crate::endpoints::health),
    )
    .await;

    // ~2.5 MiB JSON body ("q": 2,500,000 'a' chars): over the 2 MiB
    // JsonConfig cap, so the extractor rejects it with 413 before the
    // pipeline ever sees the text.
    let body = format!(
        r#"{{"q":"{}","source":"en","target":"es"}}"#,
        "a".repeat(2_500_000)
    );
    let resp = actix_web::test::call_service(
        &app,
        actix_web::test::TestRequest::post()
            .uri("/translate")
            .insert_header(("Content-Type", "application/json"))
            .set_payload(body)
            .to_request(),
    )
    .await;
    assert_eq!(
        resp.status(),
        413,
        "JSON body over the pinned 2 MiB cap must be a 413"
    );
}

/// The `Compress` middleware that `run_server` registers
/// (`actix_web::middleware::Compress::default()`, actix-web's
/// `compress-gzip` feature) must ACTIVATE on `Accept-Encoding: gzip`
/// — the response carries `Content-Encoding: gzip` — and stay dormant
/// on a request that offers no encoding — no `Content-Encoding`
/// header. No test exercised this registration before: dropping the
/// `.wrap(Compress::default())` line from app.rs would have been
/// invisible to the suite. The test app mirrors app.rs's wrap with a
/// single service returning a JSON body large enough to be worth
/// compressing (~8 KiB); asserting the header is the pin (it proves
/// the middleware is registered and activates on the right request),
/// not the compressed bytes themselves.
#[actix_web::test]
async fn test_compress_middleware_gzip_response_on_accept_encoding() {
    let app = actix_web::test::init_service(
        App::new()
            .wrap(actix_web::middleware::Compress::default())
            .route(
                "/big-json",
                web::get().to(|| async {
                    // ~8 KiB of JSON: repetitive enough to compress
                    // well (the body just needs to be non-trivial).
                    actix_web::HttpResponse::Ok().json(serde_json::json!({
                        "payload": "x".repeat(8192)
                    }))
                }),
            ),
    )
    .await;

    // (a) The client offers gzip → the response must be gzip-encoded.
    let resp = actix_web::test::call_service(
        &app,
        actix_web::test::TestRequest::get()
            .uri("/big-json")
            .insert_header(("Accept-Encoding", "gzip"))
            .to_request(),
    )
    .await;
    assert_eq!(resp.status(), 200);
    assert_eq!(
        resp.response()
            .headers()
            .get("Content-Encoding")
            .and_then(|v| v.to_str().ok()),
        Some("gzip"),
        "a gzip-offering request must get a Content-Encoding: gzip response"
    );

    // (b) The client offers no encoding → no Content-Encoding header
    // (the middleware stays dormant: no wasted compression work on a
    // body nobody can use in compressed form).
    let resp = actix_web::test::call_service(
        &app,
        actix_web::test::TestRequest::get()
            .uri("/big-json")
            .to_request(),
    )
    .await;
    assert_eq!(resp.status(), 200);
    assert!(
        resp.response().headers().get("Content-Encoding").is_none(),
        "a request without Accept-Encoding must not carry a Content-Encoding header"
    );
}

/// The PRODUCTION `App` — the exact builder `run_server` serves
/// (`crate::app::build_app`) — executed end-to-end against a
/// `MockProvider`-backed `ProviderManager`. Every other endpoint test
/// in the suite builds its own mirrored `App::new()`: deleting a route
/// or a body-cap line from `run_server` would have passed the full
/// suite and the smoke test. This one pins the production wiring
/// itself — route presence (status-level), the 2 MiB JSON body cap,
/// the catch-all static fall-through, and the three security response
/// headers.
#[actix_web::test]
async fn test_build_app_exposes_production_routes_and_body_caps() {
    let args = Arc::new(test_args());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
        ProviderConfig::default(),
    ));

    let app = actix_web::test::init_service(crate::app::build_app(
        provider_manager,
        test_server_config(&args),
    ))
    .await;

    // GET /health → 200 — plus the response headers: the production
    // `DefaultHeaders` wrap must carry all three security headers.
    let resp = actix_web::test::call_service(
        &app,
        actix_web::test::TestRequest::get()
            .uri("/health")
            .to_request(),
    )
    .await;
    assert_eq!(resp.status(), 200, "/health must be 200");
    let headers = resp.response().headers();
    assert_eq!(
        headers
            .get("X-Content-Type-Options")
            .and_then(|v| v.to_str().ok()),
        Some("nosniff"),
        "production responses must carry X-Content-Type-Options: nosniff"
    );
    assert_eq!(
        headers.get("Referrer-Policy").and_then(|v| v.to_str().ok()),
        Some("no-referrer"),
        "production responses must carry Referrer-Policy: no-referrer"
    );
    assert_eq!(
        headers.get("X-Frame-Options").and_then(|v| v.to_str().ok()),
        Some("DENY"),
        "production responses must carry X-Frame-Options: DENY"
    );

    // GET /health/backend → 200: the `MockProvider`'s `ping()`
    // succeeds, so the provider-manager registration answers "Backend
    // is reachable" (a dropped registration would surface as actix's
    // own extractor error instead).
    let resp = actix_web::test::call_service(
        &app,
        actix_web::test::TestRequest::get()
            .uri("/health/backend")
            .to_request(),
    )
    .await;
    assert_eq!(
        resp.status(),
        200,
        "/health/backend must be 200 with a MockProvider in the slot"
    );

    // GET /languages → 200.
    let resp = actix_web::test::call_service(
        &app,
        actix_web::test::TestRequest::get()
            .uri("/languages")
            .to_request(),
    )
    .await;
    assert_eq!(resp.status(), 200, "/languages must be 200");

    // GET /frontend/settings → 200.
    let resp = actix_web::test::call_service(
        &app,
        actix_web::test::TestRequest::get()
            .uri("/frontend/settings")
            .to_request(),
    )
    .await;
    assert_eq!(resp.status(), 200, "/frontend/settings must be 200");

    // POST /translate with `q` missing → 400 (the same payload the
    // nosniff test above uses): proves the translate handler is wired
    // through the production app, not just through a mirrored one.
    let resp = actix_web::test::call_service(
        &app,
        actix_web::test::TestRequest::post()
            .uri("/translate")
            .insert_header(("Content-Type", "application/json"))
            .set_payload(r#"{"source":"en","target":"es"}"#)
            .to_request(),
    )
    .await;
    assert_eq!(
        resp.status(),
        400,
        "a /translate request missing q must be a 400 through the production app"
    );

    // POST /detect with a minimal valid wire shape → routed to the
    // detect handler and answered (default mode runs whatlang locally,
    // so 200). What this assertion guards is the ROUTING: a route
    // miss would be a 404 from the static fall-through (or a 405
    // method mismatch), never a 200.
    let resp = actix_web::test::call_service(
        &app,
        actix_web::test::TestRequest::post()
            .uri("/detect")
            .insert_header(("Content-Type", "application/json"))
            .set_payload(
                r#"{"q":"This sentence is written in English with several common English words"}"#,
            )
            .to_request(),
    )
    .await;
    assert_eq!(
        resp.status(),
        200,
        "a minimal valid /detect request must be routed and answered (not a 404/405 route miss)"
    );

    // Catch-all: an unmatched path falls through to the static handler
    // (the production app's `default_service`) → 404.
    let resp = actix_web::test::call_service(
        &app,
        actix_web::test::TestRequest::get()
            .uri("/definitely-not-a-route-xyz")
            .to_request(),
    )
    .await;
    assert_eq!(
        resp.status(),
        404,
        "an unknown path must fall through to serve_static (404)"
    );

    // POST /run_benchmark on the default (password-unset) config with a
    // PARSEABLE application/x-www-form-urlencoded body → 403 "Benchmark
    // is not enabled on this server". The content-type/body-parse step
    // runs before the disabled-403 (check order in
    // benchmark_endpoint.rs), so the body must be a valid form body;
    // status-level presence check — the full gate polarity matrix lives
    // in the endpoint tests (tests/benchmark.rs).
    let resp = actix_web::test::call_service(
        &app,
        actix_web::test::TestRequest::post()
            .uri("/run_benchmark")
            .insert_header(("Content-Type", "application/x-www-form-urlencoded"))
            .set_payload("password=anything")
            .to_request(),
    )
    .await;
    assert_eq!(
        resp.status(),
        403,
        "POST /run_benchmark on the password-unset config must be a 403 (route miss would be a 404 from the static fall-through)"
    );
    let err_body: serde_json::Value = actix_web::test::read_body_json(resp).await;
    assert_eq!(err_body["error"], "Benchmark is not enabled on this server");

    // Body cap: a JSON body LARGER than the production `JsonConfig`
    // 2 MiB cap gets 413 from actix's extractor before the handler
    // runs (the same boundary `test_json_oversized_body_is_413` pins
    // on a mirrored app — now pinned on the production wiring).
    let body = format!(
        r#"{{"q":"{}","source":"en","target":"es"}}"#,
        "a".repeat(2_500_000)
    );
    let resp = actix_web::test::call_service(
        &app,
        actix_web::test::TestRequest::post()
            .uri("/translate")
            .insert_header(("Content-Type", "application/json"))
            .set_payload(body)
            .to_request(),
    )
    .await;
    assert_eq!(
        resp.status(),
        413,
        "a JSON body over the pinned 2 MiB cap must be a 413 on the production app"
    );
}

/// The 2 MiB JSON body cap on the PRODUCTION app with the full response
/// shape pinned (mirrored-app twin:
/// `tests::request::test_translate_oversized_json_payload_maps_to_generic_error`;
/// the sibling test above pins the status on the production app but
/// not the body): a `application/json` body above the `JsonConfig` cap
/// registered by `build_app` gets 413 from actix's extractor with the
/// generic "Invalid request payload" message — BEFORE the handler's
/// own validation (which would answer 400) can run.
// Gated out of MIRI: building + transmitting + parsing a ~2 MiB JSON
// payload under the MIRI interpreter (100–1000× slower than native)
// takes an unreasonably long time (same precedent as the mirrored-app
// test it twins in tests/request.rs). The gate is about runtime cost,
// not flakiness.
#[cfg(not(miri))]
#[actix_web::test]
async fn test_build_app_oversized_json_body_maps_to_413_generic_payload_error() {
    let args = Arc::new(test_args());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
        ProviderConfig::default(),
    ));

    let app = actix_web::test::init_service(crate::app::build_app(
        provider_manager,
        test_server_config(&args),
    ))
    .await;

    // Well-formed JSON whose body (~2 MiB + field overhead) exceeds the
    // production app's 2 MiB JSON cap. If extraction had succeeded,
    // `check_params` would have produced its own 400 message (the
    // 2M-char text also blows past char_limit); the 413 + generic
    // message proves the extractor rejected it first.
    let body = serde_json::json!({
        "q": "a".repeat(2_097_160),
        "source": "en",
        "target": "es"
    });
    let req = actix_web::test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(body.to_string())
        .to_request();
    let resp = actix_web::test::call_service(&app, req).await;
    assert_eq!(
        resp.status(),
        413,
        "a JSON body over the production app's 2 MiB cap must be a 413"
    );
    let err_body: serde_json::Value = actix_web::test::read_body_json(resp).await;
    assert_eq!(err_body["error"], "Invalid request payload");
}

/// The 2 MiB multipart TOTAL-body cap on the PRODUCTION app
/// (mirrored-app twin:
/// `tests::request::test_translate_multipart_oversized_body_rejected_by_extracted_limit`):
/// a multipart body above the `MultipartFormConfig::total_limit`
/// registered by `build_app` is rejected by the extractor BEFORE
/// application code runs.
///
/// The observed status is **400** (not 413 like the JSON/form caps):
/// actix-multipart's `ResponseError` impl maps its
/// `PayloadError::Overflow` to BAD_REQUEST, and the
/// `From<actix_web::Error>` mapping answers with the generic
/// "Invalid request payload" body.
// Gated out of MIRI for the same runtime-cost reason as the oversized
// JSON test above (~2 MiB body under the interpreter; same precedent
// as the mirrored-app multipart test it twins).
#[cfg(not(miri))]
#[actix_web::test]
async fn test_build_app_oversized_multipart_body_maps_to_400_generic_payload_error() {
    let args = Arc::new(test_args());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
        ProviderConfig::default(),
    ));

    let app = actix_web::test::init_service(crate::app::build_app(
        provider_manager,
        test_server_config(&args),
    ))
    .await;

    // ~2.15 MiB total body (well over the 2 MiB total cap) while no
    // single field exceeds the 2 MiB per-field memory limit — the same
    // body shape as the mirrored-app test this one twins.
    let mut body = String::new();
    body.push_str("--b\r\nContent-Disposition: form-data; name=\"q\"\r\n\r\n");
    body.push_str(&"x".repeat(2_000_000));
    body.push_str("\r\n--b\r\n");
    body.push_str("Content-Disposition: form-data; name=\"pad\"\r\n\r\n");
    body.push_str(&"y".repeat(150_000));
    body.push_str("\r\n--b\r\n");
    body.push_str("Content-Disposition: form-data; name=\"source\"\r\n\r\nen\r\n--b\r\n");
    body.push_str("Content-Disposition: form-data; name=\"target\"\r\n\r\nes\r\n--b--\r\n");

    let req = actix_web::test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "multipart/form-data; boundary=b"))
        .set_payload(body)
        .to_request();
    let resp = actix_web::test::call_service(&app, req).await;
    assert_eq!(
        resp.status(),
        400,
        "an oversized multipart body must be rejected by the extractor on the production app"
    );
    let err_body: serde_json::Value = actix_web::test::read_body_json(resp).await;
    assert_eq!(err_body["error"], "Invalid request payload");
}

/// N concurrent REAL HTTP requests through the PRODUCTION app share
/// the process-wide `--max-parallel` budget: four simultaneous
/// /translate requests against a budget of 2 must all succeed, with at
/// most 2 in-flight backend calls at any moment (the manager's
/// process-wide semaphore bounds CROSS-request concurrency, not just
/// within-request chunk/batch fan-out).
///
/// MIRI-safe: the assertion is on the provider's peak in-flight counter
/// (no wall-clock bound), so the interpreter's instrumentation cannot
/// shift the outcome.
#[actix_web::test]
async fn test_build_app_concurrent_translate_requests_bounded_by_process_wide_budget() {
    let args = Arc::new(test_args());

    let provider = Arc::new(ConcurrencyProvider::new(150));
    // The budget is the manager's process-wide semaphore (from
    // ProviderConfig, not from args): max_parallel = 2 slots.
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig {
            max_parallel: 2,
            max_attempts: 1,
            base_delay_ms: 1,
            ..Default::default()
        },
    ));

    let app = actix_web::test::init_service(crate::app::build_app(
        provider_manager,
        test_server_config(&args),
    ))
    .await;

    // Four concurrent single-text /translate requests (the budget must
    // be shared ACROSS requests, so each text is its own HTTP request
    // rather than one batch request).
    let make_req = |text: &str| {
        actix_web::test::TestRequest::post()
            .uri("/translate")
            .insert_header(("Content-Type", "application/json"))
            .set_payload(serde_json::json!({"q": text, "source": "en", "target": "zh"}).to_string())
            .to_request()
    };
    let (resp1, resp2, resp3, resp4) = futures::join!(
        actix_web::test::call_service(&app, make_req("one")),
        actix_web::test::call_service(&app, make_req("two")),
        actix_web::test::call_service(&app, make_req("three")),
        actix_web::test::call_service(&app, make_req("four"))
    );

    for (i, resp) in [resp1, resp2, resp3, resp4].into_iter().enumerate() {
        assert_eq!(resp.status(), 200, "concurrent request {i} must succeed");
    }

    // The process-wide budget must bound in-flight backend calls across
    // the four concurrent requests...
    let peak = provider.peak.load(std::sync::atomic::Ordering::SeqCst);
    assert!(
        peak <= 2,
        "max-parallel=2 must bound cross-request in-flight backend calls, peak was {peak}"
    );
    // ...while actually overlapping (a serial regression would keep the
    // peak at 1).
    assert!(
        peak >= 2,
        "the four requests must overlap in the budget, peak was {peak}"
    );
}
