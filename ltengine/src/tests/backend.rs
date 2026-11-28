//! Provider-manager behavior: retry on transient errors, provider drop on
//! permanent errors, and error sanitization on /health.

use super::support::*;
use crate::backend::{ProviderConfig, ProviderManager, TranslateProvider};
use crate::prompt::Prompt;
use actix_web::test as actix_test;
use actix_web::{App, web};
use std::sync::Arc;

/// The mock provider answers the test prompt deterministically.
#[tokio::test]
async fn test_mock_provider_translate() {
    let provider = MockProvider;
    let result = provider.translate(&test_prompt()).await;
    assert!(result.is_ok());
    assert_eq!(result.unwrap().text, "TranslatedText");
}

/// Test that ProviderManager retries correctly on transient (retryable) errors.
/// This uses RetryMockProvider which fails the first 2 calls, then succeeds.
#[tokio::test]
async fn test_retry_on_transient_failures() {
    // RetryMockProvider fails first 2 times with Retryable errors, then succeeds
    let provider = RetryMockProvider::new(2);
    let call_count = provider.call_count.clone(); // save for assertion
    let config = ProviderConfig {
        max_attempts: 3,
        base_delay_ms: 1, // 1ms to keep the test fast
        ..Default::default()
    };
    let provider_manager = ProviderManager::from_provider(Arc::new(provider), config);

    let prompt = test_prompt();
    let result = provider_manager.translate(&prompt).await;
    assert!(result.is_ok());
    assert_eq!(result.unwrap().text, "Finally worked");
    // Should have tried 3 times (2 failures + 1 success)
    assert_eq!(
        *call_count.lock().unwrap(),
        3,
        "Should have 3 attempts (2 failures + 1 success)"
    );
}

/// Test that non-retryable errors (auth failure) are returned immediately without retry,
/// and the provider is dropped.
#[tokio::test]
async fn test_permanent_error_drops_provider() {
    let provider = PermanentErrorProvider;
    let config = ProviderConfig {
        max_attempts: 2, // keep any residual retry/backoff path fast
        base_delay_ms: 1,
        ..Default::default()
    };
    let provider_manager = ProviderManager::from_provider(Arc::new(provider), config);

    let prompt = Prompt {
        system: Some("system".to_string()),
        user: "Hello".to_string(),
        temperature: None,
        syntax: crate::prompt::TranslationSyntax::Default,
    };
    let result = provider_manager.translate(&prompt).await;

    assert!(result.is_err());
    let err_msg = result.unwrap_err().to_string();
    assert!(
        err_msg.contains("HTTP error 401"),
        "Error should mention 401 status"
    );

    // Verify the provider was dropped. A ping against a dropped provider
    // fails with "No provider available" immediately — this intentionally
    // avoids a second translate() call, which would attempt a real backend
    // reconnection (network I/O, environment-sensitive).
    assert!(provider_manager.ping().await.is_err());
}

/// The request body omits `system` when the prompt has none and
/// `temperature` when it is unset (index-translate sends no system
/// message; default syntax sends no explicit temperature).
#[test]
fn test_build_payload_omits_absent_system_and_absent_temperature() {
    let with_system = Prompt {
        system: Some("You are an expert linguist.".to_string()),
        user: "hi".to_string(),
        temperature: None,
        syntax: crate::prompt::TranslationSyntax::Default,
    };
    let payload = crate::backend::openai::build_payload("my-model", &with_system);
    assert_eq!(payload["model"], "my-model");
    let messages = payload["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0]["role"], "system");
    assert_eq!(messages[0]["content"], "You are an expert linguist.");
    assert_eq!(messages[1]["role"], "user");
    assert_eq!(messages[1]["content"], "hi");
    assert!(payload.get("temperature").is_none());

    let no_system = Prompt {
        system: None,
        user: "hi".to_string(),
        temperature: Some(0.0),
        syntax: crate::prompt::TranslationSyntax::IndexTranslate,
    };
    let payload = crate::backend::openai::build_payload("my-model", &no_system);
    let messages = payload["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0]["role"], "user");
    assert_eq!(payload["temperature"], 0.0);
}

/// /health/backend must answer with a generic "Backend is not reachable"
/// on failure: the underlying error carries the backend URL, which belongs
/// in the server log, not the JSON response.
#[actix_web::test]
async fn test_health_backend_response_is_sanitized() {
    use crate::endpoints::backend_health;

    // Failing ping → 503 + generic message; the URL stays server-side.
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(PingFailProvider),
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(provider_manager))
            .service(backend_health),
    )
    .await;
    let req = actix_test::TestRequest::get()
        .uri("/health/backend")
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 503);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(body["status"], "error");
    assert_eq!(body["backend"], "Backend is not reachable");
    let text = body.to_string();
    assert!(
        !text.contains("192.168.77.42"),
        "backend URL leaked: {text}"
    );

    // Successful ping → 200.
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(provider_manager))
            .service(backend_health),
    )
    .await;
    let req = actix_test::TestRequest::get()
        .uri("/health/backend")
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
    assert_eq!(resp["status"], "ok");
    assert_eq!(resp["backend"], "Backend is reachable");
}

/// GET /health is the service liveness endpoint: always 200 with the
/// fixed shape (load balancers and the smoke test key off it),
/// independent of backend state.
#[actix_web::test]
async fn test_health_response_shape() {
    use crate::endpoints::health;

    let app = actix_test::init_service(App::new().service(health)).await;
    let req = actix_test::TestRequest::get().uri("/health").to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
    assert_eq!(resp["status"], "ok");
    assert_eq!(resp["service"], "ltengine");
    assert_eq!(resp["version"], env!("CARGO_PKG_VERSION"));
}

/// Retryable errors are retried up to `max_attempts`, after which the
/// provider is dropped (a subsequent ping fails immediately) — the
/// exhaustion analogue of `test_permanent_error_drops_provider` (which
/// covers the permanent-error drop path).
#[tokio::test]
async fn test_translate_retry_exhaustion_drops_provider() {
    let provider = Arc::new(AlwaysRetryableProvider::new());
    let config = ProviderConfig {
        max_attempts: 2,
        base_delay_ms: 1, // keep the backoff sleep negligible
        ..Default::default()
    };
    let provider_manager = ProviderManager::from_provider(provider.clone(), config);

    let prompt = Prompt {
        system: None,
        user: "Hello".to_string(),
        temperature: None,
        syntax: crate::prompt::TranslationSyntax::Default,
    };
    let result = provider_manager.translate(&prompt).await;

    assert!(result.is_err());
    assert_eq!(
        provider
            .call_count
            .load(std::sync::atomic::Ordering::SeqCst),
        2,
        "must attempt exactly max_attempts times"
    );
    // The provider was dropped: ping against a dropped provider fails
    // without attempting a backend reconnection.
    assert!(provider_manager.ping().await.is_err());
}
