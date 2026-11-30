//! Provider-manager behavior: retry classification, retry on transient
//! errors, provider drop on permanent errors, provider-factory injection
//! (creation/recreation paths), cross-request process-wide budget
//! sharing, and error sanitization on /health.

use super::support::*;
use crate::backend::{
    BackendError, ModelListing, ProviderConfig, ProviderFactory, ProviderManager,
    TranslateProvider, TranslationResult,
};
use crate::prompt::Prompt;
use actix_web::test as actix_test;
use actix_web::{App, web};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The retry classification: backend HTTP 5xx +
/// 408/429 are transient (retry per the README's "HTTP 5xx" promise);
/// auth/routing failures and model-absence are permanent.
#[test]
fn test_is_retryable_classification() {
    assert!(BackendError::Http(500).is_retryable());
    assert!(BackendError::Http(502).is_retryable());
    assert!(BackendError::Http(503).is_retryable());
    assert!(BackendError::Http(429).is_retryable());
    assert!(BackendError::Http(408).is_retryable());
    assert!(!BackendError::Http(401).is_retryable());
    assert!(!BackendError::Http(403).is_retryable());
    assert!(!BackendError::Http(404).is_retryable());
    assert!(!BackendError::ModelNotFound("m".to_string()).is_retryable());
    assert!(!BackendError::Other("x".to_string()).is_retryable());
    assert!(BackendError::Retryable("x".to_string()).is_retryable());
}

/// Regression: a backend HTTP 5xx is TRANSIENT —
/// the retry loop retries it and the provider SURVIVES. Pre-fix, Http(500)
/// was classified permanent: one attempt, provider dropped, and the next
/// request paid a full recreate + model enumeration against the same
/// still-recovering backend.
#[tokio::test]
async fn test_http_5xx_is_retried_and_provider_survives() {
    let provider = Http500ThenOkProvider::new(2); // two Http(500)s, then success
    let call_count = provider.call_count.clone();
    let config = ProviderConfig {
        max_attempts: 3,
        base_delay_ms: 1,
        ..Default::default()
    };
    let provider_manager = ProviderManager::from_provider(Arc::new(provider), config);

    let prompt = test_prompt();
    let result = provider_manager.translate(&prompt).await;
    assert!(result.is_ok());
    assert_eq!(result.unwrap().text, "Recovered");
    assert_eq!(
        *call_count.lock().unwrap(),
        3,
        "2 Http(500) failures + 1 success"
    );

    // The provider must have survived: the next call succeeds on the
    // first attempt (no recreation against the dropped-provider path).
    let result = provider_manager.translate(&prompt).await;
    assert!(result.is_ok());
    assert_eq!(*call_count.lock().unwrap(), 4);
}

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

// =====================================================================
// Provider-factory injection tests: the
// creation/recreation paths are exercised through an injected fake
// factory — no sockets, so these run under MIRI.
// =====================================================================

/// A provider that reports a fixed model listing when the manager probes
/// it, and answers translations with a fixed string.
struct EnumeratingProvider {
    listing: ModelListing,
}

impl EnumeratingProvider {
    fn models(models: Vec<String>) -> Self {
        Self {
            listing: ModelListing::Models(models),
        }
    }

    fn unreachable() -> Self {
        Self {
            listing: ModelListing::Unreachable,
        }
    }
}

#[async_trait::async_trait]
impl TranslateProvider for EnumeratingProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        Ok(TranslationResult {
            text: "Factory-made".to_string(),
            backend_timings: None,
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
    async fn check_model_availability(&self) -> ModelListing {
        self.listing.clone()
    }
}

/// Coordinates the manager last passed to the factory, so a test can assert
/// host/model/api_key propagation.
type FactoryCoords = (String, String, Option<String>);

/// A factory that counts its calls, records the last coordinates it was
/// given, and always returns the same provider.
struct RecordingFactory {
    call_count: Arc<AtomicUsize>,
    last_coords: Arc<Mutex<Option<FactoryCoords>>>,
    provider: Arc<dyn TranslateProvider>,
}

impl RecordingFactory {
    fn new(
        provider: Arc<dyn TranslateProvider>,
    ) -> (
        Arc<Self>,
        Arc<AtomicUsize>,
        Arc<Mutex<Option<FactoryCoords>>>,
    ) {
        let factory = Arc::new(Self {
            call_count: Arc::new(AtomicUsize::new(0)),
            last_coords: Arc::new(Mutex::new(None)),
            provider,
        });
        (
            factory.clone(),
            factory.call_count.clone(),
            factory.last_coords.clone(),
        )
    }
}

impl ProviderFactory for RecordingFactory {
    fn create(&self, host: &str, model: &str, api_key: Option<&str>) -> Arc<dyn TranslateProvider> {
        self.call_count.fetch_add(1, Ordering::Relaxed);
        *self.last_coords.lock().unwrap() = Some((
            host.to_string(),
            model.to_string(),
            api_key.map(String::from),
        ));
        Arc::clone(&self.provider)
    }
}

/// The provider slot starts empty, so the FIRST translate creates the
/// provider through the injected factory (one factory call for the
/// provider being committed, one for the throwaway availability probe) —
/// and the manager passes its own coordinates through verbatim.
#[tokio::test]
async fn test_factory_creates_provider_on_first_translate() {
    let provider = Arc::new(EnumeratingProvider::models(vec!["test-model".to_string()]));
    let (factory, call_count, last_coords) = RecordingFactory::new(provider);
    let config = ProviderConfig {
        max_attempts: 2,
        base_delay_ms: 1,
        ..Default::default()
    };
    let manager = ProviderManager::with_factory(
        "localhost:11434",
        "test-model",
        Some("secret-key"),
        config,
        factory,
    );

    let result = manager.translate(&test_prompt()).await;
    assert!(result.is_ok(), "expected Ok, got {:?}", result);
    assert_eq!(result.unwrap().text, "Factory-made");
    assert_eq!(
        call_count.load(Ordering::Relaxed),
        2,
        "provider + availability probe"
    );

    let (host, model, api_key) = last_coords.lock().unwrap().clone().unwrap();
    assert_eq!(host, "localhost:11434");
    assert_eq!(model, "test-model");
    assert_eq!(api_key, Some("secret-key".to_string()));

    // The provider is committed now: a second translate succeeds WITHOUT
    // any further factory call (no redundant recreation).
    let result = manager.translate(&test_prompt()).await;
    assert!(result.is_ok());
    assert_eq!(call_count.load(Ordering::Relaxed), 2);
}

/// When the factory's provider reports the backend as unreachable,
/// creation exhausts its attempts, surfaces the typed
/// `BackendError::Retryable` to the caller, and leaves the provider slot
/// EMPTY — so the next request retries creation from scratch.
#[tokio::test]
async fn test_creation_failure_surfaces_retryable_and_slot_stays_empty() {
    let provider = Arc::new(EnumeratingProvider::unreachable());
    let (factory, call_count, _last_coords) = RecordingFactory::new(provider);
    let config = ProviderConfig {
        max_attempts: 2,
        base_delay_ms: 1,
        ..Default::default()
    };
    let manager =
        ProviderManager::with_factory("localhost:11434", "test-model", None, config, factory);

    // 2 attempts x (provider + throwaway probe) = 4 factory calls.
    let result = manager.translate(&test_prompt()).await;
    assert!(
        matches!(result, Err(BackendError::Retryable(_))),
        "expected Retryable creation failure, got {:?}",
        result
    );
    assert_eq!(call_count.load(Ordering::Relaxed), 4);

    // The slot stayed empty: ping reports the typed empty-slot error
    // instead of pinging a (nonexistent) provider.
    let ping_err = manager.ping().await.unwrap_err();
    assert!(
        ping_err.to_string().contains("not initialized"),
        "slot must stay empty after failed creation, got: {}",
        ping_err
    );

    // The next request retries creation through the factory again
    // (another full attempt cycle).
    let result = manager.translate(&test_prompt()).await;
    assert!(matches!(result, Err(BackendError::Retryable(_))));
    assert_eq!(call_count.load(Ordering::Relaxed), 8);
}

/// `recheck_model_availability()` with an empty slot creates the provider
/// through the factory when the model is available.
#[tokio::test]
async fn test_recheck_creates_provider_from_empty_slot() {
    let provider = Arc::new(EnumeratingProvider::models(vec!["test-model".to_string()]));
    let (factory, call_count, _last_coords) = RecordingFactory::new(provider);
    let config = ProviderConfig {
        max_attempts: 2,
        base_delay_ms: 1,
        ..Default::default()
    };
    let manager =
        ProviderManager::with_factory("localhost:11434", "test-model", None, config, factory);

    // Sanity: fresh manager has an empty slot.
    assert!(manager.ping().await.is_err());

    manager
        .recheck_model_availability()
        .await
        .expect("recheck must succeed");
    assert_eq!(
        call_count.load(Ordering::Relaxed),
        3,
        "initial probe + provider + creation re-probe"
    );

    // The provider is in the slot now: ping succeeds and translation works
    // without any further creation.
    manager
        .ping()
        .await
        .expect("provider must be pingable after recheck");
    let before = call_count.load(Ordering::Relaxed);
    let result = manager.translate(&test_prompt()).await;
    assert!(result.is_ok());
    assert_eq!(
        call_count.load(Ordering::Relaxed),
        before,
        "no recreation on reuse"
    );
}

/// `recheck_model_availability()` with an empty slot and an unreachable
/// backend is a no-op: the slot stays empty (nothing to create).
#[tokio::test]
async fn test_recheck_leaves_slot_empty_when_backend_unreachable() {
    let provider = Arc::new(EnumeratingProvider::unreachable());
    let (factory, call_count, _last_coords) = RecordingFactory::new(provider);
    let config = ProviderConfig {
        max_attempts: 2,
        base_delay_ms: 1,
        ..Default::default()
    };
    let manager =
        ProviderManager::with_factory("localhost:11434", "test-model", None, config, factory);

    manager
        .recheck_model_availability()
        .await
        .expect("recheck reports Ok even when the backend is down");
    // Only the throwaway probe ran — no provider was created.
    assert_eq!(call_count.load(Ordering::Relaxed), 1);

    let ping_err = manager.ping().await.unwrap_err();
    assert!(
        ping_err.to_string().contains("not initialized"),
        "slot must stay empty, got: {}",
        ping_err
    );
}

/// When the factory's provider enumerates a list that does NOT contain the
/// requested model, creation fails immediately with the typed
/// `BackendError::ModelNotFound` (single attempt — model absence is not
/// retryable) and the slot stays empty.
#[tokio::test]
async fn test_creation_model_not_found_is_permanent_and_typed() {
    let provider = Arc::new(EnumeratingProvider::models(vec![
        "some-other-model".to_string(),
    ]));
    let (factory, call_count, _last_coords) = RecordingFactory::new(provider);
    let config = ProviderConfig {
        max_attempts: 2,
        base_delay_ms: 1,
        ..Default::default()
    };
    let manager =
        ProviderManager::with_factory("localhost:11434", "test-model", None, config, factory);

    let result = manager.translate(&test_prompt()).await;
    assert!(
        matches!(result, Err(BackendError::ModelNotFound(_))),
        "expected ModelNotFound, got {:?}",
        result
    );
    // Not retried: one attempt = provider + probe, then the typed error.
    assert_eq!(call_count.load(Ordering::Relaxed), 2);

    let ping_err = manager.ping().await.unwrap_err();
    assert!(
        ping_err.to_string().contains("not initialized"),
        "slot must stay empty, got: {}",
        ping_err
    );
}

// =====================================================================
// Process-wide budget sharing across concurrent requests: two separate
// translate() calls (two requests) against ONE manager share the ONE
// process-wide budget.
// =====================================================================

/// A provider that records how many translate() calls are in flight at
/// once (peak) and how many total ran: atomics incremented/decremented
/// around a short sleep, so two calls would be observably overlapping if
/// the budget didn't serialize them.
struct InFlightRecorderProvider {
    current: Arc<AtomicUsize>,
    peak: Arc<AtomicUsize>,
    total: Arc<AtomicUsize>,
}

impl InFlightRecorderProvider {
    fn new() -> (Arc<Self>, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let provider = Arc::new(Self {
            current: Arc::new(AtomicUsize::new(0)),
            peak: Arc::new(AtomicUsize::new(0)),
            total: Arc::new(AtomicUsize::new(0)),
        });
        (
            provider.clone(),
            provider.peak.clone(),
            provider.total.clone(),
        )
    }
}

#[async_trait::async_trait]
impl TranslateProvider for InFlightRecorderProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        let now = self.current.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(now, Ordering::SeqCst);
        self.total.fetch_add(1, Ordering::SeqCst);
        // Long enough that two calls WOULD overlap if the process-wide
        // budget (max_parallel = 1 in the test below) didn't serialize
        // them.
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        self.current.fetch_sub(1, Ordering::SeqCst);
        Ok(TranslationResult {
            text: "Serialized".to_string(),
            backend_timings: None,
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// Two CONCURRENT translate() calls against the same manager (i.e. two
/// requests) must share the ONE process-wide backend-call budget: with
/// `max_parallel: 1` they are strictly serialized — total calls 2, peak
/// in-flight 1. If the budget were per-request (or held across provider
/// creation / backoff waits) both calls could run at the same time and
/// the peak would be 2.
#[tokio::test]
async fn test_concurrent_requests_share_process_wide_budget() {
    let (provider, peak, total) = InFlightRecorderProvider::new();
    let config = ProviderConfig {
        max_parallel: 1,
        max_attempts: 1,
        base_delay_ms: 1,
        ..Default::default()
    };
    let manager = ProviderManager::from_provider(provider, config);

    let m1 = manager.clone();
    let m2 = manager.clone();
    let f1 = tokio::spawn(async move { m1.translate(&test_prompt()).await });
    let f2 = tokio::spawn(async move { m2.translate(&test_prompt()).await });

    let r1 = f1
        .await
        .expect("task 1 must not panic")
        .expect("translate 1 must succeed");
    let r2 = f2
        .await
        .expect("task 2 must not panic")
        .expect("translate 2 must succeed");
    assert_eq!(r1.text, "Serialized");
    assert_eq!(r2.text, "Serialized");
    assert_eq!(
        total.load(Ordering::SeqCst),
        2,
        "both requests must be translated"
    );
    assert_eq!(
        peak.load(Ordering::SeqCst),
        1,
        "the process-wide budget (max_parallel = 1) must serialize in-flight calls across requests"
    );
}
