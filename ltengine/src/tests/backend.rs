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
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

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

/// `RetryPolicy` owns the backoff curve: `base_delay_ms * 2^(attempt-1)`
/// with saturating math, clamped at 60 s — `attempt` is 1-indexed (the
/// attempt that just failed). Both guards matter: the clamp keeps a
/// generous `--retry-attempts` from queueing multi-hour delays, and the
/// saturating arithmetic keeps `2^(attempt-1)` from overflowing at
/// attempt >= 64 (a bare `2u64.pow(...)` would panic in debug builds).
#[test]
fn test_retry_policy_backoff_curve() {
    use crate::backend::RetryPolicy;

    let policy = RetryPolicy::from_config(&ProviderConfig {
        max_attempts: 5,
        base_delay_ms: 1000,
        ..Default::default()
    });
    assert_eq!(policy.max_attempts(), 5);
    assert_eq!(policy.delay_for_attempt(1), Duration::from_millis(1000));
    assert_eq!(policy.delay_for_attempt(2), Duration::from_millis(2000));
    assert_eq!(policy.delay_for_attempt(3), Duration::from_millis(4000));
    assert_eq!(policy.delay_for_attempt(4), Duration::from_millis(8000));
    // 1000 * 2^6 = 64_000 ms -> clamped at 60_000 ms.
    assert_eq!(policy.delay_for_attempt(7), Duration::from_millis(60_000));
    // A huge attempt count saturates instead of overflowing.
    assert_eq!(policy.delay_for_attempt(100), Duration::from_millis(60_000));
}

/// The backoff curve's saturation along the BASE-DELAY dimension (the
/// sibling test above pins it along the attempt dimension): a huge
/// `base_delay_ms` must clamp EVERY attempt at the 60 s ceiling via
/// the saturating math — never panicking (debug) or wrapping (release).
#[test]
fn test_retry_policy_backoff_curve_saturates_with_huge_base_delay() {
    use crate::backend::RetryPolicy;

    // base_delay_ms = u64::MAX: `base * 2^(attempt-1)` saturates to
    // u64::MAX from the very first attempt -> the 60 s clamp is the
    // answer for all of them (no overflow panic in debug, no silent
    // wrap in release).
    let policy = RetryPolicy::from_config(&ProviderConfig {
        max_attempts: 20,
        base_delay_ms: u64::MAX,
        ..Default::default()
    });
    for attempt in 1..=20 {
        assert_eq!(
            policy.delay_for_attempt(attempt),
            Duration::from_millis(60_000),
            "attempt {attempt} with base u64::MAX must clamp at 60 s"
        );
    }

    // A huge-but-representable base (10^12 ms ~= 31.7 years): even the
    // FIRST attempt's delay far exceeds the clamp, so every attempt
    // must answer the 60 s ceiling (and the doubling up to
    // 10^12 * 2^19 stays representable, so no overflow is even at
    // stake here — this pins the clamp path itself).
    let policy = RetryPolicy::from_config(&ProviderConfig {
        max_attempts: 20,
        base_delay_ms: 1_000_000_000_000,
        ..Default::default()
    });
    for attempt in 1..=20 {
        assert_eq!(
            policy.delay_for_attempt(attempt),
            Duration::from_millis(60_000),
            "attempt {attempt} with base 10^12 ms must clamp at 60 s"
        );
    }
}

/// `BackendBudget` floors the slot count at 1: a zero-slot budget would
/// deadlock every backend call behind it (`--max-parallel 0` or a
/// normalized-to-zero config must still permit calls).
#[tokio::test]
async fn test_backend_budget_floors_at_one_slot() {
    use crate::backend::BackendBudget;

    let budget = BackendBudget::new(0);
    let permit = budget.acquire().await.expect("one slot must be acquirable");
    drop(permit);
}

/// `BackendBudget::acquire` must map the semaphore's CLOSED state to
/// the typed `BackendError::Other("Backend call budget is closed")`
/// rather than hanging or panicking. The closed state is unreachable
/// in production (nothing ever closes the budget), so the test-only
/// `close_for_testing` seam forces it — this pins what `?`-propagation
/// produces at every budget call site if the semaphore ever reaches
/// that state (the `BackendError::Other` arm maps to a permanent 502
/// at the wire boundary, so the message must be exact).
#[tokio::test]
async fn test_backend_budget_closed_state_maps_to_other_error() {
    use crate::backend::BackendBudget;

    let budget = BackendBudget::new(1);
    budget.close_for_testing();
    let err = budget
        .acquire()
        .await
        .expect_err("acquire on a closed semaphore must fail immediately, not hang");
    assert!(
        matches!(
            err,
            BackendError::Other(ref msg) if msg == "Backend call budget is closed"
        ),
        "closed budget must map to Other(\"Backend call budget is closed\"), got {err:?}"
    );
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
    let result = provider_manager.translate(&prompt, None).await;
    assert!(result.is_ok());
    assert_eq!(result.unwrap().text, "Recovered");
    assert_eq!(
        *call_count.lock().unwrap(),
        3,
        "2 Http(500) failures + 1 success"
    );

    // The provider must have survived: the next call succeeds on the
    // first attempt (no recreation against the dropped-provider path).
    let result = provider_manager.translate(&prompt, None).await;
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
    let result = provider_manager.translate(&prompt, None).await;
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
        system: Some("system".into()),
        user: "Hello".to_string(),
        temperature: None,
        syntax: crate::prompt::TranslationSyntax::Default,
    };
    let result = provider_manager.translate(&prompt, None).await;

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
        system: Some("You are an expert linguist.".into()),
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
/// /health/backend distinguishes an EMPTY provider slot (provider not
/// yet initialized — still warming up, or dropped pending recreation)
/// from a dead backend: both stay HTTP 503 (LibreTranslate-compatible
/// consumers key off the status code), the body message carries the
/// distinction.
#[actix_web::test]
async fn test_health_backend_empty_slot_reports_not_yet_initialized() {
    use crate::endpoints::backend_health;

    // A freshly constructed manager has an EMPTY provider slot
    // (initialize() has not committed a provider yet): ping() fails
    // without any backend call, and the endpoint must report the
    // uninitialized state distinctly from the dead-backend state.
    let provider_manager = Arc::new(ProviderManager::new(
        "localhost:59999",
        "test-model",
        None,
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
    assert_eq!(body["backend"], "Backend not yet initialized");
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
    let result = provider_manager.translate(&prompt, None).await;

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
/// CANDIDATE provider through the injected factory (one factory call —
/// the candidate is probed in place, so the probed object IS the
/// committed object) — and the manager passes its own coordinates
/// through verbatim.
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

    let result = manager.translate(&test_prompt(), None).await;
    assert!(result.is_ok(), "expected Ok, got {:?}", result);
    assert_eq!(result.unwrap().text, "Factory-made");
    assert_eq!(
        call_count.load(Ordering::Relaxed),
        1,
        "one factory call per successful attempt — the candidate is probed in place"
    );

    let (host, model, api_key) = last_coords.lock().unwrap().clone().unwrap();
    assert_eq!(host, "localhost:11434");
    assert_eq!(model, "test-model");
    assert_eq!(api_key, Some("secret-key".to_string()));

    // The provider is committed now: a second translate succeeds WITHOUT
    // any further factory call (no redundant recreation).
    let result = manager.translate(&test_prompt(), None).await;
    assert!(result.is_ok());
    assert_eq!(call_count.load(Ordering::Relaxed), 1);
}

/// Arch F2: the creation chain probes the CANDIDATE directly — exactly
/// ONE `factory.create` call per successful attempt, and the provider
/// that ends up serving translations (i.e. the committed instance) is
/// the SAME instance whose `check_model_availability` was called.
/// Pre-fix, the chain constructed a SECOND, throwaway provider to probe
/// and committed the unprobed candidate instead.
struct CandidateProbeProvider {
    id: usize,
    /// Shared "which instance was probed" log: `check_model_availability`
    /// appends THIS instance's id when the manager calls it, so the test
    /// can see exactly which handed-out instance was probed.
    probed_ids: Arc<Mutex<Vec<usize>>>,
}

#[async_trait::async_trait]
impl TranslateProvider for CandidateProbeProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        Ok(TranslationResult {
            // The instance's id in the output: the test can tell WHICH
            // factory-created object actually served the translation
            // (i.e. which one was committed to the slot).
            text: format!("served-by-provider-{}", self.id),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
    async fn check_model_availability(&self) -> ModelListing {
        self.probed_ids.lock().unwrap().push(self.id);
        ModelListing::Models(vec!["test-model".to_string()])
    }
}

/// A factory that hands out DISTINCT provider instances (id 1, 2, 3,
/// ...) and counts every `create` call.
struct IdFactory {
    call_count: Arc<AtomicUsize>,
    next_id: AtomicUsize,
    /// Shared "which instance was probed" log handed to every provider
    /// this factory creates.
    probed_ids: Arc<Mutex<Vec<usize>>>,
}

impl IdFactory {
    fn new() -> (Arc<Self>, Arc<AtomicUsize>, Arc<Mutex<Vec<usize>>>) {
        let factory = Arc::new(Self {
            call_count: Arc::new(AtomicUsize::new(0)),
            next_id: AtomicUsize::new(0),
            probed_ids: Arc::new(Mutex::new(Vec::new())),
        });
        (
            factory.clone(),
            factory.call_count.clone(),
            factory.probed_ids.clone(),
        )
    }
}

impl ProviderFactory for IdFactory {
    fn create(
        &self,
        _host: &str,
        _model: &str,
        _api_key: Option<&str>,
    ) -> Arc<dyn TranslateProvider> {
        self.call_count.fetch_add(1, Ordering::Relaxed);
        let id = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        Arc::new(CandidateProbeProvider {
            id,
            probed_ids: Arc::clone(&self.probed_ids),
        })
    }
}

#[tokio::test]
async fn test_create_with_retry_probes_the_candidate_not_a_second_provider() {
    let (factory, call_count, probed_ids) = IdFactory::new();
    let config = ProviderConfig {
        max_attempts: 2,
        base_delay_ms: 1,
        ..Default::default()
    };
    let manager =
        ProviderManager::with_factory("localhost:11434", "test-model", None, config, factory);

    let result = manager
        .translate(&test_prompt(), None)
        .await
        .expect("creation + translation must succeed");

    // (a) Exactly ONE provider was constructed for the successful
    // attempt — the candidate is probed in place, so there is no second
    // "throwaway probe" construction.
    assert_eq!(
        call_count.load(Ordering::Relaxed),
        1,
        "one factory.create per successful attempt — the candidate is probed in place"
    );

    // The instance that served the translation (i.e. the COMMITTED one)
    // is provider #1 — the only one the factory ever handed out.
    assert_eq!(result.text, "served-by-provider-1");

    // (b) provider #1's own `check_model_availability` was the one the
    // manager called — the committed provider IS the probed provider
    // (pre-fix, a second instance's probe would have run instead and
    // #2 would appear in the log here).
    assert_eq!(
        *probed_ids.lock().unwrap(),
        vec![1],
        "the availability probe must have run on the committed instance"
    );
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

    // 2 attempts x one candidate (probed in place) = 2 factory calls.
    let result = manager.translate(&test_prompt(), None).await;
    assert!(
        matches!(result, Err(BackendError::Retryable(_))),
        "expected Retryable creation failure, got {:?}",
        result
    );
    assert_eq!(call_count.load(Ordering::Relaxed), 2);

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
    let result = manager.translate(&test_prompt(), None).await;
    assert!(matches!(result, Err(BackendError::Retryable(_))));
    assert_eq!(call_count.load(Ordering::Relaxed), 4);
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
        2,
        "recheck's throwaway pre-creation probe + the candidate (probed in place)"
    );

    // The provider is in the slot now: ping succeeds and translation works
    // without any further creation.
    manager
        .ping()
        .await
        .expect("provider must be pingable after recheck");
    let before = call_count.load(Ordering::Relaxed);
    let result = manager.translate(&test_prompt(), None).await;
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

    let result = manager.translate(&test_prompt(), None).await;
    assert!(
        matches!(result, Err(BackendError::ModelNotFound(_))),
        "expected ModelNotFound, got {:?}",
        result
    );
    // Not retried: one attempt = one candidate (probed in place), then
    // the typed error.
    assert_eq!(call_count.load(Ordering::Relaxed), 1);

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
    let f1 = tokio::spawn(async move { m1.translate(&test_prompt(), None).await });
    let f2 = tokio::spawn(async move { m2.translate(&test_prompt(), None).await });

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

// =====================================================================
// H1: the pipeline stop signal is honored INSIDE the retry chain, at the
// permit choke point — not only at the pipeline's entry side.
// =====================================================================

/// A sibling task failed while this task was queued/running: the manager
/// must NOT dispatch the backend call (checked after acquiring the
/// budget permit and before each backend call, and again after each
/// backoff sleep), and must report the typed `BackendError::Stopped`
/// sentinel instead of the provider's own error — so the pipeline keeps
/// the FIRST real failure as the user-facing error.
#[tokio::test]
async fn test_translate_stopped_flag_skips_backend_call_at_choke_point() {
    let provider = Arc::new(AlwaysRetryableProvider::new());
    let config = ProviderConfig {
        max_parallel: 2,    // B does not queue behind A's permit
        max_attempts: 5,    // pre-fix, B would have burned up to 5 backend calls
        base_delay_ms: 500, // wide window to raise the flag while A backs off
        ..Default::default()
    };
    let manager = ProviderManager::from_provider(provider.clone(), config);

    let flag = Arc::new(AtomicBool::new(false));

    // Task A: attempt 1 fails (always-retryable provider) → backs off 500ms.
    let flag_a = flag.clone();
    let m_a = manager.clone();
    let a = tokio::spawn(async move { m_a.translate(&test_prompt(), Some(&flag_a)).await });

    // Wait for A's first (and only expected) backend call, then raise the
    // flag — the "sibling failed" moment.
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while provider
            .call_count
            .load(std::sync::atomic::Ordering::SeqCst)
            < 1
        {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("A's first attempt must reach the backend");
    flag.store(true, std::sync::atomic::Ordering::Release);

    // Task B: acquires the permit, re-checks the flag at the choke point
    // → typed `Stopped` WITHOUT any backend call.
    let result_b = manager.translate(&test_prompt(), Some(&flag)).await;
    assert!(
        matches!(result_b, Err(BackendError::Stopped)),
        "B must be skipped at the permit choke point, got {result_b:?}"
    );

    // A, waking from backoff with the flag set, abandons its retry chain
    // with `Stopped` instead of burning attempt 2 against the backend.
    let result_a = a.await.expect("task A must not panic");
    assert!(
        matches!(result_a, Err(BackendError::Stopped)),
        "A must abandon its retry chain once the flag is set, got {result_a:?}"
    );

    assert_eq!(
        provider
            .call_count
            .load(std::sync::atomic::Ordering::SeqCst),
        1,
        "exactly ONE backend call may have happened (A's attempt 1): B and A's attempt 2 must both be skipped"
    );
}

// =====================================================================
// ML-7: the creation-guard wait is unbounded — the legacy hardcoded 2s
// timeout's spurious "another request is (re)creating the backend
// provider" failure shape is gone.
// =====================================================================

/// A provider whose availability probe is SLOW (~2.5s) and always
/// reports the backend as unreachable, so a single-attempt creation
/// chain outlasts the legacy 2s waiter timeout.
struct SlowProbeProvider;

#[async_trait::async_trait]
impl TranslateProvider for SlowProbeProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        unreachable!("the probe never gets to translation")
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
    async fn check_model_availability(&self) -> ModelListing {
        tokio::time::sleep(std::time::Duration::from_millis(2500)).await;
        ModelListing::Unreachable
    }
}

/// Two concurrent first-time `translate` calls against a dead backend:
/// task A holds the creation guard for ~2.5s (one slow probe, one
/// attempt). Task B must wait for the whole chain (unbounded wait) and
/// then fail with the SAME typed exhaustion error as A — NOT the legacy
/// spurious "another request is (re)creating the backend provider; try
/// again" that the old hardcoded 2s timeout manufactured at exactly the
/// moment a legitimate creation chain was still running.
#[tokio::test]
async fn test_creation_guard_wait_is_unbounded_no_spurious_busy_error() {
    let provider = Arc::new(SlowProbeProvider);
    let (factory, _call_count, _last_coords) = RecordingFactory::new(provider);
    let config = ProviderConfig {
        max_attempts: 1, // one probe per chain → chain duration ≈ probe duration
        base_delay_ms: 1,
        ..Default::default()
    };
    let manager = ProviderManager::with_factory("localhost:11434", "m", None, config, factory);

    let m1 = manager.clone();
    let m2 = manager.clone();
    let f1 = tokio::spawn(async move { m1.translate(&test_prompt(), None).await });
    let f2 = tokio::spawn(async move { m2.translate(&test_prompt(), None).await });

    let e1 = f1.await.unwrap().expect_err("dead backend");
    let e2 = f2.await.unwrap().expect_err("dead backend");
    assert!(matches!(e1, BackendError::Retryable(_)));
    assert!(
        matches!(e2, BackendError::Retryable(_))
            && e2.to_string().contains("Failed to create provider after"),
        "B must fail with the real creation-exhaustion error, got: {}",
        e2
    );
    assert!(
        !e2.to_string().contains("another request is (re)creating"),
        "the legacy spurious busy-error shape must be gone: {}",
        e2
    );
}

// =====================================================================
// H4: an enumeration endpoint answering 401 (our credentials are wrong)
// is a PERMANENT auth failure — it must bail out immediately with the
// typed `BackendError::Auth` error, never burn the retry chain, and never
// masquerade as "backend temporarily unavailable".
// =====================================================================

/// A provider whose model-enumeration probe reports the backend rejected
/// our credentials (the wire shape of a 401 on /v1/models or /api/tags).
struct UnauthenticatedListingProvider;

#[async_trait::async_trait]
impl TranslateProvider for UnauthenticatedListingProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        Ok(TranslationResult {
            text: "unreachable".to_string(),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
    async fn check_model_availability(&self) -> ModelListing {
        ModelListing::Unauthenticated
    }
}

/// A wrong `--backend-api-key` (401 on model enumeration) must fail
/// creation IMMEDIATELY with the typed `BackendError::Auth` error — one
/// attempt, zero backoff — and leave the provider slot empty.
#[tokio::test]
async fn test_unauthenticated_listing_fails_fast_with_auth_error() {
    let provider = Arc::new(UnauthenticatedListingProvider);
    let (factory, call_count, _last_coords) = RecordingFactory::new(provider);
    let config = ProviderConfig {
        max_attempts: 5,    // pre-fix this would have burned 5 attempts + backoff
        base_delay_ms: 500, // would have been ~1.5s of pure backoff on a permanent failure
        ..Default::default()
    };
    let manager =
        ProviderManager::with_factory("localhost:11434", "test-model", None, config, factory);

    let started = std::time::Instant::now();
    let err = manager
        .translate(&test_prompt(), None)
        .await
        .expect_err("auth failure");
    assert!(matches!(err, BackendError::Auth(_)), "got {err:?}");
    assert!(!err.is_retryable());
    assert_eq!(
        call_count.load(Ordering::Relaxed),
        1,
        "no retry chain may run on a 401 enumeration (one candidate, probed in place, single attempt)"
    );
    assert!(
        started.elapsed() < std::time::Duration::from_secs(2),
        "auth failure must bail out immediately (no backoff burns)"
    );

    // The provider slot stayed empty.
    let ping_err = manager.ping().await.unwrap_err();
    assert!(
        ping_err.to_string().contains("not initialized"),
        "slot must stay empty after an auth failure, got: {}",
        ping_err
    );

    // `recheck_model_availability()` on Unauthenticated is a no-op beyond
    // the throwaway probe: NO creation attempt (the operator must fix
    // --backend-api-key; burning factory calls would not help) and no
    // hard error reported.
    let factory_calls_before = call_count.load(Ordering::Relaxed);
    manager
        .recheck_model_availability()
        .await
        .expect("recheck reports Ok on Unauthenticated");
    assert_eq!(
        call_count.load(Ordering::Relaxed),
        factory_calls_before + 1,
        "recheck may run the throwaway probe but must NOT attempt creation"
    );
}

// =====================================================================
// ML-11: `shutdown()` wakes the rechecker's sleep promptly (Notify), so
// the spawned task terminates well under one interval.
// =====================================================================

/// `start_rechecker` + `shutdown()` must terminate the spawned task
/// promptly: with a 1-hour interval, a pre-fix flag-only shutdown would
/// have left the task parked in its sleep until the interval elapsed
/// (the flag was only read after the full interval). Now `shutdown()`
/// wakes the loop via `Notify` and the task exits well under the
/// interval.
#[tokio::test]
async fn test_rechecker_shutdown_exits_task_promptly() {
    let provider = Arc::new(EnumeratingProvider::models(vec!["test-model".to_string()]));
    let (factory, _call_count, _last_coords) = RecordingFactory::new(provider);
    let config = ProviderConfig {
        recheck_interval_secs: 3600, // 1 hour: any prompt exit is unambiguous
        max_attempts: 2,
        base_delay_ms: 1,
        ..Default::default()
    };
    let manager =
        ProviderManager::with_factory("localhost:11434", "test-model", None, config, factory);

    let handle = manager
        .start_rechecker()
        .expect("non-zero interval must spawn the rechecker task");
    // Give the task a moment to arm its first Notify waiter.
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;

    let started = std::time::Instant::now();
    manager.shutdown();
    tokio::time::timeout(std::time::Duration::from_secs(2), handle)
        .await
        .expect("rechecker task must exit promptly after shutdown() — it may not linger until the full interval")
        .expect("rechecker task must not panic");
    assert!(
        started.elapsed() < std::time::Duration::from_secs(2),
        "task exit must be prompt (Notify wake), not interval-bounded"
    );

    // Rechecking disabled (interval 0) spawns nothing.
    let disabled = ProviderConfig {
        recheck_interval_secs: 0,
        max_attempts: 2,
        base_delay_ms: 1,
        max_parallel: 2,
        timeout_secs: 120,
    };
    let (factory2, _, _) = RecordingFactory::new(Arc::new(EnumeratingProvider::models(vec![
        "test-model".to_string(),
    ])));
    let manager2 =
        ProviderManager::with_factory("localhost:11434", "test-model", None, disabled, factory2);
    assert!(manager2.start_rechecker().is_none());
}

// =====================================================================
// Permanent ping-failure lifecycle: a provider whose `ping()` fails
// with a NON-retryable error (the `--backend-api-key` rejected on the
// health-probe shape) must NOT be dropped by `ProviderManager::ping` —
// the health probe is OBSERVATION-ONLY. External health checkers poll
// `/health/backend` on a timer (often every second), so a "read-only"
// probe that silently dropped the provider as a side effect would let
// any poller tear down a working provider just because its ping was
// unhealthy. Provider drops on permanent failures happen on the
// translate path instead, so the slot's self-healing semantics are
// unchanged.
// =====================================================================

/// A provider whose `ping()` permanently fails with `BackendError::Auth`
/// while `translate()` works fine and model enumeration reports the
/// model available (so creation succeeds on the first attempt).
struct AuthPingProvider;

#[async_trait::async_trait]
impl TranslateProvider for AuthPingProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        Ok(TranslationResult {
            text: "translated".to_string(),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Err(BackendError::Auth(
            "HTTP 401 from backend health endpoint".to_string(),
        ))
    }
    async fn check_model_availability(&self) -> ModelListing {
        ModelListing::Models(vec!["test-model".to_string()])
    }
}

/// Permanent (non-retryable) ping failure is OBSERVATION-ONLY:
/// 1. cold `translate` creates the provider (one candidate construction,
///    probed in place = 1 factory call) and succeeds;
/// 2. `ping()` surfaces the provider's `Auth` error WITHOUT touching
///    the slot (no drop, regardless of the error's class);
/// 3. a second `ping()` SURFACES THE SAME `Auth` error AGAIN (not the
///    typed "not initialized" empty-slot error) — proof the provider
///    is still in the slot — and `is_initialized()` stays true;
/// 4. the next `translate` succeeds WITHOUT recreating the provider
///    (factory call count stays at 1).
#[tokio::test]
async fn test_permanent_ping_failure_is_observation_only_provider_stays_in_slot() {
    let provider = Arc::new(AuthPingProvider);
    let (factory, call_count, _coords) = RecordingFactory::new(provider);
    let config = ProviderConfig {
        max_attempts: 2,
        base_delay_ms: 1,
        ..Default::default()
    };
    let manager =
        ProviderManager::with_factory("localhost:11434", "test-model", None, config, factory);

    // 1. Cold start: creation chain succeeds, first translation goes
    //    through.
    let r = manager.translate(&test_prompt(), None).await;
    assert!(r.is_ok(), "first translate must succeed: {:?}", r.err());
    assert_eq!(
        call_count.load(Ordering::Relaxed),
        1,
        "one candidate construction, probed in place"
    );

    // 2. ping() surfaces the permanent Auth error WITHOUT dropping the
    //    provider.
    let ping_err = manager.ping().await;
    assert!(
        matches!(ping_err, Err(BackendError::Auth(_))),
        "ping must surface the provider's Auth error, got: {:?}",
        ping_err
    );

    // 3. The provider is STILL in the slot: a second ping() surfaces
    //    the provider's Auth error AGAIN — not the typed "not
    //    initialized" empty-slot error — and is_initialized() stays
    //    true.
    let ping_err2 = manager.ping().await;
    assert!(
        matches!(ping_err2, Err(BackendError::Auth(_))),
        "second ping must reach the still-occupied slot (the provider's Auth error again), got: {:?}",
        ping_err2
    );
    assert!(
        manager.is_initialized().await,
        "an observation-only ping must leave the slot occupied"
    );

    // 4. The next translate succeeds WITHOUT recreating the provider —
    //    the factory call count stays at 2 (no drop, no re-creation
    //    chain).
    let r2 = manager.translate(&test_prompt(), None).await;
    assert!(
        r2.is_ok(),
        "translate after a failing ping must reuse the provider and succeed: {:?}",
        r2.err()
    );
    assert_eq!(
        call_count.load(Ordering::Relaxed),
        1,
        "an observation-only ping must not force provider recreation"
    );
}

// =====================================================================
// `initialize()` failure lifecycle: a failed initial creation must
// leave the provider slot EMPTY (the server comes up anyway; the first
// request or the periodic rechecker recreates the provider later).
// =====================================================================

/// A failed initial creation (backend unreachable) must NOT fail
/// process startup and must leave the provider slot EMPTY — `ping()`
/// then reports the typed not-initialized error, and a later
/// `recheck_model_availability()` can still fill the slot once the
/// backend recovers (here simulated by the mock's static listing
/// changing state is not needed: the mock is unreachable for the whole
/// test, so only the empty-slot assertions apply).
#[tokio::test]
async fn test_initialize_failure_leaves_slot_empty_and_ping_reports_it() {
    let provider = Arc::new(EnumeratingProvider::unreachable());
    let (factory, call_count, _last_coords) = RecordingFactory::new(provider);
    let config = ProviderConfig {
        max_attempts: 2,
        base_delay_ms: 1,
        ..Default::default()
    };
    let manager =
        ProviderManager::with_factory("localhost:11434", "test-model", None, config, factory);

    // initialize() swallows the creation failure (startup must not fail
    // because the backend is not up yet).
    manager.initialize().await;

    assert!(
        !manager.is_initialized().await,
        "a failed initialization must leave the slot empty"
    );
    // 2 attempts x one candidate (probed in place) = 2 factory calls.
    assert_eq!(call_count.load(Ordering::Relaxed), 2);

    // The slot-empty state is observable through ping(): the typed
    // not-initialized error, with no provider call behind it.
    let ping_err = manager.ping().await.unwrap_err();
    assert!(
        ping_err.to_string().contains("not initialized"),
        "ping against an un-initialized slot must report the typed empty-slot error, got: {}",
        ping_err
    );

    // And through the health probe (which must not cache the
    // empty-slot outcome either — see the probe tests below).
    let probe_err = manager.health_probe().await.unwrap_err();
    assert!(
        probe_err.to_string().contains("not initialized"),
        "health_probe against an empty slot must report the typed empty-slot error, got: {}",
        probe_err
    );
}

// =====================================================================
// /health/backend probe hardening: single-flight + last-result
// caching (`health_probe`). Against a degraded backend every probe
// burns up to `--backend-timeout` seconds, so N pollers used to pile
// up N concurrent multi-minute probes — connection/FD/worker
// exhaustion at exactly the moment the operator is polling hardest.
// Now at most ONE probe is ever in flight, and callers arriving
// within the TTL window receive the cached outcome without any
// backend call.
// =====================================================================

/// A provider that counts its `ping()` calls and sleeps inside the
/// probe, so concurrent probes would observably overlap (and pile up)
/// if single-flight were missing. The probe always fails with a
/// retryable error (the degraded-backend shape the hardening targets).
struct SlowFailingPingProvider {
    ping_calls: Arc<AtomicUsize>,
}

#[async_trait::async_trait]
impl TranslateProvider for SlowFailingPingProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        Ok(TranslationResult {
            text: "n/a".to_string(),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        self.ping_calls.fetch_add(1, Ordering::SeqCst);
        // Long enough that five concurrent probes WOULD all be in
        // flight at once without single-flight serialization.
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        Err(BackendError::Retryable("backend dead (probe)".to_string()))
    }
    async fn check_model_availability(&self) -> ModelListing {
        ModelListing::Models(vec!["test-model".to_string()])
    }
}

/// Five CONCURRENT health probes against a 300ms-slow failing provider
/// must trigger exactly ONE provider.ping(): the first caller runs the
/// probe; the other four WAIT on the single-flight lock and then read
/// the just-cached outcome instead of issuing their own backend
/// probes. (Pre-fix, all five would have piled up as five concurrent
/// multi-second probes.)
#[tokio::test]
async fn test_health_probe_single_flight_serializes_concurrent_pollers() {
    let ping_calls = Arc::new(AtomicUsize::new(0));
    let provider = Arc::new(SlowFailingPingProvider {
        ping_calls: ping_calls.clone(),
    });
    let config = ProviderConfig::default();
    let manager = ProviderManager::from_provider(provider, config);

    let futures = (0..5)
        .map(|_| {
            let m = manager.clone();
            async move { m.health_probe().await }
        })
        .collect::<Vec<_>>();
    let results = futures::future::join_all(futures).await;

    // Every caller observes the same failing outcome (the probe's
    // error, served live or from the fresh cache — either way typed
    // Retryable).
    for r in &results {
        assert!(
            matches!(r, Err(BackendError::Retryable(_))),
            "every caller must observe the probe's Retryable error, got {:?}",
            r
        );
    }
    assert_eq!(
        ping_calls.load(Ordering::SeqCst),
        1,
        "at most ONE provider probe may run: the other four callers must wait for it and read the cached outcome"
    );
}

/// Callers arriving within the last-result TTL window receive the
/// cached outcome WITHOUT any backend call — the probe frequency is
/// capped at one per TTL regardless of poller count.
#[tokio::test]
async fn test_health_probe_serves_cached_outcome_within_ttl_without_backend_call() {
    let ping_calls = Arc::new(AtomicUsize::new(0));
    let provider = Arc::new(SlowFailingPingProvider {
        ping_calls: ping_calls.clone(),
    });
    let config = ProviderConfig::default();
    let manager = ProviderManager::from_provider(provider, config);

    // First probe runs for real (one backend call).
    let first = manager.health_probe().await;
    assert!(matches!(first, Err(BackendError::Retryable(_))));
    assert_eq!(ping_calls.load(Ordering::SeqCst), 1);

    // The next several callers arrive well within the TTL window:
    // served from the cache, zero additional backend calls.
    for _ in 0..3 {
        let r = manager.health_probe().await;
        assert!(
            matches!(r, Err(BackendError::Retryable(_))),
            "the cached outcome must be the probe's own error, got {:?}",
            r
        );
    }
    assert_eq!(
        ping_calls.load(Ordering::SeqCst),
        1,
        "callers within the TTL window must be served from the cache, not re-probed"
    );
}

/// An EMPTY-slot probe outcome is NEVER cached: the empty-slot short-
/// circuit is instantaneous and always reflects the CURRENT slot
/// state, so caching it would mislabel the state once a provider is
/// created within the TTL window ("not yet initialized" served to
/// callers against a freshly-healthy backend). This test fills the
/// slot mid-window through `recheck_model_availability()` (the mock's
/// static listing needs no network) and asserts the next probe
/// reports the live state — Ok, not the stale empty-slot error.
#[tokio::test]
async fn test_health_probe_empty_slot_outcome_is_never_cached() {
    let provider = Arc::new(EnumeratingProvider::models(vec!["test-model".to_string()]));
    let (factory, _call_count, _last_coords) = RecordingFactory::new(provider);
    let config = ProviderConfig {
        max_attempts: 1,
        base_delay_ms: 1,
        ..Default::default()
    };
    let manager =
        ProviderManager::with_factory("localhost:11434", "test-model", None, config, factory);

    // Empty slot: the probe short-circuits with the typed error and
    // the outcome must NOT enter the cache.
    let empty_probe = manager.health_probe().await;
    assert!(
        empty_probe
            .as_ref()
            .err()
            .is_some_and(|e| e.to_string().contains("not initialized")),
        "empty-slot probe must report the typed not-initialized error, got {:?}",
        empty_probe
    );

    // Fill the slot (recheck commits the mock provider; its ping
    // succeeds).
    manager
        .recheck_model_availability()
        .await
        .expect("recheck must succeed against the mock listing");
    assert!(manager.is_initialized().await);

    // Still inside the TTL window: the probe must report the LIVE
    // state (provider present → successful ping), not a stale
    // cached "not initialized".
    let live_probe = manager.health_probe().await;
    assert!(
        live_probe.is_ok(),
        "a freshly-created provider must report reachable immediately — the empty-slot outcome may never be cached, got {:?}",
        live_probe
    );
}

/// The ENDPOINT is wired to the cached probe: two sequential
/// `GET /health/backend` polls within the TTL window trigger exactly
/// ONE provider ping (the second poll is served from the probe
/// cache). Pre-fix the endpoint called `ping()` directly, so every
/// poll burned a full backend probe.
#[actix_web::test]
async fn test_health_backend_endpoint_reuses_probe_result_within_ttl() {
    use crate::endpoints::backend_health;

    let ping_calls = Arc::new(AtomicUsize::new(0));
    let provider = Arc::new(PingCountProvider {
        ping_calls: ping_calls.clone(),
    });
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider,
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(provider_manager))
            .service(backend_health),
    )
    .await;

    for _ in 0..2 {
        let req = actix_test::TestRequest::get()
            .uri("/health/backend")
            .to_request();
        let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
        assert_eq!(resp["status"], "ok");
    }
    assert_eq!(
        ping_calls.load(Ordering::SeqCst),
        1,
        "the second poll within the TTL window must be served from the probe cache"
    );
}

/// A provider that counts its `ping()` calls and always succeeds (the
/// endpoint-level caching test needs a healthy backend shape).
struct PingCountProvider {
    ping_calls: Arc<AtomicUsize>,
}

#[async_trait::async_trait]
impl TranslateProvider for PingCountProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        Ok(TranslationResult {
            text: "n/a".to_string(),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        self.ping_calls.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
    async fn check_model_availability(&self) -> ModelListing {
        ModelListing::Models(vec!["test-model".to_string()])
    }
}

// =====================================================================
// Stop-signal-through-provider-acquisition: a task PARKED behind a
// failing creation chain must bail out with the typed
// `BackendError::Stopped` sentinel once the sibling's failure raises
// the flag — NOT burn its own full redundant creation chain against
// the still-empty slot (pre-fix, every waiter serialized on the
// creation guard and re-ran the whole bounded chain, so an N-text
// batch against a dead backend could burn (N-1) full creation chains
// after the request was already doomed).
// =====================================================================

/// A provider whose availability probe is SLOW (~300ms) and always
/// reports the backend as unreachable — the guard-holder's creation
/// chain outlasts the window in which the test raises the stop flag.
struct SlowFailingProbeProvider;

#[async_trait::async_trait]
impl TranslateProvider for SlowFailingProbeProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        unreachable!("the probe never gets to translation")
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
    async fn check_model_availability(&self) -> ModelListing {
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        ModelListing::Unreachable
    }
}

/// Task A holds the creation guard while its (slow, failing) creation
/// chain runs; task B queues behind the guard. When A's chain fails
/// and the pipeline stop flag is raised (the sibling-failure moment),
/// B must acquire the guard, see the still-empty slot AND the raised
/// flag, and return the typed `Stopped` sentinel WITHOUT running its
/// own creation chain — so the doomed request's remaining texts drain
/// immediately instead of each burning a full `max_attempts` ×
/// (probe + backoff) chain.
#[tokio::test]
async fn test_stopped_flag_bails_waiters_behind_failing_creation_chain() {
    let provider = Arc::new(SlowFailingProbeProvider);
    let (factory, call_count, _last_coords) = RecordingFactory::new(provider);
    let config = ProviderConfig {
        max_attempts: 1, // one probe per chain → chain duration ≈ probe duration
        base_delay_ms: 1,
        ..Default::default()
    };
    let manager = ProviderManager::with_factory("localhost:11434", "m", None, config, factory);

    let flag = Arc::new(AtomicBool::new(false));

    // Task A: acquires the creation guard and starts its slow failing
    // chain (one factory call — the candidate, probed in place).
    let flag_a = flag.clone();
    let m_a = manager.clone();
    let a = tokio::spawn(async move { m_a.translate(&test_prompt(), Some(&flag_a)).await });

    // Task B: empty slot + flag still unset → passes the entry-side
    // stop check and queues behind the creation guard.
    let flag_b = flag.clone();
    let m_b = manager.clone();
    let b = tokio::spawn(async move { m_b.translate(&test_prompt(), Some(&flag_b)).await });

    // Give B time to queue behind the guard, then raise the flag —
    // the "sibling failed" moment (in production the sibling that
    // actually failed sets the flag in the pipeline's error path).
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    flag.store(true, Ordering::Release);

    // A's chain exhausts (one slow probe, one attempt) and surfaces
    // the typed Retryable exhaustion error.
    let result_a = a.await.expect("task A must not panic");
    assert!(
        matches!(result_a, Err(BackendError::Retryable(_))),
        "A must fail with the real creation-exhaustion error, got {:?}",
        result_a
    );

    // B acquires the guard after A releases it, sees the still-empty
    // slot AND the raised flag → typed Stopped, NO backend work.
    let result_b = b.await.expect("task B must not panic");
    assert!(
        matches!(result_b, Err(BackendError::Stopped)),
        "B must bail out with the typed Stopped sentinel, got {:?}",
        result_b
    );

    // Exactly A's chain ran: 1 factory call (the candidate, probed in
    // place). If B had burned its own redundant chain, the count
    // would be 2.
    assert_eq!(
        call_count.load(Ordering::Relaxed),
        1,
        "only A's creation chain may have run — B must not pay for a redundant chain"
    );

    // B's bail-out did not create a provider: the slot stayed empty.
    let ping_err = manager.ping().await.unwrap_err();
    assert!(
        ping_err.to_string().contains("not initialized"),
        "the slot must stay empty after the bailed-out waiter, got: {}",
        ping_err
    );
}

// =====================================================================
// Architecture Major-2: ALL provider-creation entry points serialize
// through the creation guard — concurrently running `initialize()` +
// `recheck_model_availability()` + a cold `translate()` against an
// empty slot must cost at most ONE creation chain's worth of factory
// work (pre-fix, the unguarded warmup/recheck chains ran in parallel
// with the guarded translate-path chain).
// =====================================================================

/// A provider whose availability probe is SLOW (~50ms) and reports the
/// requested model as available, so every creation chain succeeds on
/// attempt 1 and the guard holder visibly holds the guard across the
/// whole probe window.
struct SlowAvailableProvider;

#[async_trait::async_trait]
impl TranslateProvider for SlowAvailableProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        Ok(TranslationResult {
            text: "Guarded".to_string(),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
    async fn check_model_availability(&self) -> ModelListing {
        // Wide enough that all three entry points observably overlap
        // inside (or queued behind) the guard window.
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        ModelListing::Models(vec!["test-model".to_string()])
    }
}

/// With EVERY creation entry point behind the creation guard
/// (`create_provider`), concurrently running `initialize()` +
/// `recheck_model_availability()` + a cold `translate()` against an
/// empty slot costs AT MOST 2 factory creations:
///
///   * the ONE full creation chain that actually ran (one candidate,
///     probed in place = 1 factory creation), run by whichever entry
///     point got the guard first, plus
///   * recheck's own throwaway pre-creation probe (1 factory
///     creation) — its slot-first check sees the empty slot before
///     anyone has committed.
///
/// Every other entry point finds the committed provider through
/// `create_provider`'s post-acquire double-check and adopts it WITHOUT
/// running its own chain.
///
/// WITHOUT the fix (`initialize()` / `recheck_model_availability()`
/// calling `create_with_retry()` directly, unguarded), the warmup
/// chain and the recheck chain both run fully in parallel (2 factory
/// creations) on top of recheck's throwaway probe — at least 3 factory
/// creations total — and a cold `translate()` arriving early would
/// burn yet another full chain behind the translate-path guard, which
/// the unguarded chains never took. The `<= 2` assertion therefore
/// deterministically separates fixed from broken.
#[tokio::test]
async fn test_initialize_recheck_and_translate_share_one_creation_chain() {
    let provider = Arc::new(SlowAvailableProvider);
    let (factory, call_count, _last_coords) = RecordingFactory::new(provider);
    let config = ProviderConfig {
        max_attempts: 2,
        base_delay_ms: 1,
        ..Default::default()
    };
    let manager = Arc::new(ProviderManager::with_factory(
        "localhost:11434",
        "test-model",
        None,
        config,
        factory,
    ));

    // All three creation entry points race against an EMPTY slot:
    // startup warmup (spawned), periodic recheck (spawned), and a cold
    // first-use translate (awaited on this task).
    let m_init = manager.clone();
    let init_task = tokio::spawn(async move { m_init.initialize().await });
    let m_recheck = manager.clone();
    let recheck_task = tokio::spawn(async move {
        m_recheck
            .recheck_model_availability()
            .await
            .expect("recheck must succeed against the mock listing")
    });

    let result = manager
        .translate(&test_prompt(), None)
        .await
        .expect("cold translate must succeed");
    assert_eq!(result.text, "Guarded");

    init_task.await.expect("initialize task must not panic");
    recheck_task.await.expect("recheck task must not panic");

    // At most ONE full creation chain (1 factory creation) plus
    // recheck's throwaway pre-creation probe (1 factory creation).
    // Without the guard at all three entry points, the warmup and
    // recheck chains would both run fully in parallel: >= 3 factory
    // creations.
    assert!(
        call_count.load(Ordering::Relaxed) <= 2,
        "at most one creation chain's worth of factory work is allowed (candidate + recheck's throwaway probe = 2), got {}",
        call_count.load(Ordering::Relaxed)
    );

    // The slot is occupied by the end: the provider was committed by
    // whichever entry point ran the chain, and a follow-up translate
    // succeeds WITHOUT any further factory call.
    assert!(
        manager.is_initialized().await,
        "the slot must be occupied after the race settles"
    );
    let before = call_count.load(Ordering::Relaxed);
    let r2 = manager
        .translate(&test_prompt(), None)
        .await
        .expect("warm translate must succeed");
    assert_eq!(r2.text, "Guarded");
    assert_eq!(
        call_count.load(Ordering::Relaxed),
        before,
        "an occupied slot must not trigger any further creation"
    );
}
