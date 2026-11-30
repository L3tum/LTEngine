//! Pluggable translation backends.
//!
//! Provides a `TranslateProvider` trait with an implementation that speaks the
//! OpenAI-compatible `/chat/completions` API (Ollama, vLLM, llama.cpp server, etc.).
//!
//! Supports configurable retry logic with exponential backoff and periodic
//! re-checking of model availability.
//!
//! Errors use the typed [`BackendError`] (not an `anyhow::Error` bag): the
//! retry decision is made on the variant, so a retryable failure can never
//! be silently reclassified by a `.context()` wrap or a foreign error type.

use reqwest::Client;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::sync::{RwLock, Semaphore};
use tokio::time::sleep;

use crate::prompt::Prompt;

/// Result of checking model availability on the backend.
enum ModelAvailability {
    /// Backend is reachable and the requested model is available.
    Available,
    /// Backend is reachable but model enumeration failed (assume available).
    EnumerationFailed,
    /// Backend is reachable but model is not in the available list.
    ModelNotFound(Vec<String>),
    /// Backend is completely unreachable.
    Unreachable,
}

pub(crate) mod openai;
pub use openai::{BackendTimings, ModelListing, OpenAiProvider, TranslationResult};

/// An error from the backend that carries an HTTP status code or a
/// classification that determines retryability.
#[derive(Debug)]
pub enum BackendError {
    /// Backend returned an HTTP error status. Retryable when the status is
    /// a server error (5xx) or a request timeout (408) / rate limit (429);
    /// permanent for other client errors (401, 404, ...).
    Http(u16),
    /// Model is not available on the backend (should return 404). Not retryable.
    ModelNotFound(String),
    /// Network-level or timeout error that can be retried (connection refused, timeout, etc.).
    Retryable(String),
    /// Any failure that is neither a known HTTP status nor classified as
    /// retryable (empty responses, JSON parse failures, unexpected client
    /// errors). Treated as permanent by the retry loop.
    Other(String),
}

impl BackendError {
    /// Returns `true` if this error is transient and should be retried.
    pub fn is_retryable(&self) -> bool {
        match self {
            // Server errors and request timeouts/rate limits are transient by
            // definition: an LLM inference server may be busy loading a model,
            // mid OOM-restart, or rate-limiting — all of which clear on their
            // own. Other client errors (4xx) are permanent.
            BackendError::Http(status) => *status >= 500 || *status == 408 || *status == 429,
            BackendError::Retryable(_) => true,
            _ => false,
        }
    }
}

impl std::fmt::Display for BackendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BackendError::Http(status_code) => write!(f, "Backend HTTP error {}", status_code),
            BackendError::ModelNotFound(msg) => write!(f, "{}", msg),
            BackendError::Retryable(msg) => write!(f, "{}", msg),
            BackendError::Other(msg) => write!(f, "{}", msg),
        }
    }
}

impl std::error::Error for BackendError {}

/// Configuration for provider creation and retry behavior.
#[derive(Clone)]
pub struct ProviderConfig {
    /// Maximum number of retry attempts for provider creation and translation requests.
    pub max_attempts: usize,
    /// Base delay in milliseconds for exponential backoff (e.g., 500ms, 1s, 2s).
    pub base_delay_ms: u64,
    /// Interval in seconds for periodic model availability rechecks.
    /// Set to 0 to disable periodic rechecking.
    pub recheck_interval_secs: u64,
    /// Process-wide cap on in-flight backend LLM calls. Every backend
    /// round-trip — translation chunks, batch texts, detection calls —
    /// serializes through this one budget for the whole server, so N
    /// concurrent /translate requests share it and a stuck backend cannot
    /// be amplified by fan-out.
    ///
    /// A permit covers ONLY the in-flight backend call itself: provider
    /// creation (reachability probing) runs without a permit, and the
    /// permit is dropped before any backoff wait between retries.
    pub max_parallel: usize,
    /// Per-request timeout for backend HTTP calls (seconds). Bounds a hung
    /// backend so one call (and its retries) cannot hold a budget permit
    /// forever. 0 disables the per-call timeout (mirrors
    /// `--request-deadline 0`).
    pub timeout_secs: u64,
}

impl Default for ProviderConfig {
    fn default() -> Self {
        ProviderConfig {
            max_attempts: 5,
            base_delay_ms: 1000,
            recheck_interval_secs: 30,
            max_parallel: 2,
            timeout_secs: 120,
        }
    }
}

/// A backend that can translate text via a rendered prompt.
#[async_trait::async_trait]
pub trait TranslateProvider: Send + Sync {
    /// Translate using the given prompt, returning the model's response with
    /// optional backend timing information.
    async fn translate(&self, prompt: &Prompt) -> Result<TranslationResult, BackendError>;

    /// Quick connectivity check without consuming a translation.
    /// Returns Ok(()) if the backend is reachable.
    async fn ping(&self) -> Result<(), BackendError>;

    /// Enumerate the backend's models (or probe reachability) without
    /// consuming a translation.
    ///
    /// Provider creation and periodic rechecks call this on a freshly
    /// created provider to verify the requested model before committing it
    /// to the provider slot. The default reports "reachable, availability
    /// unknown" — the manager then assumes the model is available. Providers
    /// without an enumeration endpoint (a fixed chat URL, for example) can
    /// keep the default; providers that can enumerate should override it.
    async fn check_model_availability(&self) -> ModelListing {
        ModelListing::Reachable
    }
}

/// Constructs [`TranslateProvider`] instances on behalf of a
/// [`ProviderManager`].
///
/// The manager calls [`create`](Self::create) every time it needs to
/// (re)create a provider: on first use, after a permanent error or an
/// exhausted retry dropped the provider, and on periodic recheck. Implementors
/// are shared across concurrent tasks, hence `Send + Sync`.
///
/// The production default is [`OpenAiProviderFactory`]; tests (and any
/// non-OpenAI backend) can supply their own implementation via
/// [`ProviderManager::with_factory`].
pub trait ProviderFactory: Send + Sync {
    /// Create a provider for the given backend coordinates.
    ///
    /// `host` is the inference server address (e.g. `localhost:11434`),
    /// `model` the model id passed to the backend, and `api_key` an
    /// optional bearer token sent to the backend. The per-call HTTP
    /// timeout is deliberately NOT a create parameter: it is baked into
    /// the factory's own shared client at construction time (see
    /// [`OpenAiProviderFactory::new`]), so every provider the factory
    /// creates obeys the same `--backend-timeout` value.
    fn create(&self, host: &str, model: &str, api_key: Option<&str>) -> Arc<dyn TranslateProvider>;
}

/// The production [`ProviderFactory`]: constructs [`OpenAiProvider`]s that
/// speak the OpenAI-compatible `/chat/completions` API (Ollama, vLLM,
/// llama.cpp server, etc.).
///
/// The shared HTTP client is built ONCE, at factory construction, from the
/// manager's `--backend-timeout` value and handed to every provider this
/// factory creates (cloning a `reqwest::Client` is cheap — it is an `Arc`
/// over the connection pool). Building the client at manager startup makes
/// it a single source of truth instead of "first provider constructed
/// wins": an `OnceLock` shared client used to silently ignore the timeout
/// of every provider built after the first. Sharing the client also keeps
/// warm keep-alive/TLS state alive across provider recreations: provider
/// drops and rechecks no longer discard a brand-new cold connection pool
/// every cycle.
#[derive(Debug)]
pub struct OpenAiProviderFactory {
    client: Client,
}

impl OpenAiProviderFactory {
    /// Build the factory's shared HTTP client from the per-call timeout.
    ///
    /// `timeout_secs == 0` means NO per-call timeout (mirrors
    /// `--request-deadline 0`); otherwise every backend HTTP call is
    /// bounded by `timeout_secs` seconds (connection + full response).
    /// The 5-second connect timeout applies in both cases.
    pub fn new(timeout_secs: u64) -> Self {
        let mut builder = Client::builder().connect_timeout(Duration::from_secs(5));
        if timeout_secs > 0 {
            builder = builder.timeout(Duration::from_secs(timeout_secs));
        }
        Self {
            client: builder.build().expect("Failed to build HTTP client"),
        }
    }
}

impl ProviderFactory for OpenAiProviderFactory {
    fn create(&self, host: &str, model: &str, api_key: Option<&str>) -> Arc<dyn TranslateProvider> {
        Arc::new(OpenAiProvider::new(
            host,
            model,
            api_key,
            self.client.clone(),
        ))
    }
}

/// A wrapper around a `TranslateProvider` that supports retry logic and periodic
/// model availability rechecking. If the provider becomes unreachable, subsequent
/// requests will attempt to recreate it (once the backend comes back online).
///
/// Uses a creation guard to prevent thundering herd problems when multiple requests
/// arrive simultaneously with no provider available.
#[derive(Clone)]
pub struct ProviderManager {
    provider: Arc<RwLock<Option<Arc<dyn TranslateProvider>>>>,
    creation_guard: Arc<tokio::sync::Mutex<()>>,
    host: String,
    model: String,
    api_key: Option<String>,
    config: ProviderConfig,
    shutdown_flag: Arc<AtomicBool>,
    /// Process-wide backend-call budget (see `ProviderConfig::max_parallel`).
    budget: Arc<Semaphore>,
    /// Constructs providers for creation/recreation. Production code uses
    /// [`OpenAiProviderFactory`]; tests inject fakes via
    /// [`ProviderManager::with_factory`].
    factory: Arc<dyn ProviderFactory>,
}

impl ProviderManager {
    /// Create a new `ProviderManager` that will manage the provider lifecycle.
    ///
    /// Uses the production [`OpenAiProviderFactory`]; tests that need to
    /// exercise the creation path without a live backend use
    /// [`ProviderManager::with_factory`] instead.
    pub fn new(host: &str, model: &str, api_key: Option<&str>, config: ProviderConfig) -> Self {
        // The factory's shared client is built from the per-call timeout
        // BEFORE `config` is normalized below (and moved into the struct).
        let timeout_secs = config.timeout_secs;
        let config = ProviderConfig {
            max_parallel: config.max_parallel.max(1),
            ..config
        };
        Self {
            provider: Arc::new(RwLock::new(None)),
            creation_guard: Arc::new(tokio::sync::Mutex::new(())),
            host: host.to_string(),
            model: model.to_string(),
            api_key: api_key.map(String::from),
            budget: Arc::new(Semaphore::new(config.max_parallel)),
            config,
            shutdown_flag: Arc::new(AtomicBool::new(false)),
            factory: Arc::new(OpenAiProviderFactory::new(timeout_secs)),
        }
    }

    /// Create a manager around a supplied provider for tests.
    ///
    /// The provider is already in the slot, so the factory (the production
    /// [`OpenAiProviderFactory`]) only matters if a test drops the provider
    /// and exercises a recreation path.
    #[cfg(test)]
    pub fn from_provider(provider: Arc<dyn TranslateProvider>, config: ProviderConfig) -> Self {
        Self {
            provider: Arc::new(RwLock::new(Some(provider))),
            creation_guard: Arc::new(tokio::sync::Mutex::new(())),
            host: String::new(),
            model: String::new(),
            api_key: None,
            budget: Arc::new(Semaphore::new(config.max_parallel.max(1))),
            config,
            shutdown_flag: Arc::new(AtomicBool::new(false)),
            // The value is irrelevant for mock-based tests: the provider
            // is already in the slot, so the factory (and its client)
            // only matter if a test drops the provider and exercises a
            // recreation path against a real backend.
            factory: Arc::new(OpenAiProviderFactory::new(120)),
        }
    }

    /// Create a manager with an injected [`ProviderFactory`], for tests that
    /// exercise the creation/recreation paths (first-use creation, creation
    /// failure, periodic-recheck creation) without a live backend socket.
    ///
    /// The provider slot starts EMPTY — the first `translate` or
    /// `recheck_model_availability` triggers creation through `factory`.
    #[cfg(test)]
    pub fn with_factory(
        host: &str,
        model: &str,
        api_key: Option<&str>,
        config: ProviderConfig,
        factory: Arc<dyn ProviderFactory>,
    ) -> Self {
        let config = ProviderConfig {
            max_parallel: config.max_parallel.max(1),
            ..config
        };
        Self {
            provider: Arc::new(RwLock::new(None)),
            creation_guard: Arc::new(tokio::sync::Mutex::new(())),
            host: host.to_string(),
            model: model.to_string(),
            api_key: api_key.map(String::from),
            budget: Arc::new(Semaphore::new(config.max_parallel)),
            config,
            shutdown_flag: Arc::new(AtomicBool::new(false)),
            factory,
        }
    }

    /// Check if the backend is reachable and the model is available.
    /// Returns a detailed status so the caller can decide what to do.
    ///
    /// The probe uses a throwaway provider from the injected factory — the
    /// manager never assumes a concrete provider type here.
    async fn check_model_available(&self) -> ModelAvailability {
        let test_provider = self
            .factory
            .create(&self.host, &self.model, self.api_key.as_deref());
        match test_provider.check_model_availability().await {
            openai::ModelListing::Models(models) => {
                if models
                    .iter()
                    .any(|m| m == &self.model || m.starts_with(&format!("{}:", self.model)))
                {
                    ModelAvailability::Available
                } else {
                    // Authoritative list (possibly empty — a fresh backend
                    // with no models pulled): report ModelNotFound so the
                    // client gets the documented "Available models: [...]"
                    // message instead of discovering the missing model at
                    // chat time (generic 404 + provider drop/recreate loop).
                    ModelAvailability::ModelNotFound(models)
                }
            }
            openai::ModelListing::Reachable => {
                // Backend reachable but no enumeration endpoint responded
                // in a recognizable shape — assume available.
                ModelAvailability::EnumerationFailed
            }
            openai::ModelListing::Unreachable => ModelAvailability::Unreachable,
        }
    }

    /// Start periodic rechecking of the model availability.
    /// This task runs in the background and will recreate the provider if the model
    /// is no longer available. It can be shut down by calling `shutdown`.
    pub fn start_rechecker(&self) {
        if self.config.recheck_interval_secs == 0 {
            return;
        }

        let shutdown_flag = self.shutdown_flag.clone();
        let manager = Arc::new(self.clone());

        tokio::spawn(async move {
            loop {
                sleep(Duration::from_secs(manager.config.recheck_interval_secs)).await;
                if shutdown_flag.load(Ordering::Relaxed) {
                    break;
                }

                if let Err(e) = manager.recheck_model_availability().await {
                    tracing::warn!(error = %e, "Periodic model recheck failed");
                }
            }
        });
    }

    /// Stop the periodic rechecker.
    pub fn shutdown(&self) {
        self.shutdown_flag.store(true, Ordering::Relaxed);
    }

    /// Recheck model availability and (re)create the provider if needed.
    ///
    /// A provider already in the slot is left in place WITHOUT even
    /// probing: the slot is checked first (cheap read lock), and the
    /// throwaway `check_model_available()` probe — up to three extra HTTP
    /// calls — runs only when the slot is actually empty (backend was
    /// down, or a permanent error dropped the provider). In-flight
    /// failures of an occupied provider are already handled by the
    /// translate path (permanent/retryable errors drop the provider), and
    /// the next recheck then sees the empty slot and recreates.
    pub async fn recheck_model_availability(&self) -> Result<(), BackendError> {
        // Slot-first check: skip the probe entirely when a provider is
        // already present.
        {
            let provider_guard = self.provider.read().await;
            if provider_guard.is_some() {
                return Ok(());
            }
        }

        match self.check_model_available().await {
            ModelAvailability::Available | ModelAvailability::EnumerationFailed => {
                let new_provider = self.create_with_retry().await?;
                let mut provider_guard = self.provider.write().await;
                if provider_guard.is_none() {
                    *provider_guard = Some(new_provider);
                    tracing::info!(model = %self.model, "Provider recreated; model is now available");
                }
            }
            ModelAvailability::ModelNotFound(models) => {
                tracing::warn!(
                    model = %self.model,
                    available_models = ?models,
                    "Model not available on backend"
                );
            }
            ModelAvailability::Unreachable => {
                // Backend not reachable — nothing to do
            }
        }
        Ok(())
    }

    /// Create the provider with retry and exponential backoff.
    /// Returns the provider once creation succeeds.
    async fn create_with_retry(&self) -> Result<Arc<dyn TranslateProvider>, BackendError> {
        let mut attempt = 0;
        let max_attempts = self.config.max_attempts;

        loop {
            attempt += 1;

            // Create a provider via the injected factory (no model
            // validation yet — we check after)
            let provider = self
                .factory
                .create(&self.host, &self.model, self.api_key.as_deref());

            match self.check_model_available().await {
                ModelAvailability::Available => {
                    return Ok(provider);
                }
                ModelAvailability::EnumerationFailed => {
                    tracing::warn!(
                        model = %self.model,
                        "Backend reachable but no models were enumerated, assuming model is available"
                    );
                    return Ok(provider);
                }
                ModelAvailability::ModelNotFound(models) => {
                    // Model not available — this is NOT retryable, return error
                    tracing::warn!(
                        model = %self.model,
                        available_models = ?models,
                        "Model not available on backend"
                    );
                    return Err(BackendError::ModelNotFound(format!(
                        "Model '{}' not available. Available models: {:?}",
                        self.model, models
                    )));
                }
                ModelAvailability::Unreachable => {
                    // Backend unreachable — retryable, fall through to delay loop
                }
            }

            if attempt < max_attempts {
                let delay =
                    Duration::from_millis(self.config.base_delay_ms * 2u64.pow(attempt as u32 - 1));
                tracing::debug!(
                    attempt,
                    max_attempts,
                    delay = ?delay,
                    "Failed to create provider, retrying"
                );
                sleep(delay).await;
            } else {
                // Log the exhaustion once, here (lowest layer, full
                // context): the caller surfaces the typed error to the
                // client, and this is the only server-side record of the
                // failed creation attempt chain.
                tracing::warn!(
                    max_attempts,
                    "Provider creation failed after {max_attempts} attempts"
                );
                // Typed Retryable (not a bare string) so a backend-down
                // state reports the same client-facing message whether the
                // provider was alive when the call failed or had to be
                // (re)created first: "Backend temporarily unavailable".
                return Err(BackendError::Retryable(format!(
                    "Failed to create provider after {} attempts; backend may be unreachable or model '{}' not available",
                    max_attempts, self.model
                )));
            }
        }
    }

    /// Create the initial provider with retry. If the backend is unreachable, the
    /// provider will be recreated on the next request or via periodic rechecking.
    pub async fn initialize(&self) {
        // Try to create the provider, but don't fail immediately if the backend isn't ready
        if let Ok(provider) = self.create_with_retry().await {
            let mut provider_guard = self.provider.write().await;
            *provider_guard = Some(provider);
            tracing::info!("Provider initialized successfully");
        } else {
            tracing::warn!(
                "Initial provider creation failed, will retry on first request or periodically"
            );
            // The provider will be None until it's successfully created
        }
    }

    /// Translate using the current provider. Retries with exponential backoff on transient
    /// (retryable) errors — 5xx/408/429 HTTP statuses and typed `Retryable` failures.
    /// On permanent errors (e.g. 401), the provider is dropped so the
    /// next request triggers a new creation attempt.
    ///
    /// The process-wide backend-call budget covers ONLY the in-flight
    /// backend call: the permit is acquired just before each
    /// `provider.translate()` and dropped as soon as the call returns —
    /// provider creation (reachability probing) runs without a permit, and
    /// a request backing off between retries holds no slot, so other
    /// requests' calls can use the budget while it waits. Waiting for a
    /// slot costs no budget capacity, and N concurrent /translate requests
    /// (plus their chunks, batch texts, and detection calls) all share
    /// this ONE budget — `--max-parallel` bounds in-flight LLM calls
    /// server-wide, not per request.
    ///
    /// If the provider is None, attempts to create it (with its own retry logic), then
    /// translates with retry.
    /// Returns the translated text along with optional backend timing information.
    pub async fn translate(&self, prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        // Get or create the provider (with thundering-herd protection).
        // Deliberately WITHOUT a budget permit: provider creation is
        // reachability probing, not an in-flight LLM call.
        let provider = self.get_or_create_provider().await?;

        // Retry loop with exponential backoff
        let mut attempt = 0;
        let max_attempts = self.config.max_attempts;

        loop {
            attempt += 1;
            // The permit covers ONLY the in-flight backend call: acquire
            // it here, and drop it at the end of the block the moment the
            // call returns — before the error classification below and
            // before any backoff sleep.
            let call_result = {
                let _permit = self.budget.acquire().await.map_err(|_closed| {
                    BackendError::Other("Backend call budget is closed".to_string())
                })?;
                provider.translate(prompt).await
            };
            match call_result {
                Ok(result) => return Ok(result),
                Err(e) => {
                    // Check if the error is retryable (decided on the typed
                    // variant — no anyhow downcast in this path anymore).
                    if !e.is_retryable() {
                        // Permanent error (auth failure, model not found, ...
                        // or a non-retryable Http status)
                        // Drop the provider so the next request triggers a new one
                        tracing::error!(error = %e, "Permanent backend error, dropping provider");
                        let mut provider_guard = self.provider.write().await;
                        *provider_guard = None;
                        return Err(e);
                    }

                    // Retryable error: check if we've exhausted attempts
                    if attempt >= max_attempts {
                        // Drop the provider on max retries so it gets recreated
                        tracing::warn!(max_attempts, "Retry exhausted, dropping provider");
                        let mut provider_guard = self.provider.write().await;
                        *provider_guard = None;
                        return Err(e);
                    }

                    // Exponential backoff and retry
                    let delay = Duration::from_millis(
                        self.config.base_delay_ms * 2u64.pow(attempt as u32 - 1),
                    );
                    tracing::debug!(
                        attempt,
                        max_attempts,
                        delay = ?delay,
                        error = %e,
                        "Transient backend error, retrying"
                    );
                    sleep(delay).await;
                    // Retry with the same provider (it might be a one-time hiccup)
                }
            }
        }
    }

    /// Get the current provider, or create one if None (with thundering-herd protection).
    async fn get_or_create_provider(&self) -> Result<Arc<dyn TranslateProvider>, BackendError> {
        let provider = {
            let provider_guard = self.provider.read().await;
            provider_guard.clone()
        };

        if let Some(provider) = provider {
            return Ok(provider);
        }

        // No provider, try to create one with thundering-herd protection
        let guard_result =
            tokio::time::timeout(Duration::from_secs(2), self.creation_guard.lock()).await;

        let _guard = match guard_result {
            Ok(guard) => guard,
            Err(_) => {
                // Timeout: another request is creating the provider, wait and retry
                tokio::time::sleep(Duration::from_millis(100)).await;
                let provider_guard = self.provider.read().await;
                return provider_guard.clone().ok_or_else(|| {
                    // Typed Retryable so a waiter failing fast reports the
                    // "backend busy" mode (503 "Backend temporarily
                    // unavailable") instead of masquerading as a backend
                    // HTTP error.
                    BackendError::Retryable(
                        "another request is (re)creating the backend provider; try again"
                            .to_string(),
                    )
                });
            }
        };

        // Double-check: another request might have created the provider while we waited
        {
            let provider_guard = self.provider.read().await;
            if let Some(provider) = provider_guard.clone() {
                return Ok(provider);
            }
        }

        // Create the provider with retry (for backend reachability)
        tracing::info!("No provider available, attempting to create");
        let new_provider = self.create_with_retry().await?;
        {
            let mut provider_guard = self.provider.write().await;
            *provider_guard = Some(new_provider.clone());
        }
        Ok(new_provider)
    }

    /// Ping the current provider. Returns Ok(()) if reachable, or error if not.
    /// On transient (retryable) errors, the provider stays alive - the next request
    /// might succeed. On permanent errors (401, ...), the provider is dropped.
    pub async fn ping(&self) -> Result<(), BackendError> {
        let provider = {
            let provider_guard = self.provider.read().await;
            provider_guard.clone()
        };

        if let Some(provider) = provider {
            let result = provider.ping().await;
            // If ping fails with a non-retryable error (auth failure, etc.),
            // drop the provider so future requests trigger a recreation attempt.
            if let Err(e) = &result
                && !e.is_retryable()
            {
                tracing::error!("Ping failed with permanent error, dropping provider");
                let mut provider_guard = self.provider.write().await;
                *provider_guard = None;
            }
            result
        } else {
            // Typed Retryable: no provider yet (backend still starting, or a
            // previous permanent failure dropped it) is a transient state —
            // the next request/recheck will recreate it.
            Err(BackendError::Retryable(
                "backend provider not initialized".to_string(),
            ))
        }
    }
}
