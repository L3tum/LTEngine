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
use std::time::{Duration, Instant};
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
    /// An enumeration endpoint rejected our credentials (HTTP 401).
    /// This is a permanent AUTH failure, not a reachability problem:
    /// the backend is up, our `--backend-api-key` is wrong, and no
    /// retry will ever succeed.
    Unauthenticated,
}

pub(crate) mod openai;
pub use openai::{ModelListing, OpenAiProvider, TranslationResult};

/// An error from the backend that carries an HTTP status code or a
/// classification that determines retryability.
///
/// `Clone` so a finished [`ProviderManager::health_probe`] outcome can
/// be shared (cached) across the callers that joined it — the error
/// variants carry only a status code or short strings, so cloning is
/// cheap.
#[derive(Debug, Clone)]
pub enum BackendError {
    /// Backend returned an HTTP error status. Retryable when the status is
    /// a server error (5xx) or a request timeout (408) / rate limit (429);
    /// permanent for other client errors (401, 404, ...).
    Http(u16),
    /// Model is not available on the backend (should return 404). Not retryable.
    ModelNotFound(String),
    /// Network-level or timeout error that can be retried (connection refused, timeout, etc.).
    Retryable(String),
    /// The backend rejected our credentials (HTTP 401 on a model
    /// enumeration endpoint during provider creation). NOT retryable:
    /// fixing `--backend-api-key` is the only recovery, so the retry
    /// loop must not burn its attempts on a failure no retry can ever
    /// heal. The inner detail is server-side only — the client-facing
    /// message is a fixed string (see `map_translation_error` in
    /// `translate.rs`). Regression note: the configured key is now
    /// attached to every enumeration stage and the `/health` probe
    /// (previously only the chat-completions call carried the header),
    /// so this error means the key itself was rejected.
    Auth(String),
    /// A sibling task of this request already failed, so the pipeline's
    /// stop signal told the manager NOT to dispatch the backend call
    /// (checked at provider acquisition — before waiting on the
    /// creation guard in `get_or_create_provider` and after acquiring
    /// it in `create_provider` — before budget acquisition, at the
    /// choke point where the budget permit is held, and after each
    /// backoff sleep). This is not a backend failure at all: it is the
    /// pipeline's own skip decision reported in a typed form so the
    /// pipeline can map it to `PipelineError::Stopped` instead of
    /// `Failed`. Never surfaces to a client (the user-facing error
    /// stays the first REAL failure).
    Stopped,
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
            // A 401 on model enumeration means our credentials are
            // wrong; retrying the same wrong key cannot succeed.
            BackendError::Auth(_) => false,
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
            BackendError::Auth(msg) => write!(f, "Backend authentication failed: {msg}"),
            BackendError::Other(msg) => write!(f, "{}", msg),
            BackendError::Stopped => write!(
                f,
                "Translation call not dispatched: a sibling task of this request already failed"
            ),
        }
    }
}

impl std::error::Error for BackendError {}

/// How long a finished [`ProviderManager::health_probe`] outcome stays
/// cached (callers arriving within this window of the last probe's
/// completion receive the cached outcome without any backend call).
///
/// `/health/backend` is the endpoint external health checkers poll on a
/// timer (often every second). Together with the probe's single-flight
/// lock, this caps probe FREQUENCY at one per TTL regardless of how
/// many checkers poll — the protection against a 1s-polling checker
/// against a degraded backend (TCP accepting, HTTP dead: the exact
/// state this endpoint diagnoses), where every probe burns up to
/// `--backend-timeout` seconds and N pollers would otherwise pile up N
/// concurrent multi-minute probes.
const HEALTH_PROBE_RESULT_TTL: Duration = Duration::from_secs(5);

/// Default retry-attempt count — the value `--retry-attempts` falls
/// back to when the user provides none (clap default in `cli.rs`).
/// Single source of truth: shared by the CLI attribute and the
/// [`Default for ProviderConfig`] impl below; the drift-guard test
/// `test_cli_default_values_match_provider_config_default` (`tests::app`)
/// fails if the two ever disagree.
pub(crate) const DEFAULT_MAX_ATTEMPTS: usize = 5;

/// Default base backoff delay in milliseconds — the value
/// `--retry-delay` falls back to when the user provides none (clap
/// default in `cli.rs`). Shared by the CLI attribute and the
/// [`Default for ProviderConfig`] impl below (drift-guarded the same
/// way as [`DEFAULT_MAX_ATTEMPTS`]).
pub(crate) const DEFAULT_BASE_DELAY_MS: u64 = 1000;

/// Default interval in seconds between periodic model-availability
/// rechecks — the value `--model-recheck-interval` falls back to when
/// the user provides none (clap default in `cli.rs`). Shared by the
/// CLI attribute and the [`Default for ProviderConfig`] impl below
/// (drift-guarded the same way as [`DEFAULT_MAX_ATTEMPTS`]).
pub(crate) const DEFAULT_RECHECK_INTERVAL_SECS: u64 = 30;

/// Default process-wide cap on in-flight backend LLM calls — the value
/// `--max-parallel` falls back to when the user provides none (clap
/// default in `cli.rs`). Shared by the CLI attribute and the
/// [`Default for ProviderConfig`] impl below (drift-guarded the same
/// way as [`DEFAULT_MAX_ATTEMPTS`]).
pub(crate) const DEFAULT_MAX_PARALLEL: usize = 2;

/// Default per-call backend HTTP timeout in seconds — the value
/// `--backend-timeout` falls back to when the user provides none (clap
/// default in `cli.rs`). Shared by the CLI attribute and the
/// [`Default for ProviderConfig`] impl below (drift-guarded the same
/// way as [`DEFAULT_MAX_ATTEMPTS`]).
pub(crate) const DEFAULT_TIMEOUT_SECS: u64 = 120;

/// Configuration for provider creation and retry behavior.
#[derive(Clone, Debug)]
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

/// Test scaffolding: the production path never calls this impl —
/// `app::create_provider_manager` maps the CLI args (the production
/// source of defaults, whose values live in the `DEFAULT_*` constants
/// above) onto a `ProviderConfig`. The impl exists for the test suite
/// (nearly every `ProviderConfig` construction site in `src/tests/`)
/// and as the reference value the drift-guard test
/// `test_cli_default_values_match_provider_config_default` (`tests::app`)
/// compares against: any drift between the clap defaults and these
/// constants fails that test.
impl Default for ProviderConfig {
    fn default() -> Self {
        ProviderConfig {
            max_attempts: DEFAULT_MAX_ATTEMPTS,
            base_delay_ms: DEFAULT_BASE_DELAY_MS,
            recheck_interval_secs: DEFAULT_RECHECK_INTERVAL_SECS,
            max_parallel: DEFAULT_MAX_PARALLEL,
            timeout_secs: DEFAULT_TIMEOUT_SECS,
        }
    }
}

/// The retry-and-backoff schedule for a backend call chain.
///
/// One policy serves both call chains the manager runs — the
/// provider-CREATION chain (probe stages in `create_with_retry`) and
/// the translation-call chain (the retry loop in `translate`) — and
/// owns the single implementation of the exponential-backoff curve
/// (`base_delay_ms * 2^(attempt-1)`, saturating, clamped at 60 s),
/// which previously was duplicated verbatim in both loops.
///
/// The saturating math is deliberate: a bare `2u64.pow(attempt - 1)`
/// overflows at attempt >= 64 (panic in debug builds, silent wrap in
/// release), and with a generous `--retry-attempts` the exponential
/// schedule would otherwise queue multi-hour backoff delays. No attempt
/// ever needs more than a minute of backoff: the backend state that
/// clears is measured in seconds.
#[derive(Debug, Clone)]
pub struct RetryPolicy {
    max_attempts: usize,
    base_delay_ms: u64,
}

impl RetryPolicy {
    /// Build the schedule from a provider's configuration (the
    /// CLI-mapped `--retry-attempts` / `--retry-delay` values).
    pub fn from_config(config: &ProviderConfig) -> Self {
        Self {
            max_attempts: config.max_attempts,
            base_delay_ms: config.base_delay_ms,
        }
    }

    /// Maximum number of attempts per call chain (provider-creation
    /// chain or translation-call chain).
    pub fn max_attempts(&self) -> usize {
        self.max_attempts
    }

    /// The backoff delay to wait after a failed `attempt` (1-indexed):
    /// `base_delay_ms * 2^(attempt-1)`, saturating and clamped at
    /// 60_000 ms (see the struct docs for why both guards exist).
    pub fn delay_for_attempt(&self, attempt: usize) -> Duration {
        let delay_ms = self
            .base_delay_ms
            .saturating_mul(2u64.saturating_pow(attempt as u32 - 1))
            .min(60_000);
        Duration::from_millis(delay_ms)
    }
}

/// The process-wide budget on in-flight backend LLM calls
/// (`--max-parallel`).
///
/// Every backend round-trip — translation chunks, batch texts, detection
/// calls, from EVERY concurrent request — serializes through this ONE
/// budget for the whole server, so N concurrent /translate requests share
/// it and a stuck backend cannot be amplified by fan-out.
///
/// A permit covers ONLY the in-flight backend call itself: provider
/// creation (reachability probing) runs without a permit, and the permit
/// is dropped before any backoff wait between retries (the manager acquires
/// and drops it around each `provider.translate()` call). Waiting for a
/// slot costs no budget capacity.
///
/// The manager's stop-signal re-checks deliberately stay in the manager's
/// call loop rather than moving here: the stop flag is PER-REQUEST pipeline
/// state ("a sibling task of THIS request already failed"), while this
/// budget is a process-wide primitive with no request context — the
/// choke point (re-check once the permit is held) needs both, and only
/// the manager has both.
#[derive(Debug, Clone)]
pub struct BackendBudget {
    semaphore: Arc<Semaphore>,
}

impl BackendBudget {
    /// Create a budget with `max_parallel` in-flight slots, floored at
    /// 1 (a zero-slot budget would deadlock every backend call).
    pub fn new(max_parallel: usize) -> Self {
        Self {
            semaphore: Arc::new(Semaphore::new(max_parallel.max(1))),
        }
    }

    /// Wait for one in-flight-call slot.
    ///
    /// Fails (rather than hanging) only if the semaphore is closed —
    /// which never happens in this process — mapped to the typed
    /// `BackendError::Other("Backend call budget is closed")` here so
    /// call sites just `?` through it.
    pub async fn acquire(&self) -> Result<tokio::sync::SemaphorePermit<'_>, BackendError> {
        self.semaphore
            .acquire()
            .await
            .map_err(|_closed| BackendError::Other("Backend call budget is closed".to_string()))
    }

    /// TEST-ONLY seam: closes the underlying semaphore.
    ///
    /// Production never closes the budget (nothing in this process
    /// calls `Semaphore::close` on it), so `acquire`'s closed-state
    /// mapping to
    /// `BackendError::Other("Backend call budget is closed")` is
    /// otherwise unreachable and untestable. This method exists only
    /// to pin that closed-budget wire mapping in a unit test — it has
    /// no production caller.
    #[cfg(test)]
    pub fn close_for_testing(&self) {
        self.semaphore.close();
    }
}

/// A backend that can translate text via a rendered prompt.
#[async_trait::async_trait]
pub trait TranslateProvider: Send + Sync {
    /// Translate using the given prompt, returning the model's response.
    async fn translate(&self, prompt: &Prompt) -> Result<TranslationResult, BackendError>;

    /// Quick connectivity check without consuming a translation.
    /// Returns Ok(()) if the backend is reachable.
    ///
    /// Contract: implementations must be side-effect-free
    /// (observation-only) — they may read backend state but must not
    /// mutate provider or manager state. [`ProviderManager::ping`] calls
    /// this from the polled `/health/backend` endpoint, and a health
    /// probe must never have side effects.
    async fn ping(&self) -> Result<(), BackendError>;

    /// Enumerate the backend's models (or probe reachability) without
    /// consuming a translation.
    ///
    /// Provider creation calls this on the CANDIDATE provider it just
    /// constructed — the very object that gets committed to the provider
    /// slot once the listing verifies the requested model (one provider
    /// construction per attempt; the probed object IS the committed
    /// object). Periodic rechecks call it on a throwaway probe provider
    /// instead (the pre-creation decision that runs without a candidate).
    /// The default reports "reachable, availability unknown" — the manager
    /// then assumes the model is available. Providers without an
    /// enumeration endpoint (a fixed chat URL, for example) can keep the
    /// default; providers that can enumerate should override it.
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
    ///
    /// Redirects are disabled: this client talks to a FIXED inference
    /// backend (the `--backend-host` coordinate), not a general
    /// web destination — following a 3xx would send the backend
    /// Bearer token and prompt payload to an arbitrary host named in
    /// the `Location` header (a misbehaving or MITM'd backend could
    /// exfiltrate both).
    pub fn new(timeout_secs: u64) -> Self {
        let mut builder = Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5));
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
/// Uses a creation guard so that at most ONE provider-creation chain is
/// ever in flight: ALL creation entry points — startup warmup
/// (`initialize`), the periodic recheck (`recheck_model_availability`),
/// and the first-use translate path (`get_or_create_provider`) —
/// serialize through the single guarded entry point `create_provider`,
/// so no thundering herd of parallel creation chains can form when
/// several of them hit an empty slot simultaneously (previously only the
/// translate path took the guard, so a warmup or recheck running against
/// an empty slot could start a second full creation chain concurrently).
///
/// Deliberately does NOT implement `Debug`: the handle holds
/// `Arc<dyn TranslateProvider>` / `Arc<dyn ProviderFactory>` trait
/// objects (neither trait carries a `Debug` supertrait), so deriving it
/// would be a public API change for no useful output — and its
/// `api_key` field would print the backend credentials verbatim.
/// One finished [`ProviderManager::health_probe`] result with its
/// completion time — cached in `HealthProbeState::cache` and served to
/// callers arriving within [`HEALTH_PROBE_RESULT_TTL`] without any
/// backend call. Named struct (rather than an inline
/// `Option<(Result<...>, Instant)>` tuple) to keep the field type
/// readable (`clippy::type_complexity`).
struct HealthProbeOutcome {
    /// The probe result (`Ok(())` = reachable; `Err` = the typed
    /// failure — the empty-slot sentinel or a ping error).
    outcome: Result<(), BackendError>,
    /// When the probe finished (served while
    /// `elapsed() < HEALTH_PROBE_RESULT_TTL`).
    done_at: Instant,
}

/// The single-flight + last-result-cache machinery behind
/// [`ProviderManager::health_probe`] (the `/health/backend` probe):
/// the lock is held across the probe itself (at most ONE probe is
/// ever in flight), and callers arriving within
/// [`HEALTH_PROBE_RESULT_TTL`] of the last probe's completion receive
/// the cached outcome without any backend call.
///
/// The EMPTY-slot outcome never enters this state — the empty-slot
/// short-circuit lives in [`ProviderManager::health_probe`] itself and
/// is instantaneous and always current (caching it would mislabel the
/// "not yet initialized" state once a provider is created within the
/// TTL window).
#[derive(Clone)]
struct HealthProbeState {
    /// Single-flight lock for [`ProviderManager::health_probe`]: held
    /// across the probe itself, so at most one `/health/backend` probe
    /// is ever in flight (see [`HEALTH_PROBE_RESULT_TTL`]'s docs for
    /// the exhaustion scenario this prevents).
    probe_lock: Arc<tokio::sync::Mutex<()>>,
    /// Last finished [`ProviderManager::health_probe`] outcome +
    /// completion time; served to callers arriving within
    /// [`HEALTH_PROBE_RESULT_TTL`] without any backend call.
    cache: Arc<std::sync::Mutex<Option<HealthProbeOutcome>>>,
}

impl HealthProbeState {
    fn new() -> Self {
        Self {
            probe_lock: Arc::new(tokio::sync::Mutex::new(())),
            cache: Arc::new(std::sync::Mutex::new(None)),
        }
    }

    /// A fresh cached outcome, if the last probe finished within the
    /// TTL window.
    fn cached(&self) -> Option<Result<(), BackendError>> {
        // Poisoned-lock recovery is safe here: the cache holds only a
        // finished outcome + timestamp (no invariant is held across
        // the critical section), so returning the inner state is
        // preferable to panicking a health endpoint into a 500.
        let guard = self
            .cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard
            .as_ref()
            .filter(|cached| cached.done_at.elapsed() < HEALTH_PROBE_RESULT_TTL)
            .map(|cached| cached.outcome.clone())
    }

    /// Run `probe` under the single-flight lock, then refresh the
    /// cache with the outcome.
    ///
    /// Callers arriving while `probe` is in flight WAIT for the lock
    /// and then read the just-cached outcome (the re-check behind the
    /// lock) instead of issuing their own backend probe.
    async fn run_single_flight<F>(&self, probe: F) -> Result<(), BackendError>
    where
        F: std::future::Future<Output = Result<(), BackendError>>,
    {
        let _probe_lock = self.probe_lock.lock().await;

        // Re-check behind the lock: the probe that held the lock while
        // we waited has finished and refreshed the cache, so every
        // waiter behind it returns the fresh outcome here without
        // issuing another probe.
        if let Some(outcome) = self.cached() {
            return outcome;
        }

        let outcome = probe.await;
        // Same poison-recovery rationale as `cached()`: the cache holds
        // only a finished outcome + timestamp (no invariant held
        // across the critical section), so recovering the inner state
        // is safe and preferable to panicking a health endpoint into a
        // 500.
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *cache = Some(HealthProbeOutcome {
            outcome: outcome.clone(),
            done_at: Instant::now(),
        });
        outcome
    }
}

#[derive(Clone)]
pub struct ProviderManager {
    provider: Arc<RwLock<Option<Arc<dyn TranslateProvider>>>>,
    creation_guard: Arc<tokio::sync::Mutex<()>>,
    host: String,
    model: String,
    api_key: Option<String>,
    config: ProviderConfig,
    /// The retry-and-backoff schedule shared by the provider-creation
    /// chain and the translation-call chain (see [`RetryPolicy`]).
    retry_policy: RetryPolicy,
    /// Process-wide backend-call budget (see [`BackendBudget`]; slot
    /// count from `ProviderConfig::max_parallel`).
    budget: BackendBudget,
    shutdown_flag: Arc<AtomicBool>,
    /// Wakes the rechecker's sleep promptly on `shutdown()` (see
    /// `start_rechecker`); the `shutdown_flag` above is kept as a
    /// backstop for anything that reads it.
    recheck_shutdown: Arc<tokio::sync::Notify>,
    /// Constructs providers for creation/recreation. Production code uses
    /// [`OpenAiProviderFactory`]; tests inject fakes via
    /// [`ProviderManager::with_factory`].
    factory: Arc<dyn ProviderFactory>,
    /// The single-flight + last-result-cache machinery behind
    /// [`Self::health_probe`] (probe lock + last-outcome cache; see
    /// [`HealthProbeState`]).
    health_probe: HealthProbeState,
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
            retry_policy: RetryPolicy::from_config(&config),
            budget: BackendBudget::new(config.max_parallel),
            config,
            shutdown_flag: Arc::new(AtomicBool::new(false)),
            recheck_shutdown: Arc::new(tokio::sync::Notify::new()),
            factory: Arc::new(OpenAiProviderFactory::new(timeout_secs)),
            health_probe: HealthProbeState::new(),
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
            retry_policy: RetryPolicy::from_config(&config),
            budget: BackendBudget::new(config.max_parallel),
            config,
            shutdown_flag: Arc::new(AtomicBool::new(false)),
            recheck_shutdown: Arc::new(tokio::sync::Notify::new()),
            // The value is irrelevant for mock-based tests: the provider
            // is already in the slot, so the factory (and its client)
            // only matter if a test drops the provider and exercises a
            // recreation path against a real backend.
            factory: Arc::new(OpenAiProviderFactory::new(120)),
            health_probe: HealthProbeState::new(),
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
            retry_policy: RetryPolicy::from_config(&config),
            budget: BackendBudget::new(config.max_parallel),
            config,
            shutdown_flag: Arc::new(AtomicBool::new(false)),
            recheck_shutdown: Arc::new(tokio::sync::Notify::new()),
            factory,
            health_probe: HealthProbeState::new(),
        }
    }

    /// This manager's configuration (read access for tests and
    /// diagnostics: verifies the CLI-args → `ProviderConfig` mapping in
    /// `app::create_provider_manager`).
    #[cfg(test)]
    pub fn config(&self) -> &ProviderConfig {
        &self.config
    }

    /// Check if the backend is reachable and the model is available.
    /// Returns a detailed status so the caller can decide what to do.
    ///
    /// The probe uses a throwaway provider from the injected factory — the
    /// manager never assumes a concrete provider type here. This is the
    /// PRE-creation probe: it answers "should we create at all?" without
    /// committing anything to the provider slot, so it is still needed for
    /// [`Self::recheck_model_availability`]'s pre-creation decision. The
    /// creation chain itself (`create_with_retry`) does NOT use this — it
    /// probes its own candidate directly.
    async fn check_model_available(&self) -> ModelAvailability {
        let test_provider = self
            .factory
            .create(&self.host, &self.model, self.api_key.as_deref());
        self.classify_model_listing(test_provider.check_model_availability().await)
    }

    /// Classify a [`ModelListing`] probe result into the manager-side
    /// [`ModelAvailability`] decision, applying the model-name matching
    /// (exact model-id match or `{model}:` prefix match for
    /// backend-specific tags).
    ///
    /// Shared by BOTH probe paths so the classification — including the
    /// name-matching rule — has exactly one implementation: the
    /// pre-creation throwaway probe in [`Self::check_model_available`] and
    /// the candidate probe inside [`Self::create_with_retry`].
    fn classify_model_listing(&self, listing: openai::ModelListing) -> ModelAvailability {
        match listing {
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
            openai::ModelListing::Unauthenticated => ModelAvailability::Unauthenticated,
        }
    }

    /// Start periodic rechecking of the model availability.
    /// This task runs in the background and will recreate the provider if the model
    /// is no longer available. It can be shut down by calling `shutdown`.
    ///
    /// Returns the handle of the spawned task (or `None` when rechecking
    /// is disabled via `recheck_interval_secs == 0`), so callers (and
    /// tests) can observe the prompt shutdown actually terminate the
    /// task. Production callers ignore the handle.
    ///
    /// Shutdown is PROMPT: each iteration arms a [`tokio::sync::Notify`] waiter
    /// before sleeping, so `shutdown()` wakes the loop immediately (well under
    /// one interval) and the task exits without running another recheck cycle.
    /// The legacy `AtomicBool` flag remains as a backstop (it is re-checked at
    /// the top of each iteration, covering a notify that fired while no waiter
    /// was armed, e.g. during a recheck call).
    pub fn start_rechecker(&self) -> Option<tokio::task::JoinHandle<()>> {
        if self.config.recheck_interval_secs == 0 {
            return None;
        }

        let shutdown_flag = self.shutdown_flag.clone();
        let recheck_shutdown = self.recheck_shutdown.clone();
        let manager = Arc::new(self.clone());

        Some(tokio::spawn(Self::recheck_loop(
            manager,
            shutdown_flag,
            recheck_shutdown,
        )))
    }

    /// The rechecker task's loop body, spawned by
    /// [`Self::start_rechecker`].
    ///
    /// Each iteration re-checks the shutdown flag as a backstop
    /// (catches a `shutdown()` that fired while no Notify waiter was
    /// armed, e.g. during the previous recheck call), then arms a
    /// [`tokio::sync::Notify`] waiter BEFORE sleeping so
    /// [`Self::shutdown`] wakes the loop promptly instead of letting
    /// it wait out up to a full interval, and finally runs one
    /// [`Self::recheck_model_availability`] cycle.
    async fn recheck_loop(
        manager: Arc<ProviderManager>,
        shutdown_flag: Arc<AtomicBool>,
        recheck_shutdown: Arc<tokio::sync::Notify>,
    ) {
        loop {
            // Backstop: catches a `shutdown()` that fired while no
            // Notify waiter was armed (e.g. during the previous
            // recheck call).
            if shutdown_flag.load(Ordering::Relaxed) {
                break;
            }

            let notified = recheck_shutdown.notified();
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_secs(manager.config.recheck_interval_secs)) => {}
                _ = notified => break,
            }

            if let Err(e) = manager.recheck_model_availability().await {
                tracing::warn!(error = %e, "Periodic model recheck failed");
            }
        }
    }

    /// Stop the periodic rechecker.
    ///
    /// Prompt: `shutdown()` wakes the rechecker's sleep via
    /// [`tokio::sync::Notify`] (the loop exits immediately instead of
    /// waiting out up to a full interval), and the flag is still stored
    /// for anything that reads it.
    pub fn shutdown(&self) {
        self.shutdown_flag.store(true, Ordering::Relaxed);
        self.recheck_shutdown.notify_waiters();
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
    ///
    /// The creation step runs behind the creation guard
    /// (`create_provider`): it serializes behind any in-flight creation
    /// chain started by another entry point (startup warmup or the
    /// first-use translate path), and a provider committed while this
    /// call waited for the guard is adopted from the slot by the
    /// double-check instead of running a second full chain.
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
                // Behind the creation guard (see `create_provider`): if
                // another entry point committed a provider while we
                // waited for the guard, the double-check returns it and
                // the commit below simply skips (slot already occupied).
                let new_provider = self.create_provider(None).await?;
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
            ModelAvailability::Unauthenticated => {
                // Permanent auth failure (401 on model enumeration): NO
                // retry, NO creation attempt, provider slot unchanged —
                // the only recovery is fixing `--backend-api-key`. The
                // warn is rate-limited by the recheck interval itself
                // (at most one line per cycle).
                tracing::warn!(
                    "Backend rejected our credentials (401 on model enumeration); fix --backend-api-key to recover"
                );
            }
        }
        Ok(())
    }

    /// Run a creation chain behind the creation guard, with a
    /// post-acquire double-check of the provider slot.
    ///
    /// This is the SINGLE guarded creation entry point: ALL creation
    /// chains (startup warmup via [`Self::initialize`], periodic recheck
    /// via [`Self::recheck_model_availability`], first-use translate via
    /// [`Self::get_or_create_provider`]) serialize through it, so at
    /// most one creation chain is ever in flight, regardless of which
    /// entry point started it.
    ///
    /// `stopped` is the pipeline's stop signal (translate path only;
    /// warmup and recheck pass `None`). It is re-checked AFTER the guard
    /// wait because the task that held the guard may have just failed
    /// its creation chain and set the stop signal on its way out — a
    /// doomed waiter bails out with the typed [`BackendError::Stopped`]
    /// sentinel before it would burn its own redundant chain against
    /// the still-empty slot.
    async fn create_provider(
        &self,
        stopped: Option<&AtomicBool>,
    ) -> Result<Arc<dyn TranslateProvider>, BackendError> {
        let _guard = self.creation_guard.lock().await;

        // Double-check: another entry point may have committed a
        // provider while we waited for the guard — adopt it instead of
        // running our own full chain.
        {
            let provider_guard = self.provider.read().await;
            if let Some(provider) = provider_guard.clone() {
                return Ok(provider);
            }
        }

        // Post-wait stop check: while we waited for the guard, the task
        // that held it may have just failed its creation chain and set
        // the stop signal on its way out (translate path only).
        if stopped.is_some_and(|f| f.load(Ordering::Acquire)) {
            return Err(BackendError::Stopped);
        }

        self.create_with_retry().await
    }

    /// The bounded provider-creation CHAIN primitive: create a CANDIDATE
    /// provider via the factory, probe THAT SAME object's model
    /// availability (the probed object is the committed object — one
    /// `factory.create` call per attempt, no separate throwaway probe
    /// provider), and retry with exponential backoff across attempts.
    /// Returns the provider once creation succeeds.
    ///
    /// This method does NOT take the creation guard itself — every
    /// caller holds it (in production code that happens exclusively
    /// through [`Self::create_provider`]), so the guard, not this
    /// method, is the single source of truth for "at most one creation
    /// chain in flight".
    async fn create_with_retry(&self) -> Result<Arc<dyn TranslateProvider>, BackendError> {
        let mut attempt = 0;
        let max_attempts = self.retry_policy.max_attempts();

        loop {
            attempt += 1;

            // Create the CANDIDATE provider via the injected factory, then
            // probe THAT SAME object for model availability (the probed
            // object is the one that gets committed to the slot on
            // success — one construction per attempt).
            let provider = self
                .factory
                .create(&self.host, &self.model, self.api_key.as_deref());

            match self.classify_model_listing(provider.check_model_availability().await) {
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
                ModelAvailability::Unauthenticated => {
                    // The enumeration endpoint rejected our credentials
                    // (HTTP 401): the backend is REACHABLE, our
                    // `--backend-api-key` is wrong, and no retry will
                    // ever succeed — bail out IMMEDIATELY with the
                    // typed Auth error (no backoff, no further attempts).
                    // Pre-fix this shape was classified as "backend
                    // down" and burned the whole retry chain (~15s of
                    // backoff with defaults) per request AND per
                    // recheck interval, reporting a permanently
                    // misleading 503 "Backend temporarily unavailable".
                    tracing::warn!(
                        model = %self.model,
                        "Backend rejected our credentials (401 on model enumeration); check --backend-api-key"
                    );
                    return Err(BackendError::Auth(format!(
                        "backend at {} rejected our credentials (HTTP 401 on model enumeration); fix --backend-api-key",
                        self.host
                    )));
                }
                ModelAvailability::Unreachable => {
                    // Backend unreachable — retryable, fall through to delay loop
                }
            }

            if attempt < max_attempts {
                // Exponential backoff, clamped at 60 s (the curve lives
                // in `RetryPolicy::delay_for_attempt` — saturating math
                // plus the clamp; see that method's docs for why).
                let delay = self.retry_policy.delay_for_attempt(attempt);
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

    /// Create the initial provider with retry. The creation chain runs
    /// behind the creation guard (via `create_provider`), so the startup
    /// warmup serializes with any in-flight creation started by another
    /// entry point (first-use translate or periodic recheck) — and vice
    /// versa: a provider committed while this call waited for the guard
    /// is adopted from the slot by the double-check instead of running a
    /// second full chain. If the backend is unreachable, the provider
    /// will be recreated on the next request or via periodic rechecking.
    pub async fn initialize(&self) {
        // Try to create the provider, but don't fail immediately if the backend isn't ready.
        // `create_provider` takes the creation guard, double-checks the slot
        // behind it, and runs the bounded creation chain.
        if let Ok(provider) = self.create_provider(None).await {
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
    /// `stopped` is the pipeline's shared stop signal, passed as a bare
    /// [`AtomicBool`] (the backend layer does not depend on the
    /// translation pipeline's `StopFlag` wrapper — the flag's meaning,
    /// "a sibling task of this request already failed, so no NEW
    /// backend call may be dispatched", is exactly the concept this
    /// layer needs). It is checked at EVERY decision point where this
    /// task would otherwise commit work the request will never use:
    /// before waiting on the creation guard in
    /// [`get_or_create_provider`] and after acquiring it in
    /// [`create_provider`] (so a task parked behind a failing creation
    /// chain bails out instead of burning its own redundant chain),
    /// before queueing for the budget, at the choke point where
    /// the budget permit is held (after acquiring it, before each
    /// backend call), and after each backoff sleep — so work queued
    /// behind any of those waits drains WITHOUT calling the backend
    /// once a sibling has failed. A check that sees the flag set
    /// returns the typed [`BackendError::Stopped`] sentinel so the
    /// pipeline can distinguish "skipped because a sibling failed" from
    /// "I failed" (the user-facing error stays the FIRST real failure).
    /// Only benchmark mode passes `None` (its round-trips are serial
    /// per-item — no siblings to coordinate with); language detection
    /// passes the request-level flag created by
    /// `detection::detect_texts` (one per request's detection phase —
    /// a failed detection raises it, and the remaining sibling
    /// detections drain at these same choke points).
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
    /// Returns the translated text.
    pub async fn translate(
        &self,
        prompt: &Prompt,
        stopped: Option<&AtomicBool>,
    ) -> Result<TranslationResult, BackendError> {
        // Get or create the provider (with thundering-herd protection).
        // Deliberately WITHOUT a budget permit: provider creation is
        // reachability probing, not an in-flight LLM call.
        //
        // `stopped` is passed through so a DOOMED request's task bails
        // out (typed [`BackendError::Stopped`]) instead of paying for
        // provider creation: behind an empty slot this acquisition can
        // block on a sibling's creation chain (up to
        // `max_attempts` × per-call HTTP timeout + backoff), and after
        // a failing chain every waiter would otherwise burn its OWN
        // full redundant chain (they serialize on the creation guard
        // and re-run the bounded chain against the still-empty slot).
        let provider = self.get_or_create_provider(stopped).await?;

        // A sibling may have failed while this task was acquiring the
        // provider (the fast path of `get_or_create_provider` performs
        // no stop check — the slot was occupied, so no acquisition
        // wait happened). Drain BEFORE queueing for a budget slot: a
        // doomed task adds no pressure to the budget queue.
        if stopped.is_some_and(|f| f.load(Ordering::Acquire)) {
            return Err(BackendError::Stopped);
        }

        // Retry loop with exponential backoff
        let mut attempt = 0;
        let max_attempts = self.retry_policy.max_attempts();

        loop {
            attempt += 1;
            // Stop-signal check, budget side: a sibling may have failed
            // while this task sat between the checks above and the
            // budget queue — draining now means the doomed task never
            // waits behind live calls for a slot it will never use.
            if stopped.is_some_and(|f| f.load(Ordering::Acquire)) {
                return Err(BackendError::Stopped);
            }
            // The permit covers ONLY the in-flight backend call: acquire
            // it here, and drop it at the end of the block the moment the
            // call returns — before the error classification below and
            // before any backoff sleep.
            let call_result = {
                let _permit = self.budget.acquire().await?;
                // Stop-signal choke point: re-check NOW that the permit
                // is held. The pipeline's entry-side check alone is not
                // enough — this task may have passed that check before
                // the sibling failed, and without this re-check it would
                // run its entire retry chain against a backend the
                // request will never use.
                if stopped.is_some_and(|f| f.load(Ordering::Acquire)) {
                    return Err(BackendError::Stopped);
                }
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

                    // Exponential backoff and retry (the curve lives in
                    // `RetryPolicy::delay_for_attempt` — saturating math
                    // plus the 60-second clamp; see that method's docs
                    // for why).
                    let delay = self.retry_policy.delay_for_attempt(attempt);
                    tracing::debug!(
                        attempt,
                        max_attempts,
                        delay = ?delay,
                        error = %e,
                        "Transient backend error, retrying"
                    );
                    sleep(delay).await;
                    // Stop-signal choke point, attempt side: a sibling may
                    // have failed while we backed off — don't spend the
                    // next attempt on a backend call the request will
                    // never use.
                    if stopped.is_some_and(|f| f.load(Ordering::Acquire)) {
                        return Err(BackendError::Stopped);
                    }
                    // Retry with the same provider (it might be a one-time hiccup)
                }
            }
        }
    }

    /// Get the current provider, or create one if None (with thundering-herd protection).
    ///
    /// `stopped` is the pipeline's stop signal (see [`Self::translate`]).
    /// When it is set — a sibling task of this request already failed —
    /// this returns the typed [`BackendError::Stopped`] sentinel
    /// WITHOUT running a creation chain: the request is doomed, and a
    /// creation chain can burn up to `max_attempts` × per-call HTTP
    /// timeout + backoff. It is checked twice on the empty-slot path:
    /// BEFORE waiting on the creation guard (here — skip the wait when
    /// already stopped) and AFTER acquiring it (inside
    /// [`Self::create_provider`], which holds the guard — bail out
    /// before re-running the bounded chain behind a sibling that just
    /// failed its own chain — without that check every waiter behind a
    /// failing creation chain would serialize on the guard and burn its
    /// OWN full chain against the still-empty slot).
    async fn get_or_create_provider(
        &self,
        stopped: Option<&AtomicBool>,
    ) -> Result<Arc<dyn TranslateProvider>, BackendError> {
        let provider = {
            let provider_guard = self.provider.read().await;
            provider_guard.clone()
        };

        if let Some(provider) = provider {
            return Ok(provider);
        }

        // Empty slot + a sibling already failed: don't pay for this
        // doomed request's provider creation — skip the guard WAIT
        // entirely (the post-wait stop re-check lives inside
        // `create_provider` and covers the "flag raised while waiting"
        // case).
        if stopped.is_some_and(|f| f.load(Ordering::Acquire)) {
            return Err(BackendError::Stopped);
        }

        // No provider: serialize through the creation guard and create
        // one (thundering-herd protection). The wait is UNBOUNDED on
        // purpose: the creation chain (probe stages + retry backoff) is
        // bounded by its own configuration (`max_attempts` x backoff,
        // plus per-call HTTP timeouts), so a waiter behind the guard can
        // never be wedged — and a bounded wait here used to manufacture
        // spurious "another request is (re)creating the backend
        // provider" 503s at exactly the worst moment (a legitimate
        // creation chain taking longer than the hardcoded 2s window).
        // Waiters never run parallel creation chains: the mutex
        // serializes ALL entry points (see `create_provider`), and a
        // failed creation surfaces to a late waiter as the same typed
        // error when it (re)runs the bounded chain against the
        // still-empty slot — UNLESS the pipeline's stop signal says the
        // request is already doomed, in which case the post-wait check
        // inside `create_provider` bails out first.
        tracing::info!("No provider available, attempting to create");
        let new_provider = self.create_provider(stopped).await?;
        {
            let mut provider_guard = self.provider.write().await;
            *provider_guard = Some(new_provider.clone());
        }
        Ok(new_provider)
    }

    /// Whether a provider currently occupies the manager's slot.
    ///
    /// Reads the slot only — no backend call, no creation attempt.
    /// `true` once initialization (or a later recreation) has committed
    /// a provider; `false` while the slot is empty — the backend is
    /// still warming up, or a previous failure dropped the provider and
    /// it has not been recreated yet. `/health/backend` uses this (as a
    /// pre-ping snapshot) to distinguish "not yet initialized" from
    /// "unreachable" in the response body; both states keep HTTP 503 so
    /// LibreTranslate-compatible consumers are unaffected.
    pub async fn is_initialized(&self) -> bool {
        let provider_guard = self.provider.read().await;
        provider_guard.is_some()
    }

    /// Ping the current provider. Returns Ok(()) if reachable, or error if not.
    ///
    /// OBSERVATION-ONLY: this never mutates provider state. Whatever the
    /// provider's ping result — Ok, a transient (retryable) error, or a
    /// permanent error (401, ...) — it is returned unchanged and the slot
    /// is left exactly as it was. Rationale: this is the probe behind
    /// `/health/backend`, which external health checkers poll on a timer
    /// (often every second); a health probe must be side-effect-free, so a
    /// polled "read-only" endpoint must never be able to drop the provider
    /// as a side effect. Nothing observable is lost: provider drops on
    /// permanent failures already happen on the translate path ([`Self::translate`]
    /// drops the provider on non-retryable translate errors), so the slot
    /// still self-heals through the normal recreation cycle.
    pub async fn ping(&self) -> Result<(), BackendError> {
        let provider = {
            let provider_guard = self.provider.read().await;
            provider_guard.clone()
        };

        if let Some(provider) = provider {
            // Observation-only: return the provider's result unchanged,
            // whatever its error class — the slot is never touched here.
            provider.ping().await
        } else {
            // Typed Retryable: no provider yet (backend still starting, or a
            // previous permanent failure dropped it) is a transient state —
            // the next request/recheck will recreate it.
            Err(BackendError::Retryable(
                "backend provider not initialized".to_string(),
            ))
        }
    }

    /// The `/health/backend` probe: [`ping`](Self::ping) plus
    /// single-flight + last-result caching.
    ///
    /// The probe itself IS [`ping`](Self::ping) — same provider-slot
    /// read, same observation-only semantics (a failing probe never
    /// mutates the slot), same error types — but the call is serialized
    /// and cached: callers arriving while a probe is running WAIT for it
    /// instead of issuing their own backend probe (at most one probe is
    /// ever in flight), and callers
    /// arriving within [`HEALTH_PROBE_RESULT_TTL`] of the last probe's
    /// completion receive the cached outcome without any backend call
    /// (the lock and the last-outcome cache live in
    /// [`HealthProbeState`]).
    ///
    /// Why it exists (vs calling [`ping`](Self::ping) directly, which
    /// this method's predecessor did): `/health/backend` is the endpoint
    /// external health checkers poll on a timer. Against a degraded
    /// backend every probe burns up to `--backend-timeout` seconds, so N
    /// pollers piled up N concurrent multi-minute probes — connection/
    /// FD/worker exhaustion at exactly the moment the operator is
    /// polling hardest. With this state, at most ONE probe is in flight
    /// and probe frequency is capped at one per TTL regardless of
    /// poller count.
    ///
    /// An EMPTY slot short-circuits the whole mechanism and is NEVER
    /// cached: [`ping`](Self::ping) on an empty slot is instantaneous
    /// (no backend call) and always reflects the current slot state —
    /// caching that outcome would mislabel the "not yet initialized"
    /// state once a provider is created within the TTL window (a
    /// just-warmed-up provider would be reported "not reachable"
    /// instead of "not yet initialized", and a just-created provider's
    /// success would be shadowed by the cached empty-slot error).
    ///
    /// Staleness trade-off (intended) for cached OUTCOMES: the cached
    /// outcome can lag reality by up to [`HEALTH_PROBE_RESULT_TTL`] — a
    /// recovered backend may report "unreachable" for up to one TTL
    /// window after recovery, and a probe outcome stays served after
    /// the provider slot changes underneath it (e.g. a provider dropped
    /// by a permanent translate error) until the window expires. For a
    /// health endpoint that is the semantic: last-known state, refreshed
    /// at least once per TTL.
    ///
    /// `is_initialized()` is NOT part of this state: the endpoint takes
    /// its own fresh slot snapshot (cheap read) to choose between the
    /// "not yet initialized" and "not reachable" 503 messages.
    pub async fn health_probe(&self) -> Result<(), BackendError> {
        // Empty slot: report directly, no lock, no cache. This mirrors
        // [`ping`](Self::ping)'s empty-slot outcome exactly.
        if !self.is_initialized().await {
            return Err(BackendError::Retryable(
                "backend provider not initialized".to_string(),
            ));
        }

        // Fast path: the last probe finished within the TTL window.
        if let Some(cached) = self.health_probe.cached() {
            return cached;
        }

        // Single-flight: hold the probe lock across the probe itself,
        // so no second backend probe can start while this one runs
        // (waiters behind the lock read the just-cached outcome
        // instead of issuing their own probe).
        //
        // `ping()` re-reads the slot: if the provider was dropped
        // between the guard above and now (a concurrent permanent-error
        // drop), it returns the typed empty-slot error — that outcome
        // gets cached too (harmless: the endpoint's fresh slot snapshot
        // selects the "not yet initialized" message, and the cache
        // expires within the TTL window).
        self.health_probe
            .run_single_flight(async { self.ping().await })
            .await
    }
}
