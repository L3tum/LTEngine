//! Shared test infrastructure: mock providers and helpers used across the
//! domain modules (no tests of its own).

use crate::backend::{
    BackendError, ProviderConfig, ProviderFactory, ProviderManager, TranslateProvider,
    TranslationResult,
};
use crate::cli::Args;
use crate::config::ServerConfig;
use crate::prompt::{Prompt, TranslationSyntax};
use crate::translate::translate;
use actix_web::test as actix_test;
use actix_web::{App, web};
use std::sync::{Arc, Mutex};

/// Serializes tests that mutate process-global environment state
/// (Edition 2024: `std::env::set_var`/`remove_var` are unsafe). All
/// tests in this binary run as parallel threads sharing one process
/// environment, so two env-mutating tests must never interleave a
/// writer's `set_var` inside another test's `remove_var →
/// Args::try_parse_from` window. Hold this lock across the FULL
/// mutate → parse → assert → cleanup window of the test.
pub static ENV_LOCK: Mutex<()> = Mutex::new(());

/// A simple mock provider that always returns a fixed translation.
pub struct MockProvider;

#[async_trait::async_trait]
impl TranslateProvider for MockProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        Ok(TranslationResult {
            text: "TranslatedText".to_string(),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A mock provider that tracks call count and fails a fixed number of times.
pub struct RetryMockProvider {
    pub call_count: Arc<Mutex<u32>>,
    pub fail_count: u32,
}

impl RetryMockProvider {
    pub fn new(fail_count: u32) -> Self {
        RetryMockProvider {
            call_count: Arc::new(Mutex::new(0)),
            fail_count,
        }
    }
}

#[async_trait::async_trait]
impl TranslateProvider for RetryMockProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        let mut count = self.call_count.lock().unwrap();
        let current = *count;
        *count += 1;
        drop(count);

        if current < self.fail_count {
            // Simulate a transient retryable error (connection timeout, etc.)
            Err(BackendError::Retryable(format!(
                "Simulated timeout (call {})",
                current
            )))
        } else {
            Ok(TranslationResult {
                text: "Finally worked".to_string(),
            })
        }
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A mock provider that fails the first `fail_count` calls with
/// `BackendError::Http(500)` — the regression shape that survived to
/// production: a backend mid-restart returns 5xx, which the retry loop
/// must treat as transient (pre-fix, Http(500) was classified permanent:
/// one attempt + provider drop + full recreate on the next request).
pub struct Http500ThenOkProvider {
    pub call_count: Arc<Mutex<u32>>,
    pub fail_count: u32,
}

impl Http500ThenOkProvider {
    pub fn new(fail_count: u32) -> Self {
        Http500ThenOkProvider {
            call_count: Arc::new(Mutex::new(0)),
            fail_count,
        }
    }
}

#[async_trait::async_trait]
impl TranslateProvider for Http500ThenOkProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        let mut count = self.call_count.lock().unwrap();
        let current = *count;
        *count += 1;
        drop(count);

        if current < self.fail_count {
            Err(BackendError::Http(500))
        } else {
            Ok(TranslationResult {
                text: "Recovered".to_string(),
            })
        }
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// Build a simple default-mode prompt for tests.
pub fn test_prompt() -> Prompt {
    Prompt {
        system: Some("You are an expert linguist.".into()),
        user: "Hello, world!".to_string(),
        temperature: None,
        syntax: TranslationSyntax::Default,
    }
}

/// A mock provider that always returns a permanent (non-retryable) HTTP error.
pub struct PermanentErrorProvider;

#[async_trait::async_trait]
impl TranslateProvider for PermanentErrorProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        Err(BackendError::Http(401))
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Err(BackendError::Http(401))
    }
}

/// Default `Args` for endpoint tests (all limits at their CLI defaults,
/// cleanup enabled, default syntax).
pub fn test_args() -> Args {
    Args {
        host: "127.0.0.1".to_string(),
        port: 5050,
        char_limit: 50000,
        chunk_size: 5000,
        max_parallel: 2,
        batch_limit: 50,
        model: "test-model".to_string(),
        backend_host: "localhost:59999".to_string(),
        api_key: String::new(),
        backend_api_key: String::new(),
        benchmark_password: String::new(),
        retry_attempts: 1,
        retry_delay: 1,
        model_recheck_interval: 0,
        request_deadline: 0,
        backend_timeout: 120,
        llm_detect: false,
        benchmark: None,
        dataset: None,
        disable_cleanup: false,
        translation_syntax: TranslationSyntax::default(),
    }
}

/// Build the domain-layer config the HTTP handlers extract from app
/// data (`Data<Arc<ServerConfig>>`) for endpoint tests: the same
/// `Args` the test builds, mapped through
/// [`ServerConfig::from_args`] exactly like production startup does.
pub fn test_server_config(args: &Args) -> Arc<ServerConfig> {
    Arc::new(ServerConfig::from_args(args))
}

/// A mock provider that returns text with invisible Unicode characters (zero-width space + soft hyphen).
pub struct PollutedProvider;

#[async_trait::async_trait]
impl TranslateProvider for PollutedProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        // Returns "Hello\u{200B}wo\u{00AD}rld" (zero-width space + soft hyphen)
        Ok(TranslationResult {
            text: "Hello\u{200B}wo\u{00AD}rld".to_string(),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A mock provider that tracks how many times it's called.
pub struct CallCountProvider {
    pub call_count: Arc<Mutex<u32>>,
}

impl CallCountProvider {
    pub fn new() -> Self {
        CallCountProvider {
            call_count: Arc::new(Mutex::new(0)),
        }
    }
}

#[async_trait::async_trait]
impl TranslateProvider for CallCountProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        let mut count = self.call_count.lock().unwrap();
        *count += 1;
        Ok(TranslationResult {
            text: format!("Translated chunk {}", *count),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A mock provider that records the prompts it received: the last one
/// (for single-call assertions) plus the full history (so chunked
/// tests can pin every intermediate chunk, not just the last one).
pub struct CapturingProvider {
    pub last_prompt: Mutex<Option<Prompt>>,
    pub prompt_history: Mutex<Vec<Prompt>>,
}

impl CapturingProvider {
    pub fn new() -> Self {
        CapturingProvider {
            last_prompt: Mutex::new(None),
            prompt_history: Mutex::new(Vec::new()),
        }
    }
}

#[async_trait::async_trait]
impl TranslateProvider for CapturingProvider {
    async fn translate(&self, prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        self.prompt_history.lock().unwrap().push(prompt.clone());
        *self.last_prompt.lock().unwrap() = Some(prompt.clone());
        Ok(TranslationResult {
            text: "翻译结果".to_string(),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A mock provider that returns a response prefixed with a thinking block,
/// mimicking index-translate-style thinking-model output.
pub struct ThinkingBlockProvider;

#[async_trait::async_trait]
impl TranslateProvider for ThinkingBlockProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        let open = "\u{3c}think\u{3e}";
        let close = "\u{3c}/think\u{3e}";
        Ok(TranslationResult {
            text: format!("\n{open}deciding how to translate\n{close}\n你好，世界\n"),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A mock provider whose response consists of a thinking block only.
pub struct ThinkingOnlyProvider;

#[async_trait::async_trait]
impl TranslateProvider for ThinkingOnlyProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        let open = "\u{3c}think\u{3e}";
        let close = "\u{3c}/think\u{3e}";
        Ok(TranslationResult {
            text: format!("\n{open}no translation produced\n{close}\n"),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A mock provider whose backend returns an empty/whitespace body
/// (e.g. a misconfigured model).
pub struct EmptyResponseProvider;

#[async_trait::async_trait]
impl TranslateProvider for EmptyResponseProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        Ok(TranslationResult {
            text: "   ".to_string(),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A provider whose translate() fails with `BackendError::ModelNotFound`
/// whose message carries server-side details (backend URL + the
/// backend's full model list) — those details must reach the server log,
/// never the API response.
pub struct ModelNotFoundLeakProvider;

#[async_trait::async_trait]
impl TranslateProvider for ModelNotFoundLeakProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        Err(BackendError::ModelNotFound(
            "Model 'your-model' not available on http://192.168.77.42:11434. Available models: [\"model-a\", \"model-b\"]"
                .to_string(),
        ))
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A provider whose translate() fails with a retryable network error
/// whose message carries the backend URL.
pub struct RetryableLeakProvider;

#[async_trait::async_trait]
impl TranslateProvider for RetryableLeakProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        Err(BackendError::Retryable(
            "connection refused (os error 111) to http://192.168.77.42:11434/v1/chat/completions"
                .to_string(),
        ))
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A provider whose translate() fails with `BackendError::Other` carrying a
/// server-only URL (the catch-all branch of map_translation_error).
pub struct UnknownErrorProvider;

#[async_trait::async_trait]
impl TranslateProvider for UnknownErrorProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        Err(BackendError::Other(
            "backend http://10.1.2.3:9999 exploded".to_string(),
        ))
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A provider whose ping() fails with an error carrying the backend URL
/// (the shape OpenAiProvider::ping_backend produces when unreachable).
pub struct PingFailProvider;

#[async_trait::async_trait]
impl TranslateProvider for PingFailProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        Ok(TranslationResult {
            text: "x".to_string(),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Err(BackendError::Retryable(
            "Backend at http://192.168.77.42:11434 is not reachable".to_string(),
        ))
    }
}

/// A backend response consisting of a single trailing-punctuation mark
/// (e.g. `。`): improve_formatting peels marks the model added to a source
/// that had none, so the result would be `""` — that must fail with 502
/// like the empty-response case, not return an empty translation.
pub struct PunctuationOnlyProvider;

#[async_trait::async_trait]
impl TranslateProvider for PunctuationOnlyProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        Ok(TranslationResult {
            text: "。".to_string(),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// POST a minimal /translate request with the given provider; returns the
/// status and the raw body (the raw body lets leak assertions search the
/// exact bytes, not a re-serialized view).
pub async fn post_translate_with(
    provider: Arc<dyn TranslateProvider>,
    args: Args,
) -> (actix_web::http::StatusCode, String) {
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider,
        ProviderConfig {
            max_attempts: 1, // fail fast: no backoff sleeps in this test
            base_delay_ms: 1,
            ..Default::default()
        },
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(test_server_config(&args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(r#"{"q":"Hello world","source":"en","target":"zh"}"#)
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    let status = resp.status();
    let body = actix_test::read_body(resp).await;
    (status, String::from_utf8_lossy(&body).into_owned())
}

/// A provider whose translate() fails with `BackendError::Http(404)`
/// (e.g. the backend's routes changed).
pub struct Http404Provider;

#[async_trait::async_trait]
impl TranslateProvider for Http404Provider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        Err(BackendError::Http(404))
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A mock provider mimicking a thinking model's detection answer: a think
/// block followed by the expected "<language> <score>" line.
pub struct ThinkingDetectProvider;

#[async_trait::async_trait]
impl TranslateProvider for ThinkingDetectProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        let open = "\u{3c}think\u{3e}";
        let close = "\u{3c}/think\u{3e}";
        Ok(TranslationResult {
            text: format!("{open}the text looks English to me{close} English 95"),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A response with an opening thinking tag but no closing tag was cut off
/// mid-thought: /translate in index-translate mode must reject it (502)
/// instead of returning raw reasoning as the translation.
pub struct TruncatedThinkingProvider;

#[async_trait::async_trait]
impl TranslateProvider for TruncatedThinkingProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        let open = "\u{3c}think\u{3e}";
        Ok(TranslationResult {
            text: format!("{open}I should translate this as 你好，世界 because…"),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A mock provider that records the prompts it received (last one plus
/// full history) AND returns a response prefixed with a thinking block
/// (index-translate style).
pub struct ThinkingCapturingProvider {
    pub last_prompt: Mutex<Option<Prompt>>,
    pub prompt_history: Mutex<Vec<Prompt>>,
}

impl ThinkingCapturingProvider {
    pub fn new() -> Self {
        ThinkingCapturingProvider {
            last_prompt: Mutex::new(None),
            prompt_history: Mutex::new(Vec::new()),
        }
    }
}

#[async_trait::async_trait]
impl TranslateProvider for ThinkingCapturingProvider {
    async fn translate(&self, prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        self.prompt_history.lock().unwrap().push(prompt.clone());
        *self.last_prompt.lock().unwrap() = Some(prompt.clone());
        let open = "\u{3c}think\u{3e}";
        let close = "\u{3c}/think\u{3e}";
        Ok(TranslationResult {
            text: format!("{open}thinking about it{close}你好，世界"),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A mock provider whose detection response is not parseable as
/// "<language> <score>" (no language match, no score) → whatlang fallback.
pub struct UnparseableDetectProvider;

#[async_trait::async_trait]
impl TranslateProvider for UnparseableDetectProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        Ok(TranslationResult {
            text: "I genuinely cannot determine the language of this text".to_string(),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A mock provider whose backend call fails (e.g. backend down).
pub struct FailingDetectProvider;

#[async_trait::async_trait]
impl TranslateProvider for FailingDetectProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        // Http(500) is retryable (the 5xx-retry contract); with
        // max_attempts = 1 (see post_translate_with) the retry loop is
        // exhausted on the first attempt, so the detection call still
        // fails immediately and LlmDetector falls back to whatlang.
        Err(BackendError::Http(500))
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A mock provider whose response consists solely of invisible Unicode
/// (zero-width space + zero-width non-joiner + BOM): `cleanup_output`
/// strips all of them, leaving nothing behind — a backend failure
/// equivalent to an empty response (must fail, not echo the source).
pub struct InvisibleOnlyProvider;

#[async_trait::async_trait]
impl TranslateProvider for InvisibleOnlyProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        Ok(TranslationResult {
            text: "\u{200B}\u{200C}\u{FEFF}".to_string(),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A mock provider that returns the raw source text embedded in the
/// user prompt (the "English: {q}" line of the specified-source prompt
/// template), so batch tests can assert `translatedText[i]` corresponds
/// to `q[i]` even though the texts are translated concurrently.
pub struct PromptEchoProvider;

#[async_trait::async_trait]
impl TranslateProvider for PromptEchoProvider {
    async fn translate(&self, prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        let rest = prompt
            .user
            .split("English: ")
            .nth(1)
            .unwrap_or("")
            .split("\n\n")
            .next()
            .unwrap_or("")
            .trim()
            .to_string();
        Ok(TranslationResult {
            text: format!("{rest}-echo"),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A mock provider that tracks concurrent in-flight translate() calls
/// (for asserting that chunk fan-out is bounded by `--max-parallel`).
pub struct ConcurrencyProvider {
    pub current: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    pub peak: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    pub delay_ms: u64,
}

impl ConcurrencyProvider {
    pub fn new(delay_ms: u64) -> Self {
        ConcurrencyProvider {
            current: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            peak: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            delay_ms,
        }
    }
}

#[async_trait::async_trait]
impl TranslateProvider for ConcurrencyProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        let now = self
            .current
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
            + 1;
        self.peak
            .fetch_max(now, std::sync::atomic::Ordering::SeqCst);
        tokio::time::sleep(std::time::Duration::from_millis(self.delay_ms)).await;
        self.current
            .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        Ok(TranslationResult {
            text: "翻译结果".to_string(),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A mock provider that sleeps a fixed duration on EVERY translate()
/// call (then succeeds) and counts every call that reached it — the
/// shape for the budget-queue deadline test: one text holds the only
/// `--max-parallel` slot for longer than the request deadline, so the
/// sibling sits WAITING in the budget queue (its own backend call
/// never dispatched) when the deadline fires. The call count is the
/// observation point: exactly 1 proves the queued text was never sent
/// to the backend.
pub struct SlowCountingProvider {
    pub delay_ms: u64,
    pub call_count: std::sync::atomic::AtomicUsize,
}

impl SlowCountingProvider {
    pub fn new(delay_ms: u64) -> Self {
        SlowCountingProvider {
            delay_ms,
            call_count: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

#[async_trait::async_trait]
impl TranslateProvider for SlowCountingProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        self.call_count
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        tokio::time::sleep(std::time::Duration::from_millis(self.delay_ms)).await;
        Ok(TranslationResult {
            text: "翻译结果".to_string(),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A mock provider that always fails with a transient (retryable) error,
/// counting attempts — verifies the retry loop gives up after
/// `max_attempts` and drops the provider (a subsequent ping fails with
/// "No provider available").
pub struct AlwaysRetryableProvider {
    pub call_count: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl AlwaysRetryableProvider {
    pub fn new() -> Self {
        AlwaysRetryableProvider {
            call_count: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        }
    }
}

#[async_trait::async_trait]
impl TranslateProvider for AlwaysRetryableProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        self.call_count
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Err(BackendError::Retryable(
            "simulated network failure".to_string(),
        ))
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A factory that counts its `create()` calls and always returns the same
/// provider — for tests that must distinguish "the manager started a new
/// creation chain" (a factory call) from "the manager called the already
/// committed provider" (a provider call). The two counters move
/// differently exactly when the behavior under test drains one of the two
/// paths.
pub struct CountingFactory {
    pub call_count: Arc<std::sync::atomic::AtomicUsize>,
    provider: Arc<dyn TranslateProvider>,
}

impl CountingFactory {
    pub fn new(
        provider: Arc<dyn TranslateProvider>,
    ) -> (Arc<Self>, Arc<std::sync::atomic::AtomicUsize>) {
        let factory = Arc::new(Self {
            call_count: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            provider,
        });
        (factory.clone(), Arc::clone(&factory.call_count))
    }
}

impl ProviderFactory for CountingFactory {
    fn create(
        &self,
        _host: &str,
        _model: &str,
        _api_key: Option<&str>,
    ) -> Arc<dyn TranslateProvider> {
        self.call_count
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Arc::clone(&self.provider)
    }
}

/// A mock provider that serves both the detection call and the
/// translation call (for the `source = "auto"` + `--llm-detect` path): a
/// prompt asking for language detection gets a "<language> <score>"
/// answer; anything else gets a fixed translation and is recorded, so a
/// test can assert the translation prompt built with the detected
/// source language.
pub struct DetectThenTranslateProvider {
    pub last_prompt: Mutex<Option<Prompt>>,
}

impl DetectThenTranslateProvider {
    pub fn new() -> Self {
        DetectThenTranslateProvider {
            last_prompt: Mutex::new(None),
        }
    }
}

#[async_trait::async_trait]
impl TranslateProvider for DetectThenTranslateProvider {
    async fn translate(&self, prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        let is_detect_prompt = prompt.user.starts_with("Detect the language")
            || prompt.user.starts_with("检测以下文本的语言");
        if is_detect_prompt {
            return Ok(TranslationResult {
                text: "English 95".to_string(),
            });
        }
        *self.last_prompt.lock().unwrap() = Some(prompt.clone());
        Ok(TranslationResult {
            text: "翻译结果".to_string(),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A mock provider that is SLOW on language-detection prompts (~1200ms
/// sleep before answering) and instant on translation prompts. Pins that
/// `--request-deadline` covers the LLM-detection phase, not just the
/// translation pipeline: with `llm_detect` on and a 1s deadline, the
/// detection phase ALONE exceeds the deadline → 504, even though the
/// translation itself would finish instantly. Under the old semantics
/// (deadline wrapping only the translation join) this request returned
/// 200 after ~1.2s — so the test deterministically distinguishes the
/// two semantics without wall-clock tolerance games.
pub struct SlowDetectProvider;

#[async_trait::async_trait]
impl TranslateProvider for SlowDetectProvider {
    async fn translate(&self, prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        // Detection prompts start with "Detect the language" (default
        // syntax) or "检测以下文本的语言" (index-translate syntax) — see
        // PromptBuilder::build_detect_prompt; translation prompts say
        // "Translate ...".
        let is_detect_prompt = prompt.user.starts_with("Detect the language")
            || prompt.user.starts_with("检测以下文本的语言");
        if is_detect_prompt {
            tokio::time::sleep(std::time::Duration::from_millis(1200)).await;
            return Ok(TranslationResult {
                text: "English 95".to_string(),
            });
        }
        Ok(TranslationResult {
            text: "翻译结果".to_string(),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A mock provider that succeeds on every call but returns an EMPTY
/// response on the Nth call (1-based). The pipeline rejects the empty
/// response with a 502 error — but `translate` itself returned `Ok`, so
/// the ProviderManager never observes a failure and never drops the
/// provider. That matters for stop-flag tests: a `BackendError` failure
/// drops the provider, after which not-yet-stopped siblings fail at
/// provider *recreation* (against `from_provider`'s empty host) before
/// ever reaching the mock — passing call-count assertions for an
/// unrelated reason. An empty response leaves the provider alive, so a
/// sibling that is NOT stopped by the flag reaches the mock and is
/// counted: the call count then measures the flag itself.
pub struct NthCallEmptyProvider {
    pub empty_on: usize,
    pub call_count: std::sync::atomic::AtomicUsize,
}

impl NthCallEmptyProvider {
    pub fn new(empty_on: usize) -> Self {
        NthCallEmptyProvider {
            empty_on,
            call_count: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

#[async_trait::async_trait]
impl TranslateProvider for NthCallEmptyProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        let n = self
            .call_count
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
            + 1;
        let text = if n == self.empty_on {
            "   ".to_string()
        } else {
            "翻译结果".to_string()
        };
        Ok(TranslationResult { text })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A provider whose FIRST translate() call fails with a transient
/// (retryable) backend error and every later call succeeds — the shape
/// for the pipeline-level stop-signal test: text #1's backend call fails
/// (setting the request's stop flag), and text #2 — which already passed
/// the pipeline's entry-side flag check — must be skipped at the
/// manager's permit choke point instead of paying its own retry chain
/// against the same failing backend.
///
/// The first call fails only AFTER holding the permit for a short
/// wall-clock interval (50 ms): without the delay the whole failure
/// path (provider call → manager provider drop → pipeline flag set)
/// completes inside a single poll, so the sibling is skipped by the
/// pipeline's ENTRY-side check instead of the manager's permit-held
/// choke point (see
/// `test_batch_stop_flag_skips_sibling_at_manager_choke_point`).
pub struct FailFirstThenOkProvider {
    pub call_count: std::sync::atomic::AtomicUsize,
}

#[async_trait::async_trait]
impl TranslateProvider for FailFirstThenOkProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        let n = self
            .call_count
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
            + 1;
        if n == 1 {
            // Hold the only budget slot (with `max_parallel = 1` in the
            // consuming test) across a visible wall-clock interval so
            // the sibling blocks on the budget queue and can only be
            // drained at the manager's permit-held stop-signal re-check.
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            return Err(BackendError::Retryable(
                "simulated transient backend failure".to_string(),
            ));
        }
        Ok(TranslationResult {
            text: "翻译结果".to_string(),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A mock provider that returns a FIXED answer regardless of the prompt
/// (pins LLM-detector behavior against specific model answer shapes).
pub struct FixedAnswerProvider {
    pub answer: &'static str,
}

#[async_trait::async_trait]
impl TranslateProvider for FixedAnswerProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        Ok(TranslationResult {
            text: self.answer.to_string(),
        })
    }

    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A mock provider that answers every prompt with "English 95" and
/// counts calls — pins that `--llm-detect` batch /detect makes one
/// backend call per item (independent per-item detection, no batching
/// of the detection prompts).
pub struct CountingDetectProvider {
    pub call_count: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl CountingDetectProvider {
    pub fn new() -> Self {
        Self {
            call_count: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        }
    }
}

#[async_trait::async_trait]
impl TranslateProvider for CountingDetectProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        self.call_count
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(TranslationResult {
            text: "English 95".to_string(),
        })
    }

    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A mock provider that answers every prompt with an UNPARSEABLE LLM
/// answer (the same garbage text as `UnparseableDetectProvider`) and
/// counts calls — pins that a successful-but-unparseable LLM answer
/// does NOT set the request's detection stop flag (unlike a
/// provider-error round-trip): every sibling detection still makes its
/// own backend call.
pub struct CountingUnparseableDetectProvider {
    pub call_count: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl CountingUnparseableDetectProvider {
    pub fn new() -> Self {
        Self {
            call_count: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        }
    }
}

#[async_trait::async_trait]
impl TranslateProvider for CountingUnparseableDetectProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        self.call_count
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(TranslationResult {
            text: "I genuinely cannot determine the language of this text".to_string(),
        })
    }

    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A mock provider where ONLY the language-detection path fails
/// (detection prompts fail with a permanent backend error; everything
/// else translates normally). Pins the /translate response signal for
/// the case where LLM detection degraded to whatlang mid-request while
/// the translation itself succeeded.
pub struct DetectFailingProvider;

#[async_trait::async_trait]
impl TranslateProvider for DetectFailingProvider {
    async fn translate(&self, prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        // Detection prompts start with "Detect the language" (default
        // syntax) or "检测以下文本的语言" (index-translate syntax) — see
        // PromptBuilder::build_detect_prompt.
        let is_detect_prompt = prompt.user.starts_with("Detect the language")
            || prompt.user.starts_with("检测以下文本的语言");
        if is_detect_prompt {
            return Err(BackendError::Other(
                "simulated LLM detection failure".to_string(),
            ));
        }
        Ok(TranslationResult {
            text: "翻译结果".to_string(),
        })
    }

    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

/// A mock provider that answers detection prompts with an
/// UNPARSEABLE-BUT-SUCCESSFUL LLM answer (`Ok` with garbage the
/// detector cannot match) and translates normally. Pins the /translate
/// response signal for the "LLM answer unusable" failure mode: the
/// fallback happens INSIDE `LlmDetector` (no provider error, so the
/// provider is not dropped) and the translation still succeeds.
pub struct UnparseableDetectThenTranslateProvider;

#[async_trait::async_trait]
impl TranslateProvider for UnparseableDetectThenTranslateProvider {
    async fn translate(&self, prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        // Detection prompts start with "Detect the language" (default
        // syntax) or "检测以下文本的语言" (index-translate syntax) — see
        // PromptBuilder::build_detect_prompt.
        let is_detect_prompt = prompt.user.starts_with("Detect the language")
            || prompt.user.starts_with("检测以下文本的语言");
        let text = if is_detect_prompt {
            // Same unparseable answer shape as UnparseableDetectProvider
            // (no language name, no `<name> <score>` tail).
            "I genuinely cannot determine the language of this text".to_string()
        } else {
            "翻译结果".to_string()
        };
        Ok(TranslationResult { text })
    }

    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}
