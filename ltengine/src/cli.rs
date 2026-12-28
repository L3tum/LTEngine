//! Command-line argument parsing.

use clap::{Parser, ValueEnum};

use crate::prompt::TranslationSyntax;

/// Output format for benchmark results.
#[derive(Debug, Clone, Default, ValueEnum)]
pub enum BenchmarkMode {
    /// Print benchmark results as plain text (default)
    #[default]
    Text,
    /// Generate a self-contained HTML report with charts and expandable details
    Html,
}

/// Reject an empty or whitespace-only `--backend-host` at PARSE time
/// (clap applies the parser to `LTE_BACKEND_HOST` values the same way
/// it applies it to the flag): an empty host would build the base URL
/// `"http://"`, so every request would instant-fail transport and burn
/// the full retry chain (~15 s at defaults: instant transport
/// failures + 1+2+4+8 s backoff) before a misleading 503 "Backend
/// temporarily unavailable" — a startup config error is the right
/// failure mode for this operator misconfiguration (same house
/// pattern as the `char_limit`/`batch_limit` `range(1..)` floors).
/// Surrounding whitespace is trimmed before the value is returned, so a
/// padded value (" localhost:11434 ") does not survive into URL
/// construction as `http:// localhost:11434/...`.
fn non_empty_backend_host(host: &str) -> Result<String, String> {
    if host.trim().is_empty() {
        Err(format!(
            "backend host must not be empty or whitespace-only \
             (e.g. 'localhost:11434' or 'http://ollama:11434'); got {host:?}"
        ))
    } else {
        Ok(host.trim().to_string())
    }
}

/// CLI arguments for LTEngine.
#[derive(Parser, Debug, Clone)]
#[command(version, about, long_about = None)]
pub struct Args {
    /// Hostname to bind to (env var: LTE_HOST)
    #[arg(long, env = "LTE_HOST", default_value = "0.0.0.0")]
    pub host: String,

    /// Port to bind to (env var: LTE_PORT)
    #[arg(short, long, env = "LTE_PORT", default_value_t = 5050)]
    pub port: u16,

    /// Maximum total length of all source text, in characters (not
    /// bytes); requests exceeding this are rejected (must be >= 1)
    /// (env var: LTE_CHAR_LIMIT)
    ///
    /// The floor exists because `--char-limit 0` is a footgun, not a
    /// setting: with a limit of 0 every non-empty `/translate` request
    /// is rejected with 400 — the service comes up healthy but can
    /// never translate anything, silently.
    #[arg(
        long,
        env = "LTE_CHAR_LIMIT",
        default_value_t = 50000,
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..)
    )]
    pub char_limit: usize,

    /// Maximum size of individual translation chunks, in characters
    /// (must be >= 256) (env var: LTE_CHUNK_SIZE)
    ///
    /// The floor exists because chunk sizes below ~256 characters produce
    /// incoherent translations (the model loses sentence context). The
    /// fan-out ceiling lives on the translation side instead: one text
    /// may produce at most 2048 chunks (backend calls) per request
    /// (`MAX_CHUNKS_PER_TEXT`); beyond that the request is rejected with
    /// 400 rather than fanning out tens of thousands of round-trips.
    #[arg(
        long,
        env = "LTE_CHUNK_SIZE",
        default_value_t = 5000,
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(256..)
    )]
    pub chunk_size: usize,

    /// Maximum number of concurrent backend LLM calls **process-wide** (one shared semaphore): chunks of a long text, the texts of a batch `q`, and (with `--llm-detect`) detection calls from ALL requests acquire a permit from this bound (must be >= 1) (env var: LTE_MAX_PARALLEL)
    ///
    /// The default is `crate::backend::DEFAULT_MAX_PARALLEL` — the
    /// single source of truth shared with `ProviderConfig::default()`
    /// (parity pinned by the drift-guard test
    /// `test_cli_default_values_match_provider_config_default`).
    #[arg(
        long,
        env = "LTE_MAX_PARALLEL",
        default_value_t = crate::backend::DEFAULT_MAX_PARALLEL,
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..)
    )]
    pub max_parallel: usize,

    /// Maximum number of strings accepted in JSON q arrays (must be >= 1) (env var: LTE_BATCH_LIMIT)
    ///
    /// The floor exists because `--batch-limit 0` is a footgun, not a
    /// setting: with a limit of 0 every batch `q` request (any array
    /// of one or more strings) is rejected with 400 — the service
    /// comes up healthy but can never accept a batch, silently.
    #[arg(
        long,
        env = "LTE_BATCH_LIMIT",
        default_value_t = 50,
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..)
    )]
    pub batch_limit: usize,

    /// AI model to use (passed to the backend provider; choose a fitting model
    /// supported by your backend) (env var: LTE_MODEL)
    #[arg(short = 'm', long, env = "LTE_MODEL", default_value = "your-model")]
    pub model: String,

    /// Backend host (e.g., "localhost:11434" for Ollama, or full URL like "http://ollama:11434") (env var: LTE_BACKEND_HOST)
    ///
    /// An empty or whitespace-only value is rejected at startup with a
    /// configuration error (surrounding whitespace is trimmed) — see
    /// `non_empty_backend_host`.
    #[arg(
        long,
        env = "LTE_BACKEND_HOST",
        default_value = "localhost:11434",
        value_parser = non_empty_backend_host
    )]
    pub backend_host: String,

    /// Set an API key (optional, for authenticating translation requests to the API) (env var: LTE_API_KEY)
    #[arg(long, env = "LTE_API_KEY", default_value = "")]
    pub api_key: String,

    /// Set a backend API key (optional, for authenticating with the external backend) (env var: LTE_BACKEND_API_KEY)
    #[arg(
        long = "backend-api-key",
        env = "LTE_BACKEND_API_KEY",
        default_value = ""
    )]
    pub backend_api_key: String,

    /// Maximum number of retry attempts for provider creation and
    /// translation requests (env var: LTE_RETRY_ATTEMPTS).
    ///
    /// Bounded to 1..=20: with exponential backoff (base `--retry-delay`,
    /// each individual wait clamped at 60 s) attempts past ~20 buy
    /// almost no recovery — a backend still down after 20 attempts
    /// needs operator action, not more backoff — and an unbounded value
    /// is a footgun for the backoff exponent (`2^(attempt-1)` overflows
    /// a 64-bit integer at attempt 64).
    ///
    /// The default is `crate::backend::DEFAULT_MAX_ATTEMPTS` — the
    /// single source of truth shared with `ProviderConfig::default()`
    /// (parity pinned by the drift-guard test
    /// `test_cli_default_values_match_provider_config_default`).
    #[arg(
        long,
        env = "LTE_RETRY_ATTEMPTS",
        default_value_t = crate::backend::DEFAULT_MAX_ATTEMPTS,
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..=20)
    )]
    pub retry_attempts: usize,

    /// Base delay in milliseconds for exponential backoff (1000ms → 1s, 2s, 4s...) (env var: LTE_RETRY_DELAY)
    ///
    /// The default is `crate::backend::DEFAULT_BASE_DELAY_MS` — the
    /// single source of truth shared with `ProviderConfig::default()`
    /// (parity pinned by the drift-guard test
    /// `test_cli_default_values_match_provider_config_default`).
    #[arg(long, env = "LTE_RETRY_DELAY", default_value_t = crate::backend::DEFAULT_BASE_DELAY_MS)]
    pub retry_delay: u64,

    /// Interval in seconds for periodic model availability rechecks (0 to disable) (env var: LTE_MODEL_RECHECK_INTERVAL)
    ///
    /// The default is `crate::backend::DEFAULT_RECHECK_INTERVAL_SECS`
    /// — the single source of truth shared with
    /// `ProviderConfig::default()` (parity pinned by the drift-guard
    /// test `test_cli_default_values_match_provider_config_default`).
    #[arg(long, env = "LTE_MODEL_RECHECK_INTERVAL", default_value_t = crate::backend::DEFAULT_RECHECK_INTERVAL_SECS)]
    pub model_recheck_interval: u64,

    /// Per-request deadline in seconds for the whole translation request
    /// (detection + all chunks, all retries). 0 disables the deadline
    /// (default: a long local job is allowed to run to completion).
    /// When set, a request that exceeds the deadline fails with 504
    /// instead of holding a slot in the backend-call budget indefinitely
    /// (env var: LTE_REQUEST_DEADLINE)
    #[arg(long, env = "LTE_REQUEST_DEADLINE", default_value_t = 0)]
    pub request_deadline: u64,

    /// Timeout in seconds for a single backend HTTP call (connection +
    /// full response). Bounds a hung backend so one call cannot hold a
    /// slot in the backend-call budget forever; 0 disables the per-call
    /// timeout entirely (env var: LTE_BACKEND_TIMEOUT)
    ///
    /// The default is `crate::backend::DEFAULT_TIMEOUT_SECS` — the
    /// single source of truth shared with `ProviderConfig::default()`
    /// (parity pinned by the drift-guard test
    /// `test_cli_default_values_match_provider_config_default`).
    #[arg(long, env = "LTE_BACKEND_TIMEOUT", default_value_t = crate::backend::DEFAULT_TIMEOUT_SECS)]
    pub backend_timeout: u64,

    /// Enable language detection via LLM (env var: LTE_LLM_DETECT)
    #[arg(long = "llm-detect", env = "LTE_LLM_DETECT", action)]
    pub llm_detect: bool,

    /// Run a benchmark against a dataset and exit (env var: LTE_BENCHMARK). Options: "text" or "html"
    #[arg(long, env = "LTE_BENCHMARK")]
    pub benchmark: Option<BenchmarkMode>,

    /// Path to the benchmark dataset JSON file (env var: LTE_DATASET)
    #[arg(long, env = "LTE_DATASET")]
    pub dataset: Option<String>,

    /// Password required to run the benchmark from the hidden web page
    /// (`/benchmark.html` + `POST /run_benchmark`); env var binding:
    /// `LTE_BENCHMARK_PASSWORD`. When empty (the default) the web
    /// benchmark endpoint refuses every run with 403 ("Benchmark is not
    /// enabled on this server") — the CLI benchmark mode (`--benchmark`)
    /// is unaffected and needs no password. The value is only ever
    /// compared to a submission (constant-time); it is never logged and
    /// never sent to the backend.
    #[arg(long, env = "LTE_BENCHMARK_PASSWORD", default_value = "")]
    pub benchmark_password: String,

    /// Disable Unicode cleanup of LLM output (cleanup is ON by default; use --disable-cleanup to turn it off) (env var: LTE_DISABLE_CLEANUP)
    #[arg(long, env = "LTE_DISABLE_CLEANUP", action)]
    pub disable_cleanup: bool,

    /// Translation prompt syntax: "default" (current behavior) or "index-translate"
    /// (instTrans prompt format) (env var: LTE_TRANSLATION_SYNTAX)
    #[arg(long, env = "LTE_TRANSLATION_SYNTAX", default_value_t)]
    pub translation_syntax: TranslationSyntax,
}
