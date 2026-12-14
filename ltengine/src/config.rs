//! Domain-layer server configuration.
//!
//! The domain modules (request validation, translation pipeline, language
//! detection, frontend settings, and the web benchmark endpoint) read
//! their settings from
//! [`ServerConfig`] — the domain-layer view of the server settings —
//! instead of from the CLI type (`crate::cli::Args`). The CLI type is a
//! parse-time concern (clap attributes, env vars, benchmark-mode fields);
//! [`ServerConfig::from_args`] is the single mapping point from that
//! parse-time type to the domain view, built once at startup and handed
//! to the HTTP handlers as app data.

use crate::cli::Args;
use crate::prompt::TranslationSyntax;

/// Domain-layer view of server settings, decoupled from the CLI type.
///
/// Carries EXACTLY the fields the domain modules read (request
/// validation, pipeline limits, detector selection, per-request
/// deadline, frontend settings, web-benchmark gate) — no more. Fields
/// that only the startup/CLI layer consumes (`host`, `port`, `model`,
/// `backend_host`, `backend_api_key`, the retry knobs,
/// `model_recheck_interval`, `backend_timeout`, the benchmark
/// mode/dataset arguments — the web benchmark endpoint needs only the
/// password, which IS a domain field here) stay on [`Args`]:
/// `app::create_provider_manager` maps the retry knobs onto
/// `ProviderConfig`, the startup warnings read the raw args, and
/// benchmark mode (CLI tooling, not the domain API) consumes its args
/// directly.
///
/// Immutable for the process lifetime: built once from the parsed CLI
/// args (`from_args`) before the server starts and shared as
/// `Arc<ServerConfig>` app data.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Server-side API key for incoming requests (empty = no API-key
    /// authentication). Request bodies must carry it when set; the
    /// comparison is constant-time.
    pub api_key: String,
    /// Maximum number of strings accepted in JSON `q` arrays (batch
    /// limit).
    pub batch_limit: usize,
    /// Maximum total character length of all source text in one request
    /// (requests exceeding it are rejected with 400).
    pub char_limit: usize,
    /// Maximum size of individual translation chunks (text longer than
    /// this is chunked and translated in parallel).
    pub chunk_size: usize,
    /// Whether post-processing cleanup of LLM output is disabled
    /// (cleanup is ON by default; `true` turns it off).
    pub disable_cleanup: bool,
    /// Whether language detection uses the LLM backend instead of the
    /// local whatlang heuristic (`--llm-detect`).
    pub llm_detect: bool,
    /// Per-request wall-clock deadline in seconds for a /translate or
    /// /detect request (0 = disabled).
    pub request_deadline: u64,
    /// Web benchmark gate: non-empty password required to run the
    /// benchmark from the hidden web page (`POST /run_benchmark`).
    /// Empty (the default) disables the web endpoint entirely (403
    /// "Benchmark is not enabled on this server"); the CLI benchmark
    /// mode is unaffected.
    #[cfg(feature = "benchmark")]
    pub benchmark_password: String,
    /// Server-level translation prompt syntax (the per-request `syntax`
    /// field overrides this per request).
    pub translation_syntax: TranslationSyntax,
}

impl ServerConfig {
    /// Build the domain-layer view from the CLI arguments.
    ///
    /// The single CLI → domain mapping point: every field the domain
    /// modules read is copied here, verbatim. A field silently dropped
    /// from this list (or mapped to the wrong source field) would make
    /// the corresponding CLI flag a no-op — the
    /// `test_server_config_from_args_maps_every_field` test pins the
    /// mapping with a distinct sentinel per field.
    pub fn from_args(args: &Args) -> Self {
        Self {
            api_key: args.api_key.clone(),
            batch_limit: args.batch_limit,
            char_limit: args.char_limit,
            chunk_size: args.chunk_size,
            disable_cleanup: args.disable_cleanup,
            llm_detect: args.llm_detect,
            request_deadline: args.request_deadline,
            #[cfg(feature = "benchmark")]
            benchmark_password: args.benchmark_password.clone(),
            translation_syntax: args.translation_syntax,
        }
    }
}
