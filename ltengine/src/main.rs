//! LTEngine — local, self-hosted AI translation API.
//!
//! This crate provides a LibreTranslate-compatible HTTP API powered by an
//! external inference backend via the OpenAI `/chat/completions` API.

mod app;
mod backend;
mod banner;
#[cfg(feature = "benchmark")]
mod benchmark;
mod benchmark_endpoint;
mod chunking;
mod cleanup;
mod cli;
mod config;
mod deadline;
mod detect;
mod detection;
mod endpoints;
mod error_response;
mod languages;
mod postprocess;
mod prompt;
mod request;
mod response;
mod static_handler;
mod translate;

use std::sync::Arc;

use clap::Parser;

use crate::app::{create_provider_manager, run_server};
use crate::cli::Args;

#[actix_web::main]
async fn main() -> std::io::Result<()> {
    // Structured logging: level controlled by RUST_LOG (default: info for
    // ltengine's own events — server lifecycle is visible by default,
    // retry/backoff chatter is debug; actix_server::worker is held at warn
    // so the 32× "shutting down idle worker" lines don't bury our own).
    // Must run before the provider manager is created so the initial
    // backend-probing logs go through tracing. Writes to stderr (the
    // previous eprintln! behavior) so stdout stays clean for program
    // output (banner, benchmark reports).
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                tracing_subscriber::EnvFilter::new("info,actix_server::worker=warn")
            }),
        )
        .init();

    let args = Arc::new(Args::parse());

    // Build the manager WITHOUT awaiting the initial backend probe; the
    // probe is started per mode below (background task in server mode,
    // awaited synchronously in benchmark mode).
    let provider_manager = create_provider_manager(&args);

    // If benchmark mode, run and exit
    #[cfg(feature = "benchmark")]
    if let Some(mode) = args.benchmark.as_ref() {
        // Benchmarks require an initialized provider (a benchmark
        // implies a working backend), so wait for initialization
        // synchronously here instead of warming it up in the
        // background.
        provider_manager.initialize().await;
        crate::benchmark::run_benchmark(&args, mode, &provider_manager).await;
        return Ok(());
    }
    // Exit non-zero (not Ok(())) so shell scripts/CI detect a
    // `--benchmark` invocation on a feature-off build as a
    // misconfiguration rather than a successful no-op.
    #[cfg(not(feature = "benchmark"))]
    if args.benchmark.is_some() {
        eprintln!("Benchmark feature not enabled. Rebuild with `--features benchmark`.");
        std::process::exit(1);
    }

    // Server mode: warm up the provider as a fire-and-forget background
    // task so the HTTP bind is NOT gated on backend reachability. Until
    // initialization completes, /health/backend reports "not
    // initialized" (503) and translation requests fall back to
    // on-first-use provider creation. `initialize()` logs both the
    // success and the failure case itself.
    tokio::spawn({
        let provider_manager = provider_manager.clone();
        async move {
            provider_manager.initialize().await;
        }
    });

    run_server(args, provider_manager).await
}

#[cfg(test)]
mod tests;
