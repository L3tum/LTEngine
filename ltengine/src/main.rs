//! LTEngine — local, self-hosted AI translation API.
//!
//! This crate provides a LibreTranslate-compatible HTTP API powered by an
//! external inference backend via the OpenAI `/chat/completions` API.

mod app;
mod backend;
mod banner;
#[cfg(feature = "benchmark")]
mod benchmark;
mod chunking;
mod cleanup;
mod cli;
mod detect;
mod detection;
mod endpoints;
mod error_response;
mod languages;
mod postprocess;
mod prompt;
mod request;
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

    let provider_manager = create_provider_manager(&args).await;

    // If benchmark mode, run and exit
    if let Some(ref mode) = args.benchmark {
        #[cfg(feature = "benchmark")]
        {
            crate::benchmark::run_benchmark(&args, mode, &provider_manager).await;
        }
        #[cfg(not(feature = "benchmark"))]
        {
            eprintln!("Benchmark feature not enabled. Rebuild with `--features benchmark`.");
        }
        return Ok(());
    }

    run_server(args, provider_manager).await
}

#[cfg(test)]
mod tests;
