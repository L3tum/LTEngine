//! POST /run_benchmark — the password-gated web benchmark endpoint.
//!
//! Runs the embedded benchmark dataset against the configured backend
//! and answers with the rendered HTML report. The page that posts here
//! is the hidden `resources/benchmark.html` (footer-linked from the
//! homepage); the endpoint is deliberately NOT part of the
//! LibreTranslate-compatible API surface: no JSON/multipart dispatch,
//! no `api_key` field — the one real client is the static form's
//! `application/x-www-form-urlencoded` POST.
//!
//! Check order (each rejection fires BEFORE the work of the next):
//! 1. Feature-off build (`--no-default-features`): the route stays
//!    registered but answers 501 (the same sentence as the CLI's own
//!    feature-off message from `main.rs`, with the terminal backticks
//!    omitted for the JSON-safe wire body).
//! 2. Content-type dispatch + body parse: anything other than
//!    `application/x-www-form-urlencoded` gets 400
//!    `"Unsupported content-type"` (the house message from
//!    `crate::request::parse_payload`); an unparseable or over-cap body
//!    gets actix's extractor error mapped through
//!    [`ErrorResponse::from`] (413 for the registered 2 MiB cap).
//! 3. `config.benchmark_password` empty → 403 `"Benchmark is not
//!    enabled on this server"` (the endpoint runs nothing when the
//!    operator never set a password).
//! 4. Missing or wrong password → 403 `"Invalid benchmark password"`
//!    (constant-time comparison of the submitted value; an absent
//!    field is treated as a mismatch, exactly like `api_key`).
//! 5. Single-flight guard: a second submitter while a run is in
//!    progress gets 409 `"Benchmark is already running"` immediately
//!    rather than queueing behind a run that can last minutes (the
//!    embedded dataset is 32 items × up to the full retry chain each,
//!    all serial).
//! 6. The run itself: the embedded dataset only (the CLI's `--dataset`
//!    file path is never reachable from HTTP), item-error policy
//!    `Abort` — the first item's backend failure aborts the whole run
//!    and the typed error is mapped to the wire via
//!    [`crate::translate::map_translation_error`] (identical
//!    status/message to `/translate` for the same failure). The
//!    backend error's payload (backend URL, model list, raw message)
//!    goes to the server log only.
//!
//! The success response is `text/html; charset=utf-8` with NO
//! `Content-Security-Policy` header — the app-wide `DefaultHeaders`
//! middleware attaches only the nosniff/referrer/frame headers, and
//! the static handler's CSP (with its `'unsafe-eval'` +
//! `script-src 'self'` that would kill the report's inline script
//! blocks — a hand-rolled `<canvas>` bar chart) belongs to the
//! static page path, not to API response bodies. Every HTTP response
//! still carries `X-Content-Type-Options: nosniff`, and
//! `X-Frame-Options: DENY` keeps the report out of third-party frames.
//!
//! The run itself is deliberately NOT wrapped by `--request-deadline`:
//! with `--backend-timeout 0` and a hung backend the single-flight
//! lock can be held indefinitely, so subsequent `POST /run_benchmark`
//! submissions 409 until the server restarts.

use actix_web::{HttpRequest, HttpResponse, post, web};
use std::sync::Arc;

#[cfg(feature = "benchmark")]
use actix_web::FromRequest;
#[cfg(feature = "benchmark")]
use serde::Deserialize;
#[cfg(feature = "benchmark")]
use std::sync::LazyLock;

use crate::backend::ProviderManager;
use crate::config::ServerConfig;
use crate::error_response::ErrorResponse;

/// Single-flight guard for benchmark runs: at most one run executes
/// process-wide. A second submitter is rejected immediately (409)
/// rather than queued behind a run that can last minutes — the run is
/// serial per-item, so queueing would only multiply the user-visible
/// wait without adding any work (the process-wide `--max-parallel`
/// budget already bounds in-flight backend calls).
///
/// `pub(crate)`: the crate's test modules pin the 409 path by holding
/// the lock themselves (no live run needed).
#[cfg(feature = "benchmark")]
pub(crate) static BENCHMARK_RUN_LOCK: LazyLock<tokio::sync::Mutex<()>> =
    LazyLock::new(|| tokio::sync::Mutex::new(()));

/// The form's wire shape: the single `password` field. Absent is
/// treated as a mismatch (same semantics as `api_key`).
#[cfg(feature = "benchmark")]
#[derive(Debug, Deserialize)]
struct BenchmarkRequest {
    /// The submitted `--benchmark-password` value.
    password: Option<String>,
}

/// POST /run_benchmark — run the embedded benchmark dataset against
/// the configured backend and answer with the rendered HTML report.
///
/// See the module docs for the check order and the rejection messages.
#[post("/run_benchmark")]
pub async fn run_benchmark_endpoint(
    req: HttpRequest,
    payload: web::Payload,
    config: web::Data<Arc<ServerConfig>>,
    provider_manager: web::Data<Arc<ProviderManager>>,
) -> Result<HttpResponse, ErrorResponse> {
    #[cfg(not(feature = "benchmark"))]
    {
        // Feature-off build: the route stays registered (stable route
        // table across feature combinations) but runs nothing.
        let _ = (req, payload, config, provider_manager);
        return Err(ErrorResponse {
            error: "Benchmark feature not enabled. Rebuild with --features benchmark.".to_string(),
            status: 501,
        });
    }

    #[cfg(feature = "benchmark")]
    {
        // form-urlencoded-only dispatch (the static form's content
        // type; JSON/multipart/text all get the house 400).
        let content_type = req
            .headers()
            .get(actix_web::http::header::CONTENT_TYPE)
            .map(|h| h.to_str().unwrap_or("").to_ascii_lowercase())
            .unwrap_or_default();
        if !content_type.starts_with("application/x-www-form-urlencoded") {
            return Err(ErrorResponse {
                error: "Unsupported content-type".to_string(),
                status: 400,
            });
        }

        let body: BenchmarkRequest =
            web::Form::<BenchmarkRequest>::from_request(&req, &mut payload.into_inner())
                .await
                .map_err(ErrorResponse::from)?
                .into_inner();

        // Disabled gate (checked before the password comparison so
        // an operator can tell "not configured" from "wrong"): no
        // password configured → the endpoint runs nothing.
        if config.benchmark_password.is_empty() {
            return Err(ErrorResponse {
                error: "Benchmark is not enabled on this server".to_string(),
                status: 403,
            });
        }

        // Constant-time password comparison (the exact
        // `crate::request::validate_q_params` pattern; an absent
        // field is treated as a mismatch). The password value itself
        // is never logged.
        let password_matches = body
            .password
            .as_ref()
            .map(|key| {
                subtle::ConstantTimeEq::ct_eq(key.as_bytes(), config.benchmark_password.as_bytes())
                    .into()
            })
            .unwrap_or(false);
        if !password_matches {
            tracing::warn!("benchmark run rejected: missing or invalid benchmark password");
            return Err(ErrorResponse {
                error: "Invalid benchmark password".to_string(),
                status: 403,
            });
        }

        // Single-flight: reject a concurrent submitter instead of
        // queueing it behind a run that can last minutes. The guard
        // stays alive until the handler returns — dropping it early
        // would release the lock mid-run (it is deliberately never
        // read; its only job is holding the lock).
        #[allow(unused_variables)]
        let run_guard = match BENCHMARK_RUN_LOCK.try_lock() {
            Ok(guard) => guard,
            Err(_) => {
                tracing::warn!("benchmark run rejected: another run is already in progress");
                return Err(ErrorResponse {
                    error: "Benchmark is already running".to_string(),
                    status: 409,
                });
            }
        };

        // The embedded dataset only (never the CLI's --dataset file).
        let run = match crate::benchmark::run_benchmark_core(
            crate::benchmark::DEFAULT_DATASET,
            config.llm_detect,
            config.translation_syntax,
            &provider_manager,
            crate::benchmark::ItemErrorPolicy::Abort,
            &|done, total, _source_language, _target_language, llm, whatlang| {
                let llm_field = llm.map(|(name, conf)| format!("{name} {conf}%"));
                let whatlang_field = format!("{} {}%", whatlang.0, whatlang.1);
                tracing::info!(
                    done,
                    total,
                    llm_detected = llm_field.as_deref(),
                    whatlang_detected = whatlang_field.as_str(),
                    "benchmark item processed"
                );
            },
        )
        .await
        {
            Ok(run) => run,
            // First item's backend failure under the Abort policy: map
            // the typed error exactly like /translate does (identical
            // status/message), keeping the backend error's payload
            // (backend URL, model list, raw message) in the server log
            // only.
            Err(crate::benchmark::BenchmarkRunError::ItemFailed { index, error }) => {
                tracing::warn!(item = index, error = %error, "benchmark run aborted on the first item's backend failure");
                return Err(crate::translate::map_translation_error(&error));
            }
            // Unreachable on the web path: the endpoint feeds the core
            // the embedded dataset — valid, non-empty JSON shipped in
            // the binary — so parse/empty can only happen if the
            // embedded file itself is corrupted (a build-time bug).
            Err(
                e @ (crate::benchmark::BenchmarkRunError::DatasetParse(_)
                | crate::benchmark::BenchmarkRunError::EmptyDataset),
            ) => {
                tracing::error!(error = ?e, "embedded benchmark dataset failed to load");
                return Err(ErrorResponse {
                    error: "Benchmark dataset is unavailable".to_string(),
                    status: 500,
                });
            }
        };

        let html = crate::benchmark::render_html_report(&run);
        Ok(HttpResponse::Ok()
            .content_type("text/html; charset=utf-8")
            .body(html))
    }
}
