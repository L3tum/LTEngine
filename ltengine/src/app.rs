//! Server setup and startup logic.

use std::sync::Arc;

use actix_web::{App, HttpServer};

use crate::backend::{ProviderConfig, ProviderManager};
use crate::banner::print_banner;
use crate::cli::Args;
use crate::config::ServerConfig;

/// Create the provider manager from CLI args.
///
/// Deliberately does NOT await the initial backend probe
/// (`ProviderManager::initialize`): the caller starts that as a
/// background task so the HTTP bind is not gated on backend
/// reachability (see `main`). Until the provider slot is filled,
/// `/health/backend` reports "not initialized" (503) and translation
/// requests fall back to on-first-use provider creation.
pub fn create_provider_manager(args: &Args) -> Arc<ProviderManager> {
    let backend_api_key = if args.backend_api_key.is_empty() {
        None
    } else {
        Some(args.backend_api_key.as_str())
    };
    let provider_config = ProviderConfig {
        max_attempts: args.retry_attempts,
        base_delay_ms: args.retry_delay,
        recheck_interval_secs: args.model_recheck_interval,
        max_parallel: args.max_parallel,
        timeout_secs: args.backend_timeout,
    };
    let provider_manager = Arc::new(ProviderManager::new(
        &args.backend_host,
        &args.model,
        backend_api_key,
        provider_config,
    ));

    // Start periodic rechecker if enabled
    if args.model_recheck_interval > 0 {
        provider_manager.start_rechecker();
    }

    provider_manager
}

/// Graceful-shutdown drain window (seconds) derived from the per-call
/// backend timeout.
///
/// The window should cover ONE in-flight backend call, since a single
/// translation can run up to `--backend-timeout` seconds (default
/// 120). Two adjustments:
///
/// * `--backend-timeout 0` disables the per-call timeout entirely, so a
///   hung call could otherwise hold the drain open indefinitely; fall
///   back to a fixed 30 s (also actix-server's own default worker
///   shutdown timeout).
/// * Cap at 120 s so a user-configured `--backend-timeout 3600` cannot
///   hold process shutdown for an hour.
///
/// Verification note: end-to-end drain behavior is verified by the
/// arithmetic test `test_shutdown_drain_secs_boundaries`
/// (`ltengine/src/tests/app.rs`) plus the manual shutdown procedure
/// only — there is no process-level SIGTERM drain test, so the SIGTERM
/// path is a documented-manual-verification area.
pub(crate) fn shutdown_drain_secs(backend_timeout_secs: u64) -> u64 {
    if backend_timeout_secs == 0 {
        30
    } else {
        backend_timeout_secs.min(120)
    }
}

/// A startup configuration choice that is safe to run but worth an
/// explicit warning. Each variant names ONE condition that
/// [`risky_default_warnings`] checks; the variants deliberately carry
/// no payload (the warning text is fixed per condition — the only
/// value embedded in any message is `--host`, read from the `Args`
/// at emit time).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RiskyDefault {
    /// `--request-deadline` is 0 (disabled): requests waiting for a
    /// backend-call slot can wait indefinitely on a slow/hung backend.
    RequestDeadlineDisabled,
    /// `--backend-timeout` is 0 (disabled): one hung backend call holds
    /// its `--max-parallel` slot unboundedly.
    BackendTimeoutDisabled,
    /// No `--api-key` configured AND the bind host is not loopback:
    /// the service (and the local LLM backend behind it) is reachable
    /// by any client on the network, unbounded.
    UnauthenticatedNonLoopback,
}

/// The risky-default startup warnings a given `Args` set fires, in
/// fixed order (deadline, timeout, auth exposure).
///
/// Pure and testable: it decides WHICH warnings fire without touching
/// stdout or the tracing subscriber, so the polarity of every
/// condition is pinned by tests ([`crate::tests::app`]).
///
/// Condition [`RiskyDefault::UnauthenticatedNonLoopback`] is
/// POLARITY-SENSITIVE: it fires iff `--api-key` is empty **AND**
/// `--host` is not `"127.0.0.1"`. The firing set must be exactly that
/// one corner of the (key empty / key set) x (loopback / non-loopback)
/// matrix. An accidental `||` would warn on safe deployments too —
/// the default key-empty loopback dev setup and any key-configured
/// non-loopback bind both become `true` — while the exposed
/// deployment (empty key, non-loopback bind) is the ONLY combination
/// that must warn.
pub(crate) fn risky_default_warnings(args: &Args) -> Vec<RiskyDefault> {
    let mut warnings = Vec::new();

    if args.request_deadline == 0 {
        warnings.push(RiskyDefault::RequestDeadlineDisabled);
    }

    if args.backend_timeout == 0 {
        warnings.push(RiskyDefault::BackendTimeoutDisabled);
    }

    // Condition: --api-key empty AND --host not loopback ("127.0.0.1").
    // The default host is 0.0.0.0, so the default deployment warns.
    if args.api_key.is_empty() && args.host != "127.0.0.1" {
        warnings.push(RiskyDefault::UnauthenticatedNonLoopback);
    }

    warnings
}

/// Print startup warnings about risky default configuration.
///
/// Iterates [`risky_default_warnings`] (the pure condition checks) and
/// emits each firing warning to stdout next to the banner (the
/// user-facing output channel) AND as `tracing::warn!` so it lands in
/// the structured logs too. The messages below are user-visible text
/// and must stay byte-stable: change them with intent, not incidentally.
fn warn_on_risky_defaults(args: &Args) {
    for warning in risky_default_warnings(args) {
        match warning {
            RiskyDefault::RequestDeadlineDisabled => {
                println!(
                    "WARNING: --request-deadline is 0 (disabled): requests waiting for a backend-call slot (--max-parallel) can wait INDEFINITELY if the backend is slow or hung. Set --request-deadline N so stalled requests fail with 504 after N seconds."
                );
                tracing::warn!(
                    "request_deadline is 0 (disabled): requests waiting for a backend-call slot can wait indefinitely when the backend is slow or hung; recommend setting --request-deadline"
                );
            }
            RiskyDefault::BackendTimeoutDisabled => {
                println!(
                    "WARNING: --backend-timeout is 0 (disabled): a single hung backend call holds its --max-parallel slot with no per-call timeout; combined with --request-deadline 0 this can wedge the whole server."
                );
                tracing::warn!(
                    "backend_timeout is 0 (disabled): one hung backend call holds its budget slot unboundedly (no per-call timeout)"
                );
            }
            RiskyDefault::UnauthenticatedNonLoopback => {
                println!(
                    "WARNING: no --api-key is configured and the server binds {} (condition: --api-key empty AND --host != '127.0.0.1'): any client on the network can use the service — and your local LLM backend — unbounded. Set --api-key or bind 127.0.0.1 for anything you expose.",
                    args.host
                );
                tracing::warn!(host = %args.host, "no --api-key configured and host is not loopback: the service is reachable beyond loopback and any client on the network can use the service and the backend unbounded; recommend setting --api-key or binding 127.0.0.1");
            }
        }
    }
}

/// Build the production Actix `App` — the exact middleware wraps,
/// app data registrations, and service routing that [`run_server`]
/// serves.
///
/// Extracted verbatim from `run_server` (its `App::new()…default_service`
/// chain) so the production wiring itself is testable: until now every
/// endpoint test built its own mirrored `App::new()`, so deleting a
/// route or a body-cap line from `run_server` would have passed the
/// full suite and the smoke test. Now
/// `tests::app::test_build_app_exposes_production_routes_and_body_caps`
/// executes this builder end-to-end and fails on exactly that drift.
/// `run_server` is the only caller: its `HttpServer` factory closure
/// clones the two `Arc`s (provider manager + domain-layer config) per
/// worker and hands them here.
///
/// The return type is the opaque actix-web-4.20 shape rather than a
/// bare `App`: `App` is generic over its endpoint service factory
/// (`App<T>`) with NO default parameter, and `App::new()` returns
/// `App<AppEntry>` where `AppEntry` lives in actix-web's private
/// `app_service` module — so the concrete type cannot be named from
/// here. The `impl ServiceFactory<…>` spelling below is the canonical
/// "returned from a fn" annotation actix-web itself pins in its own
/// `app.rs` tests (`can_be_returned_from_fn`).
pub(crate) fn build_app(
    provider_manager: Arc<ProviderManager>,
    server_config: Arc<ServerConfig>,
) -> App<
    impl actix_web::dev::ServiceFactory<
        actix_web::dev::ServiceRequest,
        Response = actix_web::dev::ServiceResponse<impl actix_web::body::MessageBody>,
        Config = (),
        InitError = (),
        Error = actix_web::Error,
    >,
> {
    App::new()
        // `X-Content-Type-Options: nosniff` on EVERY response (API
        // answers AND static files): stops MIME sniffing from
        // reinterpreting a response's bytes (e.g. serving embedded
        // content as executable script). Uses actix-web's built-in
        // `DefaultHeaders` middleware, whose documented semantics are
        // exactly "set the header if not already present" — a
        // hand-rolled Transform middleware would re-implement it.
        .wrap(
            actix_web::middleware::DefaultHeaders::new()
                .add(("X-Content-Type-Options", "nosniff"))
                // `Referrer-Policy` + `X-Frame-Options`: a legacy-browser
                // complement to the strict CSP the static handler sends
                // on every frontend response — CSP `frame-ancestors
                // 'none'` already blocks iframe embedding on modern
                // browsers, and the API key travels in the POST body,
                // never the URL. Older browsers ignore those CSP frame
                // directives, so these are defense-in-depth for them,
                // not a fix for an active leak.
                .add(("Referrer-Policy", "no-referrer"))
                .add(("X-Frame-Options", "DENY")),
        )
        // Gzip response compression (requires actix-web's
        // `compress-gzip` feature): clients that send
        // `Accept-Encoding: gzip` get compressed responses — the
        // ~500 KB frontend first load and JSON response bodies
        // shrink ~60-75%. Responses to clients that do NOT send
        // `Accept-Encoding` are byte-identical to before, so the
        // existing test suite (which never advertises the
        // encoding) is unaffected.
        .wrap(actix_web::middleware::Compress::default())
        .app_data(actix_web::web::Data::new(provider_manager.clone()))
        .app_data(actix_web::web::Data::new(server_config.clone()))
        // Pin the JSON body cap at 2 MiB — actix-web's CURRENT
        // `JsonConfig` default. This registration is a NO-OP on
        // the wire today; its purpose is that the boundary the
        // documented behavior rests on now lives in code, so a
        // future actix-web upgrade that changes its internal
        // default cannot silently change wire behavior. Oversized
        // JSON bodies get 413 from the extractor before
        // application code runs.
        .app_data(actix_web::web::JsonConfig::default().limit(2 * 1024 * 1024))
        // RAISE the form-urlencoded body cap from actix-web's 32
        // KiB default to 2 MiB — a DELIBERATE WIRE-BEHAVIOR CHANGE
        // (unlike the JSON pin above): all three content types
        // (JSON, form-urlencoded, multipart) now share the same
        // 2 MiB cap. The old 32 KiB cap 413'd
        // `application/x-www-form-urlencoded` requests at roughly
        // 3600 CJK characters (~9 bytes percent-encoded each)
        // even though `--char-limit` (default 50000 chars) would
        // have accepted them — LibreTranslate-compatible clients
        // posting urlencoded forms could never reach the
        // char limit. Oversized form bodies get 413 from the
        // extractor before application code runs.
        .app_data(actix_web::web::FormConfig::default().limit(2 * 1024 * 1024))
        // Cap multipart form bodies at 2 MiB TOTAL to match the
        // JSON/form caps above, overriding actix-multipart's 50
        // MiB library default (without this, multipart bodies were
        // accepted up to ~50 MiB while JSON and form bodies were
        // rejected at 2 MiB / 32 KiB respectively). Oversized
        // multipart bodies get 400 ("Invalid request payload")
        // from actix-multipart's error handling before
        // application code runs — NOT 413 like the JSON/form
        // caps above: actix-multipart's `ResponseError` impl maps
        // its `PayloadError::Overflow` to BAD_REQUEST (pinned by
        // tests::request::test_translate_multipart_oversized_body_rejected_by_extracted_limit).
        .app_data(
            actix_multipart::form::MultipartFormConfig::default().total_limit(2 * 1024 * 1024),
        )
        .service(crate::endpoints::get_languages)
        .service(crate::endpoints::get_frontend_settings)
        .service(crate::endpoints::health)
        .service(crate::endpoints::backend_health)
        .service(crate::translate::translate)
        .service(crate::endpoints::translate_file)
        .service(crate::detect::detect)
        .service(crate::endpoints::suggest)
        // Hidden, password-gated web benchmark endpoint (NOT part of
        // the LibreTranslate-compatible API surface — see
        // benchmark_endpoint.rs module docs for the check order and
        // why its response carries no CSP header).
        .service(crate::benchmark_endpoint::run_benchmark_endpoint)
        // Catch-all: any unmatched path goes to the static handler
        .default_service(actix_web::web::to(crate::static_handler::serve_static))
}

/// Start the HTTP server. The served application — all routes, the
/// body-cap registrations, and the security response headers — is
/// built by [`build_app`]; this function owns the bind coordinates,
/// signal handling, and the graceful-shutdown drain around the
/// `HttpServer` itself.
///
/// Signal semantics: SIGINT (Ctrl+C) and SIGTERM both start a BOUNDED
/// graceful stop — actix stops accepting new connections, keep-alive
/// connections stop taking new requests (draining), and in-flight
/// requests are allowed up to `shutdown_drain_secs` seconds to complete
/// before the workers are force-dropped. `tokio::signal::ctrl_c()` only
/// listens for SIGINT in the pinned tokio version, so SIGTERM — the
/// signal process supervisors send on stop — gets an explicit listener
/// (`wait_for_shutdown_signal`).
pub async fn run_server(
    args: Arc<Args>,
    provider_manager: Arc<ProviderManager>,
) -> std::io::Result<()> {
    let host = args.host.clone();
    let port = args.port;

    print_banner();
    warn_on_risky_defaults(&args);

    let backend_host = args.backend_host.clone();
    let model = args.model.clone();
    let retry_attempts = args.retry_attempts;
    let retry_delay = args.retry_delay;

    // Domain-layer view of the server settings, handed to the HTTP
    // handlers as app data (the handlers extract `Data<Arc<ServerConfig>>`
    // and read no clap fields). No HTTP handler needs the raw CLI args
    // anymore, so the app registers ONLY this config plus the provider
    // manager — the raw `Args` stay in `run_server` itself (bind
    // coordinates, startup warnings, provider-manager creation).
    let server_config = Arc::new(ServerConfig::from_args(&args));
    let provider_manager_for_shutdown = provider_manager.clone();

    // Bounded graceful-shutdown drain window (see `shutdown_drain_secs`):
    // after SIGINT/SIGTERM, in-flight requests are allowed up to this
    // long to finish before actix force-drops the workers.
    let drain_secs = shutdown_drain_secs(args.backend_timeout);

    let server = HttpServer::new(move || {
        // The production `App` (middleware wraps, app data, routes)
        // is built by `build_app` — extracted from this closure so a
        // test can execute the production wiring itself instead of a
        // mirrored copy (see `build_app`). The closure clones the two
        // `Arc`s per worker (one app instance per actix worker).
        build_app(provider_manager.clone(), server_config.clone())
    })
    // actix-server installs its own OS signal handlers by default
    // (SIGTERM -> graceful stop, SIGINT/SIGQUIT -> FORCE stop), which
    // would race our handler below and reset in-flight connections on
    // Ctrl-C before any drain can happen. We own signal handling, so
    // disable actix's built-in handling.
    .disable_signals()
    // Worker drain bound for graceful stop (actix default is 30 s).
    .shutdown_timeout(drain_secs)
    .bind((host.clone(), port))?
    .run();

    // Handle for issuing commands to the running server. `stop(true)`
    // is the actix graceful-stop API (actix-server 2.9.x): the server's
    // command loop executes the Stop command by waiting for every
    // worker to drain its in-flight connections (bounded by
    // `shutdown_timeout` above) before signalling completion, so
    // awaiting `stop(true)` blocks until the drain is done.
    let server_handle = server.handle();

    println!("Running on: http://{}:{}", host, port);
    println!("Using backend: {} (model: {})", backend_host, model);
    println!("Health endpoints: GET /health (service), GET /health/backend (backend status)");
    println!(
        "Provider will retry {} times with base delay {}ms for transient errors",
        retry_attempts, retry_delay
    );
    println!(
        "Backend-call budget: {} in-flight LLM call(s) process-wide (--max-parallel), backend call timeout {}s (--backend-timeout){}",
        args.max_parallel,
        args.backend_timeout,
        if args.request_deadline > 0 {
            format!(
                ", per-request deadline {}s (--request-deadline)",
                args.request_deadline
            )
        } else {
            String::new()
        }
    );
    println!(
        "On SIGINT/SIGTERM: in-flight requests are given up to {}s to complete",
        drain_secs
    );

    // SIGINT/SIGTERM start the bounded graceful stop described above;
    // the server-task branch covers the server terminating on its own.
    //
    // The server future is spawned as a task rather than selected on
    // directly: `tokio::select!` stops polling a branch's future once
    // another branch wins, and `ServerHandle::stop(true)` only
    // completes once the SERVER future itself processes the Stop
    // command and waits out the worker drain — so it would deadlock if
    // the server future were not polled while we awaited the stop.
    // (Selecting on the future by value would be even worse: dropping
    // the Server future force-stops every worker — actix-server
    // `ServerInner::drop` — resetting in-flight connections instead of
    // draining them.)
    let server_task = tokio::spawn(server);

    tokio::select! {
        join_result = server_task => match join_result {
            Ok(result) => result,
            Err(_) => Err(std::io::Error::other(
                "server task failed to join",
            )),
        },
        _ = wait_for_shutdown_signal() => {
            tracing::info!(
                drain_secs,
                "SIGINT/SIGTERM received; draining in-flight requests (up to {drain_secs}s) before workers stop"
            );
            // Bounded graceful stop: the acceptor stops, draining
            // connections finish their in-flight requests (or are
            // force-dropped after `drain_secs`), and this await
            // resolves only once every worker has reported. The
            // spawned server task keeps polling the server future,
            // which is what actually executes the drain.
            server_handle.stop(true).await;
            // Stop the periodic rechecker task.
            provider_manager_for_shutdown.shutdown();
            Ok(())
        }
    }
}

/// Awaits the next shutdown signal: SIGINT or SIGTERM on Unix
/// (Ctrl+C on Windows).
///
/// `tokio::signal::ctrl_c()` registers only SIGINT on Unix in the
/// pinned tokio version, so SIGTERM — what systemd/Docker/k8s send on
/// stop — needs its own listener. Without one, SIGTERM would exit the
/// process via the default signal action before any drain can happen.
async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut sigterm =
            signal(SignalKind::terminate()).expect("failed to register SIGTERM listener");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = sigterm.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}
