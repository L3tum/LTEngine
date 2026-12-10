//! Optional per-request deadline wrapper shared by /translate and /detect.
//!
//! Both endpoints honor `--request-deadline` with the same shape: run a
//! future under a wall-clock timeout when a deadline is configured, run
//! it directly when it is not (`0` = disabled). This module holds that
//! shape once instead of duplicating the
//! `if deadline > 0 { timeout } else { direct }` branch at both sites.
//! The endpoint-specific expiry logging (each endpoint logs its own
//! message) stays at the call sites; the 504 wire error is built once
//! in [`deadline_error_response`].

use std::future::Future;
use std::time::Duration;

use crate::error_response::ErrorResponse;

/// Sentinel for "the wall-clock deadline expired before the wrapped
/// future completed". Carries no payload: the call site passed in the
/// configured deadline seconds and already knows them, so it builds its
/// own log line and wire error from that value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeadlineHit;

/// Run `fut`, bounding it by `deadline_secs` of wall-clock time only
/// when `deadline_secs > 0`.
///
/// * `deadline_secs == 0` (deadline disabled) — `fut` runs directly,
///   with no timeout.
/// * `deadline_secs > 0` — `fut` is wrapped in `tokio::time::timeout`;
///   completion returns the value, expiry returns [`DeadlineHit`]
///   (the wrapped value is dropped together with the timed-out future).
pub async fn run_with_deadline<F, T>(deadline_secs: u64, fut: F) -> Result<T, DeadlineHit>
where
    F: Future<Output = T>,
{
    if deadline_secs == 0 {
        return Ok(fut.await);
    }
    match tokio::time::timeout(Duration::from_secs(deadline_secs), fut).await {
        Ok(value) => Ok(value),
        Err(_elapsed) => Err(DeadlineHit),
    }
}

/// The 504 wire response for a request that hit `--request-deadline`.
///
/// Built ONCE here — in the module shared by /translate and /detect for
/// exactly this shape — instead of inline at both endpoint sites. The
/// two endpoint messages differ only in the stage word: pass
/// `"translation"` for the /translate message and `"detection"` for
/// the /detect message.
pub fn deadline_error_response(secs: u64, stage: &'static str) -> ErrorResponse {
    ErrorResponse {
        error: format!(
            "Request timed out after {}s waiting on the {stage} backend (see --request-deadline); try a smaller payload or a faster backend",
            secs
        ),
        status: 504,
    }
}
