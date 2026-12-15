//! JSON error responses for the HTTP layer.
//!
//! [`ErrorResponse`] is the wire shape of every non-2xx answer LTEngine
//! sends (a `{"error": "..."}` body plus an HTTP status), and the `Into`/
//! `ResponseError` impls let handlers return it directly.

use actix_web::http::StatusCode;
use actix_web::{HttpResponse, ResponseError, body::BoxBody};
use serde::Serialize;
use serde_json::to_string_pretty;
use std::fmt::{Display, Formatter, Result as FmtResult};

/// A JSON wire error (`{"error": "..."}` body plus HTTP status) — the
/// response shape of every non-2xx endpoint answer.
///
/// Implements [`ResponseError`] so handlers can return it directly.
/// The [`Display`] impl is NOT dead API: `ResponseError` declares
/// `Display` as a supertrait bound, so the impl is required for
/// compilation even though nothing in the crate formats an
/// `ErrorResponse` directly (see the impl for the details).
#[derive(Debug, Serialize)]
pub struct ErrorResponse {
    /// The client-facing error message (deliberately generic —
    /// server-side detail stays in the server log, not the wire).
    pub error: String,
    /// The HTTP status code to answer with.
    pub status: u16,
}

impl Display for ErrorResponse {
    /// Required by `ResponseError`'s `Display` supertrait bound
    /// (actix-web: `pub trait ResponseError: fmt::Debug + fmt::Display`).
    /// Nothing in the crate calls it — actix renders the JSON body
    /// through `ResponseError::error_response` — but deleting the impl
    /// breaks compilation of `impl ResponseError` below. Renders the
    /// pretty-serialized JSON body in case a future consumer (logging,
    /// error aggregation) does.
    fn fmt(&self, f: &mut Formatter) -> FmtResult {
        write!(
            f,
            "{}",
            to_string_pretty(self).expect("ErrorResponse is always serializable")
        )
    }
}

impl ResponseError for ErrorResponse {
    fn status_code(&self) -> StatusCode {
        StatusCode::from_u16(self.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR)
    }

    fn error_response(&self) -> HttpResponse<BoxBody> {
        HttpResponse::build(self.status_code())
            .json(serde_json::json!({"error": self.error.clone()}))
    }
}

impl From<actix_web::Error> for ErrorResponse {
    fn from(err: actix_web::Error) -> Self {
        let status = err.as_response_error().status_code().as_u16();
        // The full framework error string goes to the server log, not the
        // client: actix's payload/body-limit errors embed the CONFIGURED
        // limit size (and JSON errors can embed field paths), which is
        // server configuration, not request feedback.
        tracing::warn!(error = %err, "request payload error");
        ErrorResponse {
            error: "Invalid request payload".to_string(),
            status,
        }
    }
}
