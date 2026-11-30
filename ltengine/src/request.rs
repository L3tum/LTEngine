//! Request models, parsing, and validation.

use actix_multipart::form::{MultipartForm, text::Text as MPText};
use actix_web::{FromRequest, HttpRequest, http::header, web};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::cli::Args;
use crate::error_response::ErrorResponse;
use crate::prompt::TranslationSyntax;

/// Represents either a single query string or a batch of strings.
#[derive(Debug, Deserialize, Serialize, Clone, PartialEq, Eq)]
#[serde(untagged)]
pub enum QueryText {
    Single(String),
    Batch(Vec<String>),
}

impl QueryText {
    /// View the underlying strings as a slice.
    pub fn as_slice(&self) -> &[String] {
        match self {
            QueryText::Single(q) => std::slice::from_ref(q),
            QueryText::Batch(q) => q.as_slice(),
        }
    }

    /// True if this is a batch (array).
    pub fn is_batch(&self) -> bool {
        matches!(self, QueryText::Batch(_))
    }

    /// True if the query is missing or any item is blank.
    pub fn is_empty_or_blank(&self) -> bool {
        let items = self.as_slice();
        items.is_empty() || items.iter().any(|q| q.trim().is_empty())
    }

    /// Total character length of all items (characters, not bytes — so CJK
    /// text counts one per character, matching `--chunk-size` semantics).
    pub fn total_len(&self) -> usize {
        self.as_slice().iter().map(|s| s.chars().count()).sum()
    }

    /// Build the response shape for translated text (string or array).
    pub fn shaped_translated_text(&self, translated_texts: Vec<String>) -> Value {
        if self.is_batch() {
            serde_json::json!(translated_texts)
        } else {
            serde_json::json!(
                translated_texts
                    .into_iter()
                    .next()
                    .map_or(Value::Null, Value::String)
            )
        }
    }

    /// Build an empty alternatives array with the correct shape.
    pub fn shaped_empty_alternatives(&self) -> Value {
        if self.is_batch() {
            Value::Array(
                (0..self.as_slice().len())
                    .map(|_| Value::Array(Vec::new()))
                    .collect(),
            )
        } else {
            Value::Array(Vec::new())
        }
    }
}

/// Full translation request body (JSON, form, or multipart).
///
/// ### `q` composition semantics
///
/// `q` is interpreted relative to the effective `syntax`:
///
/// * `syntax = "default"` — `q` is always the raw source text.
/// * `syntax = "index-translate"` — `q` is the raw source text, inserted
///   verbatim beneath the generic Chinese instruction line
///   (`请将以下{source}文本翻译为{target}，…`) — directly, or inside the
///   instTrans constraint scaffold when the first-class
///   `inst_trans_hard` / `inst_trans_soft` / `inst_trans_genre` fields are
///   set (server-assembled and validated against the chunk/character
///   limits).
#[derive(Debug, Deserialize, Serialize)]
pub struct TranslateRequest {
    /// Source text to translate (string or string array).
    /// With `syntax = "index-translate"` this is the raw source text, which
    /// the server inserts verbatim beneath the instruction line.
    pub q: Option<QueryText>,
    /// Source language code (e.g. "en", "zh"), or "auto" for
    /// server-side language detection.
    pub source: Option<String>,
    /// Target language code (e.g. "zh", "en").
    pub target: Option<String>,
    /// Output format: "text" or "html" (html instructs the backend to
    /// preserve HTML tags/elements).
    pub format: Option<String>,
    /// Tone: "formal", "informal", or "neutral" (default syntax only —
    /// the index-translate syntax ignores tone).
    pub tone: Option<String>,
    /// Prompt format ("translation syntax"): "default" or
    /// "index-translate" (see `check_syntax`); falls back to the
    /// server-level `--translation-syntax` when absent.
    pub syntax: Option<String>,
    /// instTrans hard constraints (硬性要求), one per line.
    /// Requires `syntax = "index-translate"`; single (non-batch) `q` only.
    pub inst_trans_hard: Option<String>,
    /// instTrans soft constraints (注意), one per line.
    pub inst_trans_soft: Option<String>,
    /// instTrans genre (文体); empty/absent falls back to "文本".
    pub inst_trans_genre: Option<String>,
    /// API key sent to the server for authentication (required when the
    /// server runs with `--api-key`; rejected with 403 on mismatch).
    pub api_key: Option<String>,
    /// Requested number of alternative translations. Accepted for
    /// LibreTranslate API compatibility: when > 0 the response carries an
    /// (empty) `alternatives` array — multiple alternatives are not
    /// produced.
    pub alternatives: Option<u32>,
    /// Include cleanup statistics (removed/replaced character counts) in
    /// the response.
    pub enable_cleanup_reporting: Option<bool>,
    /// Include performance timings (detection/translation/cleanup phases)
    /// in the response.
    pub enable_performance_reporting: Option<bool>,
}

/// Multipart form variant of TranslateRequest.
#[derive(MultipartForm)]
pub struct MPTranslateRequest {
    pub q: Option<MPText<String>>,
    pub source: Option<MPText<String>>,
    pub target: Option<MPText<String>>,
    pub format: Option<MPText<String>>,
    pub tone: Option<MPText<String>>,
    pub syntax: Option<MPText<String>>,
    pub inst_trans_hard: Option<MPText<String>>,
    pub inst_trans_soft: Option<MPText<String>>,
    pub inst_trans_genre: Option<MPText<String>>,
    pub api_key: Option<MPText<String>>,
    pub alternatives: Option<MPText<u32>>,
    pub enable_cleanup_reporting: Option<MPText<String>>,
    pub enable_performance_reporting: Option<MPText<String>>,
}

/// Convert a string to bool ("true", "yes", "1" → true).
fn str_to_bool(s: &str) -> bool {
    matches!(s.trim().to_lowercase().as_str(), "true" | "yes" | "1")
}

impl MPTranslateRequest {
    /// Convert a multipart form into a normal TranslateRequest.
    pub fn into_translate_request(self) -> TranslateRequest {
        TranslateRequest {
            q: self.q.map(|v| QueryText::Single(v.into_inner())),
            source: self.source.map(|v| v.into_inner()),
            target: self.target.map(|v| v.into_inner()),
            format: self.format.map(|v| v.into_inner()),
            tone: self.tone.map(|v| v.into_inner()),
            syntax: self.syntax.map(|v| v.into_inner()),
            inst_trans_hard: self.inst_trans_hard.map(|v| v.into_inner()),
            inst_trans_soft: self.inst_trans_soft.map(|v| v.into_inner()),
            inst_trans_genre: self.inst_trans_genre.map(|v| v.into_inner()),
            api_key: self.api_key.map(|v| v.into_inner()),
            alternatives: self.alternatives.map(|v| v.into_inner()),
            enable_cleanup_reporting: self
                .enable_cleanup_reporting
                .map(|v| str_to_bool(&v.into_inner())),
            enable_performance_reporting: self
                .enable_performance_reporting
                .map(|v| str_to_bool(&v.into_inner())),
        }
    }
}

/// Parse the HTTP request payload into a TranslateRequest, handling JSON,
/// form-urlencoded, and multipart/form-data content types.
pub async fn parse_payload(
    req: HttpRequest,
    payload: web::Payload,
) -> Result<TranslateRequest, ErrorResponse> {
    let content_type = req
        .headers()
        .get(header::CONTENT_TYPE)
        .map(|h| h.to_str().unwrap_or(""))
        .unwrap_or("");
    let body: TranslateRequest;

    if content_type.starts_with("application/json") {
        let json =
            actix_web::web::Json::<TranslateRequest>::from_request(&req, &mut payload.into_inner())
                .await?;
        body = json.into_inner()
    } else if content_type.starts_with("application/x-www-form-urlencoded") {
        let form =
            actix_web::web::Form::<TranslateRequest>::from_request(&req, &mut payload.into_inner())
                .await?;
        body = form.into_inner()
    } else if content_type.starts_with("multipart/form-data") {
        let form =
            MultipartForm::<MPTranslateRequest>::from_request(&req, &mut payload.into_inner())
                .await?;
        body = form.into_inner().into_translate_request();
    } else {
        return Err(ErrorResponse {
            error: "Unsupported content-type".to_string(),
            status: 400,
        });
    }

    Ok(body)
}

/// Validate translation request parameters: required fields, API key, batch limit, and total char limit.
pub fn check_params(
    body: &TranslateRequest,
    args: &Args,
    required_params: &[(&str, &Option<String>)],
) -> Result<(), ErrorResponse> {
    // Validate q separately because JSON can provide either a scalar string or a batch array.
    let q = body.q.as_ref().ok_or_else(|| ErrorResponse {
        error: "Invalid request: missing q parameter".to_string(),
        status: 400,
    })?;

    // Distinguish "q absent" (above) from "q present but blank": a batch
    // item that is empty/whitespace is not a missing parameter — the
    // message must say what is actually wrong, or clients will report
    // "missing q" when they plainly sent one.
    if q.is_empty_or_blank() {
        let items = q.as_slice();
        let blank = items.iter().filter(|s| s.trim().is_empty()).count();
        let msg = if items.is_empty() || blank == items.len() {
            "Invalid request: q parameter is empty".to_string()
        } else {
            format!("Invalid request: q contains {blank} blank item(s)")
        };
        return Err(ErrorResponse {
            error: msg,
            status: 400,
        });
    }

    // Validate required scalar params.
    for (key, value) in required_params {
        if value.as_ref().is_none_or(|v| v.trim().is_empty()) {
            return Err(ErrorResponse {
                error: format!("Invalid request: missing {} parameter", key),
                status: 400,
            });
        }
    }

    // Check API key: if the server has an API key configured, the request must include
    // it. Returns 403 if the key is missing or doesn't match. Uses constant-time comparison
    // to prevent timing attacks.
    if !args.api_key.is_empty() {
        let key_matches = body
            .api_key
            .as_ref()
            .map(|key| {
                // Use constant-time comparison to prevent timing attacks
                subtle::ConstantTimeEq::ct_eq(key.as_bytes(), args.api_key.as_bytes()).into()
            })
            .unwrap_or(false);
        if !key_matches {
            return Err(ErrorResponse {
                error: "Invalid API key".to_string(),
                status: 403,
            });
        }
    }

    if q.is_batch() && q.as_slice().len() > args.batch_limit {
        return Err(ErrorResponse {
            error: format!(
                "Invalid request: batch size ({}) exceeds limit ({})",
                q.as_slice().len(),
                args.batch_limit
            ),
            status: 400,
        });
    }

    let request_len = q.total_len();
    if request_len > args.char_limit {
        return Err(ErrorResponse {
            error: format!(
                "Invalid request: total text length ({}) exceeds maximum allowed ({})",
                request_len, args.char_limit
            ),
            status: 400,
        });
    }

    Ok(())
}

/// Validate the format parameter (text or html).
pub fn check_format(format: &str) -> Result<(), ErrorResponse> {
    match format {
        "text" | "html" => Ok(()),
        _ => Err(ErrorResponse {
            error: "Invalid format. Supported formats: text, html".to_string(),
            status: 400,
        }),
    }
}

/// Validate and parse the syntax parameter (default or index-translate).
///
/// The supported-values list in the error message is derived from the
/// `TranslationSyntax` enum's wire values (built only when a request
/// actually sends an invalid value), so it cannot drift from the enum.
pub fn check_syntax(syntax: &str) -> Result<TranslationSyntax, ErrorResponse> {
    TranslationSyntax::from_str(syntax, false).map_err(|_| {
        let supported = TranslationSyntax::value_variants()
            .iter()
            .map(TranslationSyntax::as_str)
            .collect::<Vec<_>>()
            .join(", ");
        ErrorResponse {
            error: format!("Invalid syntax. Supported syntaxes: {supported}"),
            status: 400,
        }
    })
}
