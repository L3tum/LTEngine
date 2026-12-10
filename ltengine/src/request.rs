//! Request models, parsing, and validation.
//!
//! ### Request validation — ordered rejection contract
//!
//! `/translate` rejects a malformed request at the FIRST failing step,
//! in this execution order (handler flow in `translate.rs`:
//! `parse_payload` → `check_params` → [`validate_q_params`] →
//! `run_translation`; the last one speaks `TranslateError::InvalidRequest`,
//! which maps to the same 400 at the wire boundary):
//!
//! 1. **Wire shape** (extractor-enforced BEFORE any application code):
//!    unsupported Content-Type → 400 "Unsupported content-type"; an
//!    unparseable JSON/form body, or a body over its extractor cap (JSON
//!    and form-urlencoded are capped at 2 MiB → 413; multipart at
//!    2 MiB total → 400) → the status actix chose plus the generic
//!    "Invalid request payload" message (details go to the server log).
//! 2. **`q` missing** → 400 "Invalid request: missing q parameter".
//! 3. **`q` blank** (scalar empty/whitespace-only, or batch item(s)
//!    blank) → 400 "Invalid request: q parameter is empty" (empty
//!    array, or every item blank) or "Invalid request: q contains N
//!    blank item(s)".
//! 4. **Required scalars** `source`/`target` missing or whitespace-only
//!    (source checked first) → 400 "Invalid request: missing
//!    {source|target} parameter".
//! 5. **API-key gate** (only when the server runs with `--api-key`):
//!    key absent or mismatching → 403 "Invalid API key" (constant-time
//!    comparison). The payload-SHAPE 400s (steps 1–4) fire BEFORE this
//!    gate — deliberate, so unauthenticated callers still get
//!    diagnostic shape errors (AGENTS.md "Security & Design Notes").
//! 6. **Batch size** (JSON `q` array longer than `--batch-limit`) → 400
//!    "Invalid request: batch size (N) exceeds limit (L)"; then
//!    **total character limit** (sum of item character lengths >
//!    `--char-limit`) → 400 "Invalid request: total text length (N)
//!    exceeds maximum allowed (L)".
//! 7. **Field values** — checked in `run_translation`, i.e. AFTER the
//!    API-key gate (a request with a bad `tone` on a key-protected
//!    server gets the 403, not the 400), in this order: `format`
//!    (absent → defaults to "text") → 400 "Invalid format. Supported
//!    formats: text, html"; `syntax` (per-request field; absent → the
//!    server-level `--translation-syntax`) → 400 "Invalid syntax.
//!    Supported syntaxes: default, index-translate"; `tone` (validated
//!    when present, unconditionally — also under `index-translate`,
//!    which ignores tone semantically) → 400 "Invalid tone. Supported
//!    tones: neutral, formal, informal".
//! 8. **instTrans constraints** (only when `inst_trans_*` fields are
//!    present), in this order: syntax applicability → 400 "inst_trans_*
//!    fields require syntax=index-translate"; batch `q` → 400
//!    "inst_trans constraints are not supported with batch q"; a
//!    constraint line not shorter than `--chunk-size` or `--char-limit`
//!    → 400 — rejected right after payload extraction because such a
//!    line can never produce a prompt that fits, so the
//!    guaranteed-reject request pays no detection round-trips.
//! 9. **Language support:** unsupported `target` → 400 "{target} is not
//!    supported" (checked before `source`); an explicit unsupported
//!    `source` gets the same 400, while `source: "auto"` runs detection
//!    instead (a backend failure there is a 503-class backend error,
//!    not a 400).
//! 10. **instTrans assembled prompt** (with constraints): the
//!     server-assembled scaffold exceeding `--chunk-size` or
//!     `--char-limit` → 400, before any backend call.
//! 11. **Chunk-count cap:** a text that would chunk into more than 2048
//!     backend translation calls → 400 ("text too large for this
//!     server's configuration: it would require N translation chunks
//!     (limit 2048)."), before any backend call.
//!
//! `/detect` diverges by running the SAME shared gate
//! ([`check_detect_params`] → [`validate_q_params`] with an EMPTY
//! required-params list) — wire shape → `q` missing → `q` blank →
//! API-key gate → batch limit → total char limit — and then NOTHING
//! else: it carries no `source`/`target` (step 4 is absent) and has no
//! field-value / instTrans / language-support / chunk-count checks
//! (steps 7–11 have no `/detect` counterpart). Detection itself is
//! whatlang-local or LLM-backed and is bounded by `--request-deadline`
//! (504 on expiry).

use actix_multipart::form::{MultipartCollect, MultipartForm, text::Text as MPText};
use actix_web::{FromRequest, HttpRequest, http::header, web};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::config::ServerConfig;
use crate::error_response::ErrorResponse;

/// Represents either a single query string or a batch of strings.
#[derive(Debug, Deserialize, Clone, PartialEq, Eq)]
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

    /// One pass over the items yielding BOTH facts the request gate
    /// needs from them: the blank-item count and the total character
    /// length (characters, not bytes — so CJK text counts one per
    /// character, matching `--chunk-size` semantics). The gate's previous
    /// code walked the same slice up to three times (blank detection,
    /// blank counting, total length).
    pub fn blank_and_total_len(&self) -> (usize, usize) {
        let mut blank = 0usize;
        let mut total = 0usize;
        for item in self.as_slice() {
            if item.trim().is_empty() {
                blank += 1;
            }
            total += item.chars().count();
        }
        (blank, total)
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
#[derive(Debug, Deserialize)]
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
    /// Tone: "neutral", "formal", or "informal" — the only accepted
    /// values; an unknown value is rejected with 400 (the index-
    /// translate syntax ignores tone semantically, but unknown values
    /// are still rejected).
    pub tone: Option<String>,
    /// Prompt format ("translation syntax"): "default" or
    /// "index-translate" (see `check_syntax` in `translate.rs`); falls
    /// back to the server-level `--translation-syntax` when absent.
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
    /// Include performance timings (detection/translation phases) in the
    /// response.
    pub enable_performance_reporting: Option<bool>,
}

/// The /detect request body (JSON, form, or multipart).
///
/// Purpose-built for POST /detect: it carries ONLY the fields the
/// endpoint reads (`q` + `api_key`). Unlike the full
/// [`TranslateRequest`], it does not deserialize the translation
/// fields /detect has always ignored (`source`, `target`, `format`,
/// `tone`, `syntax`, `inst_trans_*`, `alternatives`, ...): JSON bodies
/// with those extra fields still parse (serde ignores unknown fields by
/// default — the same behavior as when they landed in
/// `TranslateRequest` and were silently dropped), and form/multipart
/// bodies carrying them behave identically (the extractors never bind
/// fields that are not declared).
#[derive(Debug, Deserialize)]
pub struct DetectRequest {
    /// Source text to detect (string or string array).
    pub q: Option<QueryText>,
    /// API key sent to the server for authentication (required when the
    /// server runs with `--api-key`; rejected with 403 on mismatch).
    pub api_key: Option<String>,
}

/// Multipart form variant of TranslateRequest.
///
/// Every field arrives as a multipart text part (`MPText<T>` is
/// `actix_multipart`'s text deserializer); [`into_translate_request`]
/// converts the form into the JSON-equivalent [`TranslateRequest`].
#[derive(Debug, MultipartForm)]
pub struct MPTranslateRequest {
    /// Source text to translate (string or string array, as form text).
    pub q: Option<MPText<String>>,
    /// Source language code (e.g. "en", "zh"), or "auto" for
    /// server-side detection.
    pub source: Option<MPText<String>>,
    /// Target language code (e.g. "zh", "en").
    pub target: Option<MPText<String>>,
    /// Output format: "text" or "html".
    pub format: Option<MPText<String>>,
    /// Tone: "neutral", "formal", or "informal" — the only accepted
    /// values; an unknown value is rejected with 400.
    pub tone: Option<MPText<String>>,
    /// Prompt format ("translation syntax"): "default" or
    /// "index-translate".
    pub syntax: Option<MPText<String>>,
    /// instTrans hard constraints (硬性要求), one per line.
    pub inst_trans_hard: Option<MPText<String>>,
    /// instTrans soft constraints (注意), one per line.
    pub inst_trans_soft: Option<MPText<String>>,
    /// instTrans genre (文体).
    pub inst_trans_genre: Option<MPText<String>>,
    /// API key sent to the server for authentication.
    pub api_key: Option<MPText<String>>,
    /// Requested number of alternative translations (LibreTranslate
    /// compat; deserialized from form text as a number).
    pub alternatives: Option<MPText<u32>>,
    /// Include cleanup statistics in the response ("true"/"yes"/"1").
    pub enable_cleanup_reporting: Option<MPText<String>>,
    /// Include performance timings in the response ("true"/"yes"/"1").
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

/// Multipart form variant of DetectRequest.
///
/// Both fields arrive as multipart text parts (`MPText<T>` is
/// `actix_multipart`'s text deserializer); [`into_detect_request`]
/// converts the form into the JSON-equivalent [`DetectRequest`].
#[derive(Debug, MultipartForm)]
pub struct MPDetectRequest {
    /// Source text to detect (single string as form text — batch `q`
    /// arrays are JSON-only, mirroring [`MPTranslateRequest`]).
    pub q: Option<MPText<String>>,
    /// API key sent to the server for authentication.
    pub api_key: Option<MPText<String>>,
}

impl MPDetectRequest {
    /// Convert a multipart form into a normal DetectRequest.
    pub fn into_detect_request(self) -> DetectRequest {
        DetectRequest {
            q: self.q.map(|v| QueryText::Single(v.into_inner())),
            api_key: self.api_key.map(|v| v.into_inner()),
        }
    }
}

/// Shared content-type dispatch of [`parse_payload`] and
/// [`parse_detect_payload`]: deserialize the body into `T` with the
/// extractor matching the request's `Content-Type` (matched
/// case-insensitively per RFC 9110 §8.3 — media types are
/// case-insensitive, so `Application/JSON` dispatches exactly like
/// `application/json`) —
/// `application/json` → [`web::Json`],
/// `application/x-www-form-urlencoded` → [`web::Form`],
/// `multipart/form-data` → [`MultipartForm`] (the parsed form `MP` is
/// converted into `T` by `convert_multipart`) — or answer 400
/// "Unsupported content-type" for anything else. Body-size limits are
/// enforced by the extractors themselves (see the doc comments of the
/// two public parsers).
async fn extract_body<T, MP>(
    req: &HttpRequest,
    content_type: &str,
    payload: web::Payload,
    convert_multipart: impl FnOnce(MP) -> T,
) -> Result<T, ErrorResponse>
where
    T: DeserializeOwned + 'static,
    MP: MultipartCollect + 'static,
{
    // Media types are case-insensitive (RFC 9110 §8.3): normalize once
    // so uppercase/mixed-case header values like `Application/JSON`
    // dispatch through the same extractor as their lowercase forms.
    // Parameters (`; charset=...`) survive the lowercase pass.
    let content_type = content_type.to_ascii_lowercase();
    if content_type.starts_with("application/json") {
        let json = web::Json::<T>::from_request(req, &mut payload.into_inner()).await?;
        Ok(json.into_inner())
    } else if content_type.starts_with("application/x-www-form-urlencoded") {
        let form = web::Form::<T>::from_request(req, &mut payload.into_inner()).await?;
        Ok(form.into_inner())
    } else if content_type.starts_with("multipart/form-data") {
        let form = MultipartForm::<MP>::from_request(req, &mut payload.into_inner()).await?;
        Ok(convert_multipart(form.into_inner()))
    } else {
        Err(ErrorResponse {
            error: "Unsupported content-type".to_string(),
            status: 400,
        })
    }
}

/// Parse the HTTP request payload into a TranslateRequest, handling JSON,
/// form-urlencoded, and multipart/form-data content types (shared
/// dispatch with [`parse_detect_payload`] in [`extract_body`]).
///
/// Body size limits are enforced by actix-web's extractors BEFORE any
/// application code runs. The server registers the caps explicitly
/// (see `run_server` in app.rs): `application/json` and
/// `application/x-www-form-urlencoded` bodies are each capped at
/// 2 MiB (a server-registered `JsonConfig`/`FormConfig` limit — the
/// form cap is deliberately raised from actix's 32 KiB internal
/// default so all three content types share the same cap), and
/// multipart bodies at 2 MiB total. Oversized JSON/form bodies are
/// rejected with **413** and oversized multipart bodies with
/// **400** (both carrying the generic "Invalid request payload"
/// message — actix-multipart's `ResponseError` impl maps its
/// `PayloadError::Overflow` to BAD_REQUEST rather than
/// PAYLOAD_TOO_LARGE) before `check_params` validation can run.
pub async fn parse_payload(
    req: HttpRequest,
    payload: web::Payload,
) -> Result<TranslateRequest, ErrorResponse> {
    let content_type = req
        .headers()
        .get(header::CONTENT_TYPE)
        .map(|h| h.to_str().unwrap_or(""))
        .unwrap_or("");
    extract_body::<TranslateRequest, MPTranslateRequest>(&req, content_type, payload, |mp| {
        mp.into_translate_request()
    })
    .await
}

/// Parse the HTTP request payload into a DetectRequest, handling JSON,
/// form-urlencoded, and multipart/form-data content types — the
/// /detect counterpart of [`parse_payload`] (same content-type dispatch,
/// same extractor-enforced body-size limits, same "Unsupported
/// content-type" 400 for anything else). A body that carries
/// translation-only fields (`source`, `target`, ...) parses identically
/// either way: serde ignores unknown fields, exactly as before /detect
/// funneled through the full `TranslateRequest`.
pub async fn parse_detect_payload(
    req: HttpRequest,
    payload: web::Payload,
) -> Result<DetectRequest, ErrorResponse> {
    let content_type = req
        .headers()
        .get(header::CONTENT_TYPE)
        .map(|h| h.to_str().unwrap_or(""))
        .unwrap_or("");
    extract_body::<DetectRequest, MPDetectRequest>(&req, content_type, payload, |mp| {
        mp.into_detect_request()
    })
    .await
}

/// Validate detection request parameters.
///
/// The /detect counterpart of [`check_params`]: the SAME validation
/// gate (q presence/blankness, API key, batch limit, total char limit,
/// in the same order with the same messages), restricted to the fields
/// the detect wire shape carries — /detect has no required scalar
/// params, so the required-params list is empty. Sharing one gate
/// guarantees the two endpoints keep rejecting the same malformed
/// requests identically instead of the checks drifting apart.
pub fn check_detect_params(
    body: &DetectRequest,
    config: &ServerConfig,
) -> Result<(), ErrorResponse> {
    validate_q_params(&body.q, &body.api_key, config, &[])
}

/// The 400 message for a missing `q` parameter. Shared by the
/// validation gate ([`validate_q_params`]) and the `/detect`
/// endpoint's defensive re-check (`detect.rs`) so the two wire-facing
/// sites stay byte-identical by construction instead of by a promise
/// in a comment.
pub(crate) const MISSING_Q_ERROR: &str = "Invalid request: missing q parameter";

/// Shared validation body of [`check_params`] (translate) and
/// [`check_detect_params`] (detect): q presence/blankness, required
/// scalar params, API key, batch limit, and total char limit —
/// parameterized over the two fields both request shapes carry (`q` +
/// `api_key`) so the gate logic lives in exactly one place.
fn validate_q_params(
    q: &Option<QueryText>,
    api_key: &Option<String>,
    config: &ServerConfig,
    required_params: &[(&str, &Option<String>)],
) -> Result<(), ErrorResponse> {
    // Validate q separately because JSON can provide either a scalar string or a batch array.
    let q = q.as_ref().ok_or_else(|| ErrorResponse {
        error: MISSING_Q_ERROR.to_string(),
        status: 400,
    })?;

    // ONE pass over the items yields both facts this gate needs from
    // them: the blank-item count (blank message below) and the total
    // character length (--char-limit check further down).
    let items = q.as_slice();
    let (blank_items, total_len) = q.blank_and_total_len();

    // Distinguish "q absent" (above) from "q present but blank": a batch
    // item that is empty/whitespace is not a missing parameter — the
    // message must say what is actually wrong, or clients will report
    // "missing q" when they plainly sent one.
    if items.is_empty() || blank_items > 0 {
        let msg = if items.is_empty() || blank_items == items.len() {
            "Invalid request: q parameter is empty".to_string()
        } else {
            format!("Invalid request: q contains {blank_items} blank item(s)")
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
    if !config.api_key.is_empty() {
        let key_matches = api_key
            .as_ref()
            .map(|key| {
                // Use constant-time comparison to prevent timing attacks
                subtle::ConstantTimeEq::ct_eq(key.as_bytes(), config.api_key.as_bytes()).into()
            })
            .unwrap_or(false);
        if !key_matches {
            return Err(ErrorResponse {
                error: "Invalid API key".to_string(),
                status: 403,
            });
        }
    }

    if q.is_batch() && q.as_slice().len() > config.batch_limit {
        return Err(ErrorResponse {
            error: format!(
                "Invalid request: batch size ({}) exceeds limit ({})",
                q.as_slice().len(),
                config.batch_limit
            ),
            status: 400,
        });
    }

    if total_len > config.char_limit {
        return Err(ErrorResponse {
            error: format!(
                "Invalid request: total text length ({}) exceeds maximum allowed ({})",
                total_len, config.char_limit
            ),
            status: 400,
        });
    }

    Ok(())
}

/// Validate translation request parameters: required fields, API key, batch limit, and total char limit.
pub fn check_params(
    body: &TranslateRequest,
    config: &ServerConfig,
    required_params: &[(&str, &Option<String>)],
) -> Result<(), ErrorResponse> {
    validate_q_params(&body.q, &body.api_key, config, required_params)
}
