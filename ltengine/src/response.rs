//! The /translate wire response shapes and the response builder.
//!
//! The typed LibreTranslate-compatible JSON body POST /translate
//! returns ([`TranslateResponse`] and its nested report shapes) plus
//! [`build_response`], which assembles that body from the pipeline
//! results. These are wire-shape concerns: they describe what the
//! response looks like, not how the texts were translated (the
//! pipeline's job, in translate.rs).

use serde::Serialize;

use crate::languages::LangDetect;
use crate::request::QueryText;

/// One detected-language entry on the wire.
///
/// Serves BOTH wire positions that carry detection results: the
/// `/translate` response's `detectedLanguage` field (single request:
/// the field itself is one of these; batch `q`: an array of them —
/// present only when `source` was `"auto"`, i.e. the pipeline's
/// `detections` was non-empty; the performance report's `detect`
/// timings come from the same data) AND every item of the `/detect`
/// endpoint's response array.
#[derive(Serialize)]
pub(crate) struct DetectedLanguage {
    /// Language code (the supported-language wire code).
    pub(crate) language: &'static str,
    /// Confidence scaled to 0-100.
    pub(crate) confidence: i32,
    /// The detector that produced the result, present only when
    /// `--llm-detect` was used: `"llm"` (the LLM's answer parsed) or
    /// `"llm-fallback"` (the LLM path failed and whatlang produced the
    /// result). Absent in default (whatlang-direct) mode, so the
    /// response shape is unchanged there.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) detector: Option<&'static str>,
}

/// Cleanup-phase report (`reports.cleanup`).
#[derive(Serialize)]
struct CleanupReport {
    /// Characters removed by the cleanup pass (all texts combined).
    removed: usize,
    /// Characters replaced by the cleanup pass (all texts combined).
    replaced: usize,
}

/// Per-phase performance data (`reports.performance.<phase>`).
#[derive(Serialize)]
struct PhasePerformance {
    /// Total wall-clock milliseconds for this phase across all texts.
    total_ms: u64,
    /// Wall-clock milliseconds per text, in input order.
    per_text_ms: Vec<u64>,
}

/// Performance report (`reports.performance`).
#[derive(Serialize)]
struct PerformanceReport {
    /// Detection phase timings (all texts, including whatlang
    /// fallbacks).
    detect: PhasePerformance,
    /// Translation phase timings.
    translate: PhasePerformance,
}

/// Optional per-request reports (`reports` field).
#[derive(Serialize)]
struct Reports {
    /// Cleanup statistics; present only when the client requested them.
    #[serde(skip_serializing_if = "Option::is_none")]
    cleanup: Option<CleanupReport>,
    /// Performance timings; present only when the client requested them.
    #[serde(skip_serializing_if = "Option::is_none")]
    performance: Option<PerformanceReport>,
}

/// The translation result for one `q` item.
///
/// `pub(crate)` (struct and fields): the response builder in
/// response.rs reads each text's fields to assemble the wire response.
pub(crate) struct TranslatedText {
    /// The final translated text.
    pub(crate) translated: String,
    /// Characters removed by cleanup.
    pub(crate) cleanup_removed: usize,
    /// Characters replaced by cleanup.
    pub(crate) cleanup_replaced: usize,
    /// Wall-clock milliseconds spent translating this text.
    pub(crate) elapsed_ms: u64,
}

/// The typed /translate response body (LibreTranslate-compatible wire
/// shape).
///
/// Replaces the untyped `serde_json::json!({...})` + string-key mutation
/// the assembly used to do: every conditional field is an `Option`
/// that serde skips when absent, so the field NAMES on the wire and
/// the absence semantics follow from the declared types (and this
/// struct's Serialize derive) rather than from imperative inserts.
/// What the declared types do NOT fix is the scalar-vs-array shape of
/// the `Value`-typed fields: it is decided at construction — by the
/// `QueryText::shaped_*` helpers (request.rs) for `translatedText`
/// (string for scalar `q`, array for batch `q`) and `alternatives`
/// (`[]` vs array-of-arrays), and inline in `build_response` for
/// `detectedLanguage`. Field NAMES on the wire are preserved exactly
/// (`translatedText`, `alternatives`, `detectedLanguage`,
/// `reports.cleanup`, `reports.performance`); JSON object key order is
/// semantically meaningless for all consumers (the frontend accesses
/// by name; tests compare parsed values).
#[derive(Serialize)]
pub(crate) struct TranslateResponse {
    /// The translated text: a string for single `q`, an array (input
    /// order) for batch `q`.
    #[serde(rename = "translatedText")]
    translated_text: serde_json::Value,
    /// LibreTranslate-compat `alternatives` (always empty — no
    /// multiple-candidate support); present only when the client
    /// requested `alternatives > 0`.
    #[serde(skip_serializing_if = "Option::is_none")]
    alternatives: Option<serde_json::Value>,
    /// Detection results; present only when `source` was `"auto"`
    /// (`detections` is empty iff `source` was not `"auto"`).
    #[serde(rename = "detectedLanguage", skip_serializing_if = "Option::is_none")]
    detected_language: Option<serde_json::Value>,
    /// Per-request reports; present only when the client requested at
    /// least one of them.
    #[serde(skip_serializing_if = "Option::is_none")]
    reports: Option<Reports>,
}

/// Assemble the LibreTranslate-shaped response body (see
/// [`TranslateResponse`]).
///
/// Consumes `results` by value: the per-text strings are MOVED into the
/// JSON value (no per-text clone), so the caller must not need the
/// results afterwards — the single call site owns them. The request's
/// report-related fields (`alternatives`, `enable_cleanup_reporting`,
/// `enable_performance_reporting`) are passed individually — they are
/// all `Copy` — so the pipeline can own its `TranslateRequest` and move
/// the instTrans constraint fields out without cloning them.
pub(crate) fn build_response(
    q: &QueryText,
    results: Vec<TranslatedText>,
    detections: &[LangDetect],
    alternatives: Option<u32>,
    enable_cleanup_reporting: Option<bool>,
    enable_performance_reporting: Option<bool>,
) -> TranslateResponse {
    // For API compatibility with LibreTranslate.
    let alternatives = alternatives
        .is_some_and(|v| v > 0)
        .then(|| q.shaped_empty_alternatives());

    let detected_language = (!detections.is_empty()).then(|| {
        let entries: Vec<DetectedLanguage> = detections
            .iter()
            .map(|d| DetectedLanguage {
                language: d.language.code,
                confidence: d.confidence,
                detector: d.detector,
            })
            .collect();
        if q.is_batch() {
            serde_json::to_value(&entries).expect("DetectedLanguage is always serializable")
        } else {
            // `detections` is non-empty here (guard above).
            serde_json::to_value(&entries[0]).expect("DetectedLanguage is always serializable")
        }
    });

    let reports = match (
        enable_cleanup_reporting == Some(true),
        enable_performance_reporting == Some(true),
    ) {
        (false, false) => None,
        (cleanup_requested, performance_requested) => Some(Reports {
            cleanup: cleanup_requested.then(|| {
                let total_cleanup_removed: usize = results.iter().map(|r| r.cleanup_removed).sum();
                let total_cleanup_replaced: usize =
                    results.iter().map(|r| r.cleanup_replaced).sum();
                CleanupReport {
                    removed: total_cleanup_removed,
                    replaced: total_cleanup_replaced,
                }
            }),
            performance: performance_requested.then(|| {
                let total_detect_ms: u64 = detections.iter().map(|d| d.detect_time_ms).sum();
                let total_translate_ms: u64 = results.iter().map(|r| r.elapsed_ms).sum();

                PerformanceReport {
                    detect: PhasePerformance {
                        total_ms: total_detect_ms,
                        per_text_ms: detections
                            .iter()
                            .map(|d| d.detect_time_ms)
                            .collect::<Vec<_>>(),
                    },
                    translate: PhasePerformance {
                        total_ms: total_translate_ms,
                        per_text_ms: results.iter().map(|r| r.elapsed_ms).collect::<Vec<_>>(),
                    },
                }
            }),
        }),
    };

    // Consume the results once the reports (which borrow them) are
    // assembled: move each text into the JSON value instead of cloning
    // it.
    let translated_texts: Vec<String> = results.into_iter().map(|r| r.translated).collect();

    TranslateResponse {
        translated_text: q.shaped_translated_text(translated_texts),
        alternatives,
        detected_language,
        reports,
    }
}
