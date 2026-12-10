//! Language detection module.
//!
//! Abstracts language detection behind a trait so that either the whatlang library
//! or the LLM backend can be used. A factory function creates the appropriate detector
//! based on the CLI arguments.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::backend::{BackendError, ProviderManager};
use crate::config::ServerConfig;
use crate::languages::{LangDetect, Language, detect_lang, find_language_by_identifier_ci};
use crate::postprocess::strip_thinking_block;
use crate::prompt::{PromptBuilder, TranslationSyntax};

/// Trait for language detection.
///
/// Implementations can use different strategies (statistical, LLM, etc.).
#[async_trait::async_trait]
pub trait LanguageDetector: Send + Sync {
    /// Detect the language of the given text.
    async fn detect(&self, text: &str) -> LangDetect;
}

/// Attempts to match a free-text language name or code to the known languages.
/// Returns the matched Language if found, otherwise None.
///
/// This is used to parse LLM responses for language detection.
/// Strips UP TO TWO layers of paired surrounding quotes or parentheses
/// (the model sometimes wraps the whole answer: `"English"`, `(English)`,
/// and occasionally double-wraps it: `("English")`, `"(English)"`). A
/// layer only counts when the string genuinely BEGINS and ENDS with a
/// paired enclosure (the same quote character on both ends, or `(` and
/// `)`), so parentheticals that are part of the language name itself
/// survive: `Portuguese (Brazil)` is a supported language's own display
/// name and its trailing paren is not paired with a leading one.
pub fn match_language(response: &str) -> Option<&'static Language> {
    // Trim, then strip up to two layers of paired surrounding
    // quotes/parens, alternating as they appear (outer paren + inner
    // quotes, or the reverse). Language names never legitimately begin
    // AND end with paired quotes/parens, so layered stripping cannot
    // eat name content.
    let mut cleaned = response.trim();
    for _ in 0..2 {
        let paired = match (cleaned.as_bytes().first(), cleaned.as_bytes().last()) {
            (Some(&open), Some(&close)) if (open == b'"' || open == b'\'') && open == close => true,
            (Some(b'('), Some(b')')) => true,
            _ => false,
        };
        if !paired || cleaned.len() <= 2 {
            break;
        }
        // The guard above proves the first and last bytes are single-byte
        // ASCII enclosers, so these byte-slice indices are char boundaries.
        cleaned = cleaned[1..cleaned.len() - 1].trim();
    }
    let cleaned = cleaned.to_lowercase();

    // Match by name / internal code / wire code (case-insensitive for
    // name and wire code — see `find_language_by_identifier_ci`).
    find_language_by_identifier_ci(&cleaned)
}

/// Parse the LLM detection response into a language and confidence.
/// Expected format: "<language> <score>" where score is 0-100.
///
/// A single layer of MATCHING surrounding quotes around the WHOLE
/// response (the model sometimes quotes the entire answer, score
/// included: `"English 95"`) is stripped before the response is split
/// on whitespace — otherwise the score token arrives as `95"` (not a
/// number) and the whole quoted string is treated as a language name,
/// which matches nothing. If the format doesn't match, tries to extract
/// language and confidence separately.
/// Returns (Language, confidence) or None if parsing fails.
pub(crate) fn parse_detection_response(response: &str) -> Option<(&'static Language, i32)> {
    // Trim, then strip one layer of matching surrounding quotes from
    // the WHOLE response (same quote character on both ends, length > 2
    // — a bare `""` must not be stripped to an empty name).
    let trimmed = response.trim();
    let bytes = trimmed.as_bytes();
    let unquoted = if trimmed.len() > 2
        && (bytes[0] == b'"' || bytes[0] == b'\'')
        && bytes[0] == bytes[trimmed.len() - 1]
    {
        &trimmed[1..trimmed.len() - 1]
    } else {
        trimmed
    };

    // Split on whitespace
    let parts: Vec<&str> = unquoted.split_whitespace().collect();

    // Try to find the last element that looks like a confidence score (0-100)
    let (language_str, confidence) = if let Some(last) = parts.last() {
        if let Ok(score) = last.parse::<i32>() {
            if (0..=100).contains(&score) {
                // Last part is a number — assume it's confidence
                let lang_str = parts[..parts.len() - 1].join(" ");
                (lang_str, score)
            } else {
                // Number out of range, not a confidence — treat all parts as language string
                (unquoted.to_string(), 100)
            }
        } else {
            // Last part is not a number — treat all as language string
            (unquoted.to_string(), 100)
        }
    } else {
        (String::new(), 100)
    };

    let lang = match_language(&language_str)?;
    Some((lang, confidence))
}

/// A detector that uses the whatlang library.
#[derive(Debug)]
pub struct WhatlangDetector;

#[async_trait::async_trait]
impl LanguageDetector for WhatlangDetector {
    async fn detect(&self, text: &str) -> LangDetect {
        let start = Instant::now();
        let mut detection = detect_lang(text);
        detection.detect_time_ms = start.elapsed().as_millis() as u64;
        detection
    }
}

/// A detector that uses the LLM backend for language detection,
/// falling back to whatlang if the LLM is unreachable or returns no
/// match.
///
/// The fallback is HONEST: every result the detector returns carries a
/// `detector` tag — `"llm"` when the LLM's own answer was parsed,
/// `"llm-fallback"` when ANY LLM failure mode (provider error,
/// unparseable answer, truncated answer) forced the whatlang fallback.
/// Response consumers can therefore tell whether the detection came
/// from the LLM or from the silent whatlang degradation, instead of
/// receiving an indistinguishable result.
///
/// Deliberately does NOT implement `Debug`: it holds an
/// [`std::sync::Arc`] to [`ProviderManager`], which does not implement
/// `Debug` itself (see its struct docs).
pub struct LlmDetector {
    provider_manager: Arc<ProviderManager>,
    /// Syntax of the request being detected — selects the detection
    /// prompt's instruction language so the prompt stays in-distribution
    /// for the model family (see
    /// [`PromptBuilder::build_detect_prompt`]). On /translate this is the
    /// request's EFFECTIVE syntax (per-request override if present, else
    /// the server-level setting); on /detect it is the server-level
    /// setting (the endpoint has no per-request syntax field).
    syntax: TranslationSyntax,
    /// The REQUEST's detection-phase stop flag (one per
    /// [`detect_texts`] call — the request's detection phase is the
    /// flag's lifetime). It is passed to `ProviderManager::translate`
    /// as the stop signal: a detection that fails with a provider
    /// error sets it, and the manager then drains the remaining
    /// sibling detections at its stop-signal choke points (typed
    /// [`BackendError::Stopped`]) instead of dispatching redundant
    /// backend calls.
    stopped: Arc<AtomicBool>,
}

impl LlmDetector {
    /// Create an LLM detector over the given provider manager, using
    /// `syntax` to pick the detection prompt's instruction language
    /// (so the prompt stays in-distribution for the model family) and
    /// `stopped` as the request's detection-phase stop flag (one per
    /// [`detect_texts`] call — see the field docs).
    pub fn new(
        provider_manager: Arc<ProviderManager>,
        syntax: TranslationSyntax,
        stopped: Arc<AtomicBool>,
    ) -> Self {
        Self {
            provider_manager,
            syntax,
            stopped,
        }
    }
}

/// The whatlang result for an LLM detection that failed for ANY
/// reason (provider error, unparseable answer, truncated answer):
/// whatlang's own detection, tagged `detector: Some("llm-fallback")`
/// so response consumers can see that the LLM path degraded instead
/// of silently serving a whatlang result as if nothing happened.
fn whatlang_fallback(text: &str) -> LangDetect {
    let mut detection = detect_lang(text);
    detection.detector = Some("llm-fallback");
    detection
}

#[async_trait::async_trait]
impl LanguageDetector for LlmDetector {
    async fn detect(&self, text: &str) -> LangDetect {
        let start = Instant::now();
        let mut pb = PromptBuilder::new();
        pb.set_syntax(self.syntax);
        let prompt = pb.build_detect_prompt(text);

        // Request-level stop signal (created per `detect_texts` call —
        // see the `stopped` field docs): a sibling detection of this
        // request that already failed raised the flag, and the manager
        // reports the resulting skip as the typed
        // [`BackendError::Stopped`] sentinel from its choke point.
        let mut detection = match self
            .provider_manager
            .translate(&prompt, Some(self.stopped.as_ref()))
            .await
        {
            Ok(result) => {
                // Thinking models wrap the answer in a think block (same as
                // the translation path); strip it before parsing, otherwise
                // every LLM detection on such a model falls back to whatlang.
                // Thinking-strip choke point (StrippedResponse::payload):
                // an opening tag without a closing tag means a truncated
                // answer — fall back to whatlang as well.
                match strip_thinking_block(&result.text).payload() {
                    Some(stripped) => {
                        if let Some((lang, confidence)) = parse_detection_response(stripped) {
                            // The LLM's own answer was used.
                            LangDetect {
                                language: lang,
                                confidence,
                                detect_time_ms: 0, // placeholder, will be overwritten
                                detector: Some("llm"),
                            }
                        } else {
                            // LLM returned text we couldn't match — fallback to whatlang.
                            // Log only a 512-char preview: the response can echo
                            // the user's input text, which shouldn't be written
                            // to logs at full length.
                            let preview: String = stripped.chars().take(512).collect();
                            tracing::warn!(
                                response_preview = %preview,
                                "LLM detection returned unparseable response, falling back to whatlang"
                            );
                            whatlang_fallback(text)
                        }
                    }
                    None => {
                        tracing::warn!(
                            "LLM detection response was truncated (unclosed thinking block), falling back to whatlang"
                        );
                        whatlang_fallback(text)
                    }
                }
            }
            Err(e) => {
                if matches!(e, BackendError::Stopped) {
                    // A sibling detection already failed and raised the
                    // flag (the manager saw it at its choke point and
                    // skipped this call): fall back WITHOUT setting the
                    // flag again — it is already set — and log at DEBUG
                    // level (N-1 skipped siblings must not produce N-1
                    // warn lines).
                    tracing::debug!(
                        "LLM detection skipped: a sibling detection of this request already failed"
                    );
                } else {
                    // A REAL provider-error round-trip: raise the
                    // request's detection stop flag BEFORE falling back
                    // so the remaining sibling detections drain at the
                    // manager's choke points instead of paying their own
                    // retry chains against the same failing backend. The
                    // unparseable/truncated branches above do NOT set the
                    // flag: an unusable-but-successful answer is not a
                    // provider failure, and its sibling detections may
                    // still get a usable answer from the backend.
                    self.stopped.store(true, Ordering::Release);
                    tracing::warn!(error = %e, "LLM detection failed, falling back to whatlang");
                }
                whatlang_fallback(text)
            }
        };
        detection.detect_time_ms = start.elapsed().as_millis() as u64;
        detection
    }
}

/// Factory function to create the appropriate language detector based on
/// the server configuration.
///
/// `syntax` is the effective translation syntax for the request being
/// served (per-request value on /translate, server-level setting on
/// /detect) so the detection prompt stays in-distribution with the
/// translation prompt the model will then produce.
///
/// `stopped` is the request's detection-phase stop flag (see
/// [`LlmDetector`]); it is stored on the LLM detector so each
/// detection round-trip can be drained by the manager once a sibling
/// detection has failed. Ignored when `--llm-detect` is off (the
/// whatlang detector makes no backend calls).
///
/// Returns the detector as a shared `Arc<dyn LanguageDetector>` directly:
/// the sole call site (`detect_texts`) hands it straight to the parallel
/// fan-out, so boxing it first would add a second heap allocation that
/// the call site immediately re-wraps in an `Arc`.
pub fn create_detector(
    config: &ServerConfig,
    syntax: TranslationSyntax,
    provider_manager: &Arc<ProviderManager>,
    stopped: Arc<AtomicBool>,
) -> Arc<dyn LanguageDetector> {
    if config.llm_detect {
        Arc::new(LlmDetector::new(provider_manager.clone(), syntax, stopped))
    } else {
        Arc::new(WhatlangDetector)
    }
}

/// Detect the language of each text in `texts` with the detector selected
/// by the server configuration (LLM when `--llm-detect`, otherwise
/// whatlang), running all detections concurrently and preserving input
/// order (`result[i]` corresponds to `texts[i]`).
///
/// Shared by `/detect` and the `/translate` `source=auto` path — the
/// orchestration (detector selection + parallel fan-out) used to be
/// duplicated in both handlers (Arch M4). With `--llm-detect` each
/// detection is a full backend round-trip that serializes through the
/// process-wide backend-call budget inside `ProviderManager::translate`,
/// so a serial loop would serialize N round-trips for an N-text batch.
///
/// The fan-out is clone-free: each future borrows its text from `texts`
/// and the shared detector (previously every batch text was cloned into
/// its future), and `join_all` consumes the futures within this scope,
/// so the borrows never outlive the slice.
///
/// With `--llm-detect` the fan-out carries ONE request-level stop flag
/// (created here, per call — the request's detection phase is the
/// flag's lifetime) handed to the [`LlmDetector`] via
/// [`create_detector`]: a detection that fails with a provider error
/// raises it, and the manager drains the remaining sibling detections
/// at its stop-signal choke points (typed [`BackendError::Stopped`],
/// each falling back to whatlang tagged `"llm-fallback"`) instead of
/// dispatching redundant backend calls — without it, a failing backend
/// would serialize ~N full retry/creation chains for an N-text batch.
pub async fn detect_texts(
    config: &ServerConfig,
    syntax: TranslationSyntax,
    provider_manager: &Arc<ProviderManager>,
    texts: &[String],
) -> Vec<LangDetect> {
    let stopped = Arc::new(AtomicBool::new(false));
    let detector = create_detector(config, syntax, provider_manager, stopped);
    let detect_futures = texts.iter().map(|text| detector.detect(text));
    futures::future::join_all(detect_futures).await
}
