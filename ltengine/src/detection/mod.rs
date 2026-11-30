//! Language detection module.
//!
//! Abstracts language detection behind a trait so that either the whatlang library
//! or the LLM backend can be used. A factory function creates the appropriate detector
//! based on the CLI arguments.

use std::time::Instant;

use crate::backend::ProviderManager;
use crate::cli::Args;
use crate::languages::{LangDetect, Language};
use crate::prompt::PromptBuilder;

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
/// Strips at most ONE layer of surrounding quotes or parentheses (the
/// model sometimes wraps the whole answer: `"English"`, `(English)`), but
/// NOT parentheticals that are part of the language name itself —
/// `Portuguese (Brazil)` is a supported language's own display name, and
/// its trailing paren must survive so the name match succeeds.
pub fn match_language(response: &str) -> Option<&'static Language> {
    // Trim, then strip one layer of surrounding quotes/parens if present.
    let trimmed = response.trim();
    let cleaned = trimmed
        .strip_prefix(['"', '\'', '('])
        .and_then(|s| s.strip_suffix(['"', '\'', ')']))
        .unwrap_or(trimmed)
        .trim()
        .to_lowercase();

    // Try matching by name first (case-insensitive, full name including parentheticals)
    for lang in &*crate::languages::LANGUAGES {
        if lang.name.to_lowercase() == cleaned {
            return Some(lang);
        }
        // Also match by code (internal code like "en")
        if lang.internal_code == cleaned.as_str() {
            return Some(lang);
        }
        // Also match by the alias code (e.g., "zh-Hans", "pt-BR")
        if lang.code.to_lowercase() == cleaned {
            return Some(lang);
        }
    }

    None
}

/// Parse the LLM detection response into a language and confidence.
/// Expected format: "<language> <score>" where score is 0-100.
/// If the format doesn't match, tries to extract language and confidence separately.
/// Returns (Language, confidence) or None if parsing fails.
pub(crate) fn parse_detection_response(response: &str) -> Option<(&'static Language, i32)> {
    // Trim and split on whitespace
    let parts: Vec<&str> = response.split_whitespace().collect();

    // Try to find the last element that looks like a confidence score (0-100)
    let (language_str, confidence) = if let Some(last) = parts.last() {
        if let Ok(score) = last.parse::<i32>() {
            if (0..=100).contains(&score) {
                // Last part is a number — assume it's confidence
                let lang_str = parts[..parts.len() - 1].join(" ");
                (lang_str, score)
            } else {
                // Number out of range, not a confidence — treat all parts as language string
                (response.trim().to_string(), 100)
            }
        } else {
            // Last part is not a number — treat all as language string
            (response.trim().to_string(), 100)
        }
    } else {
        (String::new(), 100)
    };

    let lang = match_language(&language_str)?;
    Some((lang, confidence))
}

/// A detector that uses the whatlang library.
pub struct WhatlangDetector;

#[async_trait::async_trait]
impl LanguageDetector for WhatlangDetector {
    async fn detect(&self, text: &str) -> LangDetect {
        let start = Instant::now();
        let mut detection = crate::languages::detect_lang(text);
        detection.detect_time_ms = start.elapsed().as_millis() as u64;
        detection
    }
}

/// A detector that uses the LLM backend for language detection,
/// falling back to whatlang if the LLM is unreachable or returns no match.
pub struct LlmDetector {
    provider_manager: std::sync::Arc<ProviderManager>,
    /// Syntax of the request being detected — selects the detection
    /// prompt's instruction language so the prompt stays in-distribution
    /// for the model family (see
    /// [`PromptBuilder::build_detect_prompt`]). On /translate this is the
    /// request's EFFECTIVE syntax (per-request override if present, else
    /// the server-level setting); on /detect it is the server-level
    /// setting (the endpoint has no per-request syntax field).
    syntax: crate::prompt::TranslationSyntax,
}

impl LlmDetector {
    pub fn new(
        provider_manager: std::sync::Arc<ProviderManager>,
        syntax: crate::prompt::TranslationSyntax,
    ) -> Self {
        Self {
            provider_manager,
            syntax,
        }
    }
}

#[async_trait::async_trait]
impl LanguageDetector for LlmDetector {
    async fn detect(&self, text: &str) -> LangDetect {
        let start = Instant::now();
        let mut pb = PromptBuilder::new();
        pb.set_syntax(self.syntax);
        let prompt = pb.build_detect_prompt(text);

        let mut detection = match self.provider_manager.translate(&prompt).await {
            Ok(result) => {
                // Thinking models wrap the answer in a think block (same as
                // the translation path); strip it before parsing, otherwise
                // every LLM detection on such a model falls back to whatlang.
                // Thinking-strip choke point (StrippedResponse::payload):
                // an opening tag without a closing tag means a truncated
                // answer — fall back to whatlang as well.
                match crate::postprocess::strip_thinking_block(&result.text).payload() {
                    Some(stripped) => {
                        if let Some((lang, confidence)) = parse_detection_response(stripped) {
                            LangDetect {
                                language: lang,
                                confidence,
                                detect_time_ms: 0, // placeholder, will be overwritten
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
                            crate::languages::detect_lang(text)
                        }
                    }
                    None => {
                        tracing::warn!(
                            "LLM detection response was truncated (unclosed thinking block), falling back to whatlang"
                        );
                        crate::languages::detect_lang(text)
                    }
                }
            }
            Err(e) => {
                tracing::warn!(error = %e, "LLM detection failed, falling back to whatlang");
                crate::languages::detect_lang(text)
            }
        };
        detection.detect_time_ms = start.elapsed().as_millis() as u64;
        detection
    }
}

/// Factory function to create the appropriate language detector based on arguments.
///
/// `syntax` is the effective translation syntax for the request being
/// served (per-request value on /translate, server-level setting on
/// /detect) so the detection prompt stays in-distribution with the
/// translation prompt the model will then produce.
pub fn create_detector(
    args: &Args,
    syntax: crate::prompt::TranslationSyntax,
    provider_manager: &std::sync::Arc<ProviderManager>,
) -> Box<dyn LanguageDetector> {
    if args.llm_detect {
        Box::new(LlmDetector::new(provider_manager.clone(), syntax))
    } else {
        Box::new(WhatlangDetector)
    }
}

/// Detect the language of each text in `texts` with the detector selected
/// by `args` (LLM when `--llm-detect`, otherwise whatlang), running all
/// detections concurrently and preserving input order (`result[i]`
/// corresponds to `texts[i]`).
///
/// Shared by `/detect` and the `/translate` `source=auto` path — the
/// orchestration (detector selection + parallel fan-out) used to be
/// duplicated in both handlers (Arch M4). With `--llm-detect` each
/// detection is a full backend round-trip that serializes through the
/// process-wide backend-call budget inside `ProviderManager::translate`,
/// so a serial loop would serialize N round-trips for an N-text batch.
pub async fn detect_texts(
    args: &crate::Args,
    syntax: crate::prompt::TranslationSyntax,
    provider_manager: &std::sync::Arc<ProviderManager>,
    texts: &[String],
) -> Vec<LangDetect> {
    let detector = std::sync::Arc::new(create_detector(args, syntax, provider_manager));
    let detect_futures: Vec<_> = texts
        .iter()
        .map(|text| {
            let detector = std::sync::Arc::clone(&detector);
            let text = text.clone();
            async move { detector.detect(&text).await }
        })
        .collect();
    futures::future::join_all(detect_futures).await
}
