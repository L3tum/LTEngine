//! LLM language-detector behavior (thinking-block stripping and whatlang
//! fallbacks).

use super::support::*;
use crate::backend::{ProviderConfig, ProviderManager};
use crate::detect::detect;
use actix_web::test as actix_test;
use actix_web::{App, web};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// A fresh detection-phase stop flag for detector-level unit tests: the
/// single-detection tests have no siblings to coordinate with, so the
/// flag is never raised or observed (behavior identical to passing no
/// signal to the manager).
fn fresh_detect_stop_flag() -> Arc<AtomicBool> {
    Arc::new(AtomicBool::new(false))
}

/// Regression: LLM detection on thinking models must parse the answer after
/// the think block. Previously the raw text was parsed and every detection
/// silently fell back to whatlang.
#[tokio::test]
async fn test_llm_detector_strips_thinking_block() {
    use crate::detection::LanguageDetector;

    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(ThinkingDetectProvider),
        ProviderConfig::default(),
    ));
    let detector = crate::detection::LlmDetector::new(
        provider_manager,
        crate::prompt::TranslationSyntax::Default,
        fresh_detect_stop_flag(),
    );
    let detection = detector
        .detect("This sentence is written in English.")
        .await;
    assert_eq!(detection.language.internal_code, "en");
    assert_eq!(detection.confidence, 95);
    // ML-12: the LLM's own answer was used (not a fallback).
    assert_eq!(detection.detector, Some("llm"));
}

/// LLM language detection on a truncated answer (opening tag, no closing
/// tag) falls back to whatlang instead of parsing raw reasoning.
#[tokio::test]
async fn test_llm_detector_truncated_response_falls_back_to_whatlang() {
    use crate::detection::LanguageDetector;

    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(TruncatedThinkingProvider),
        ProviderConfig::default(),
    ));
    let detector = crate::detection::LlmDetector::new(
        provider_manager,
        crate::prompt::TranslationSyntax::Default,
        fresh_detect_stop_flag(),
    );
    let text = "This sentence is written in English.";
    let detection = detector.detect(text).await;

    // Must equal the whatlang fallback result exactly (the truncated LLM
    // answer must not be used).
    let fallback = crate::detection::WhatlangDetector.detect(text).await;
    assert_eq!(
        detection.language.internal_code,
        fallback.language.internal_code
    );
    assert_eq!(detection.confidence, fallback.confidence);
    // ML-12: the truncated answer forced the whatlang fallback — the
    // degradation must be visible in the result.
    assert_eq!(detection.detector, Some("llm-fallback"));
}

/// LlmDetector: a response that strips cleanly but matches no language
/// must fall back to whatlang (not propagate or return a bogus result).
#[tokio::test]
async fn test_llm_detector_unparseable_response_falls_back_to_whatlang() {
    use crate::detection::LanguageDetector;

    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(UnparseableDetectProvider),
        ProviderConfig::default(),
    ));
    let detector = crate::detection::LlmDetector::new(
        provider_manager,
        crate::prompt::TranslationSyntax::Default,
        fresh_detect_stop_flag(),
    );
    let text = "This sentence is written in English.";
    let detection = detector.detect(text).await;

    let fallback = crate::detection::WhatlangDetector.detect(text).await;
    assert_eq!(
        detection.language.internal_code,
        fallback.language.internal_code
    );
    assert_eq!(detection.confidence, fallback.confidence);
    // ML-12: the unparseable answer forced the whatlang fallback — the
    // degradation must be visible in the result.
    assert_eq!(detection.detector, Some("llm-fallback"));
}

/// LlmDetector: a provider error must fall back to whatlang, not propagate.
#[tokio::test]
async fn test_llm_detector_provider_error_falls_back_to_whatlang() {
    use crate::detection::LanguageDetector;

    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(FailingDetectProvider),
        // The failure is permanent for this test's purposes; max_attempts
        // = 1 surfaces it immediately instead of paying the full
        // (retryable Http(500)) backoff chain.
        ProviderConfig {
            max_attempts: 1,
            base_delay_ms: 1,
            ..Default::default()
        },
    ));
    let detector = crate::detection::LlmDetector::new(
        provider_manager,
        crate::prompt::TranslationSyntax::Default,
        fresh_detect_stop_flag(),
    );
    let text = "This sentence is written in English.";
    let detection = detector.detect(text).await;

    let fallback = crate::detection::WhatlangDetector.detect(text).await;
    assert_eq!(
        detection.language.internal_code,
        fallback.language.internal_code
    );
    assert_eq!(detection.confidence, fallback.confidence);
    // ML-12: the provider error forced the whatlang fallback — the
    // degradation must be visible in the result.
    assert_eq!(detection.detector, Some("llm-fallback"));
}

/// Arch F1: a provider-error round-trip during LLM detection raises the
/// request's detection stop flag — sibling detections drain at the
/// manager's stop-signal choke points instead of paying their own
/// creation chain + backend round-trips against the same failing backend.
/// Every result is still a whatlang fallback tagged `"llm-fallback"`
/// (detection degrades; it never fails the request).
///
/// This test is a TRUE fix-discriminator: both counters below FAIL
/// without the flag wiring. Pre-fix, text #2's detection — the manager
/// no longer sees a stop signal — runs its own creation chain (factory
/// call #2: text #1's retry exhaustion dropped the provider) AND its
/// own failing backend round-trip (provider call #2), so both counters
/// read 2.
#[tokio::test]
async fn test_detect_texts_provider_error_drains_siblings() {
    use crate::detection::LanguageDetector;

    let mut args = test_args();
    args.llm_detect = true;
    let config = test_server_config(&args);

    let provider = Arc::new(AlwaysRetryableProvider::new());
    let call_count = provider.call_count.clone();
    let (factory, creations) = super::support::CountingFactory::new(provider);
    let provider_manager = Arc::new(ProviderManager::with_factory(
        "",
        "",
        None,
        // The failure is permanent for this test's purposes;
        // max_attempts = 1 surfaces it immediately instead of paying
        // the full backoff chain (and drops the provider).
        ProviderConfig {
            max_attempts: 1,
            base_delay_ms: 1,
            ..Default::default()
        },
        factory,
    ));

    let texts = vec![
        "This sentence is written in English.".to_string(),
        "Dies ist ein deutscher Satz.".to_string(),
    ];
    let results = crate::detection::detect_texts(
        &config,
        crate::prompt::TranslationSyntax::Default,
        &provider_manager,
        &texts,
    )
    .await;

    // Every result is a degraded LLM-detection result (whatlang
    // fallback, tagged — not a plain whatlang-mode result).
    assert_eq!(results.len(), 2);
    for result in &results {
        assert_eq!(result.detector, Some("llm-fallback"));
    }
    // Each fallback equals whatlang's own result for its text.
    for (text, result) in texts.iter().zip(&results) {
        let own = crate::detection::WhatlangDetector.detect(text).await;
        assert_eq!(result.language.internal_code, own.language.internal_code);
        assert_eq!(result.confidence, own.confidence);
    }
    // The provider was called EXACTLY ONCE: text #1's round-trip failed
    // (setting the request's detection stop flag); text #2's detection
    // drained at the manager's stop-signal choke point instead of
    // running its own backend call.
    assert_eq!(
        call_count.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "sibling detection must drain at the manager's choke point (no backend call)"
    );
    // And the factory constructed a provider EXACTLY ONCE (text #1's
    // first-use creation): the sibling never even STARTED its own
    // creation chain — without the flag it would have, since text #1's
    // retry exhaustion drops the provider and leaves the slot empty.
    assert_eq!(
        creations.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "sibling detection must not start its own creation chain"
    );
}

/// Arch F1 (companion): a successful-but-unparseable LLM answer does
/// NOT raise the request's detection stop flag — unlike a
/// provider-error round-trip, an unusable answer is not a provider
/// failure, so every sibling detection still makes its own backend
/// call (which may return a usable answer).
#[tokio::test]
async fn test_detect_texts_unparseable_answer_does_not_drain_siblings() {
    let mut args = test_args();
    args.llm_detect = true;
    let config = test_server_config(&args);

    let provider = Arc::new(CountingUnparseableDetectProvider::new());
    let call_count = provider.call_count.clone();
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider,
        ProviderConfig::default(),
    ));

    let texts = vec![
        "This sentence is written in English.".to_string(),
        "Second English sentence here.".to_string(),
    ];
    let results = crate::detection::detect_texts(
        &config,
        crate::prompt::TranslationSyntax::Default,
        &provider_manager,
        &texts,
    )
    .await;

    // Both detections fell back to whatlang (the LLM answer was
    // garbage)...
    assert_eq!(results.len(), 2);
    for result in &results {
        assert_eq!(result.detector, Some("llm-fallback"));
    }
    // ...but EACH made its own backend call: the unparseable answer
    // must not set the stop flag and drain the sibling.
    assert_eq!(
        call_count.load(std::sync::atomic::Ordering::SeqCst),
        2,
        "an unparseable (successful) LLM answer must not drain sibling detections"
    );
}

/// E2E: /detect with `--llm-detect` uses the LLM detector (think block
/// stripped, answer parsed) instead of whatlang.
#[actix_web::test]
async fn test_detect_endpoint_with_llm_detect_enabled() {
    let mut args = test_args();
    args.llm_detect = true;
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(ThinkingDetectProvider),
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(test_server_config(&args)))
            .app_data(web::Data::new(provider_manager))
            .service(detect),
    )
    .await;

    let req = actix_test::TestRequest::post()
        .uri("/detect")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(r#"{"q":"This sentence is written in English."}"#)
        .to_request();
    let resp: Vec<serde_json::Value> = actix_test::call_and_read_body_json(&app, req).await;
    // The exact confidence 95 comes from the mock's "English 95" answer,
    // proving the LLM path was used (whatlang's confidence would differ).
    assert_eq!(resp[0]["language"], "en");
    assert_eq!(resp[0]["confidence"], 95);
    // ML-12: the LLM answer was used, so the result reports its source.
    assert_eq!(resp[0]["detector"], "llm");
}

/// ML-12: `--llm-detect` with a FAILING LLM provider — the whatlang
/// result is served, but the response object reports the degradation
/// via `"detector":"llm-fallback"` instead of masquerading as a
/// plain whatlang-mode result.
#[actix_web::test]
async fn test_detect_endpoint_llm_mode_fallback_reports_llm_fallback() {
    let mut args = test_args();
    args.llm_detect = true;
    // Every backend call fails; max_attempts = 1 so the (retryable
    // Http(500)) failure surfaces immediately instead of paying the
    // full backoff chain.
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(FailingDetectProvider),
        ProviderConfig {
            max_attempts: 1,
            base_delay_ms: 1,
            ..Default::default()
        },
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(test_server_config(&args)))
            .app_data(web::Data::new(provider_manager))
            .service(detect),
    )
    .await;

    let req = actix_test::TestRequest::post()
        .uri("/detect")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(r#"{"q":"This sentence is written in English."}"#)
        .to_request();
    let resp: Vec<serde_json::Value> = actix_test::call_and_read_body_json(&app, req).await;
    // The whatlang result for an English sentence...
    assert_eq!(resp[0]["language"], "en");
    // ...tagged as a degraded LLM-detection result.
    assert_eq!(resp[0]["detector"], "llm-fallback");
}

/// ML-12 wire-invariance: WITHOUT `--llm-detect` the /detect response
/// objects carry NO `detector` field at all (default-mode wire shape
/// is byte-identical to before the detector-source signal existed).
#[actix_web::test]
async fn test_detect_endpoint_default_mode_has_no_detector_field() {
    let args = test_args();
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(test_server_config(&args)))
            .app_data(web::Data::new(provider_manager))
            .service(detect),
    )
    .await;

    let req = actix_test::TestRequest::post()
        .uri("/detect")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(r#"{"q":"This sentence is written in English."}"#)
        .to_request();
    let resp: Vec<serde_json::Value> = actix_test::call_and_read_body_json(&app, req).await;
    assert_eq!(resp[0]["language"], "en");
    assert!(
        resp[0].get("detector").is_none(),
        "default-mode /detect response must not carry a detector field: {}",
        resp[0]
    );
}

/// F4: /detect with `--llm-detect` + BATCH `q` — each item is detected
/// independently (one LLM round-trip per item, no batching of the
/// detection prompts), and every item's result carries the LLM signal.
#[actix_web::test]
async fn test_detect_llm_detect_batch_q_detects_each_item_independently() {
    let mut args = test_args();
    args.llm_detect = true;

    let provider = Arc::new(CountingDetectProvider::new());
    let call_count = provider.call_count.clone();
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider,
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(test_server_config(&args)))
            .app_data(web::Data::new(provider_manager))
            .service(detect),
    )
    .await;

    let req = actix_test::TestRequest::post()
        .uri("/detect")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            r#"{"q":["This sentence is written in English.","Another English sentence here.","Third text for detection"]}"#,
        )
        .to_request();
    let resp: Vec<serde_json::Value> = actix_test::call_and_read_body_json(&app, req).await;

    // All three items independently answered by the LLM.
    assert_eq!(resp.len(), 3);
    for item in &resp {
        assert_eq!(item["language"], "en");
        assert_eq!(item["confidence"], 95);
        assert_eq!(item["detector"], "llm");
    }
    // One backend call per item — the detection prompts are NOT batched.
    assert_eq!(call_count.load(std::sync::atomic::Ordering::SeqCst), 3);
}

/// The detect prompt's instruction language follows the configured
/// syntax: default syntax asks in English with a system message;
/// index-translate asks in Chinese with no system message (that model
/// family is trained on Chinese instructions — the detection prompt
/// must stay in-distribution too, not just the translation prompt).
#[tokio::test]
async fn test_llm_detect_prompt_is_syntax_aware() {
    use crate::detection::LanguageDetector;

    // index-translate syntax → Chinese prompt, no system message.
    let provider = Arc::new(CapturingProvider::new());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig::default(),
    ));
    let detector = crate::detection::LlmDetector::new(
        provider_manager,
        crate::prompt::TranslationSyntax::IndexTranslate,
        fresh_detect_stop_flag(),
    );
    let _ = detector
        .detect("This sentence is written in English.")
        .await;
    let captured = provider.last_prompt.lock().unwrap().clone().unwrap();
    assert!(
        captured.system.is_none(),
        "index-translate detection must not send a system message"
    );
    assert!(
        captured.user.starts_with("检测以下文本的语言"),
        "index-translate detection prompt must be in Chinese: {}",
        captured.user
    );

    // default syntax → English prompt with a system message.
    let provider = Arc::new(CapturingProvider::new());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig::default(),
    ));
    let detector = crate::detection::LlmDetector::new(
        provider_manager,
        crate::prompt::TranslationSyntax::Default,
        fresh_detect_stop_flag(),
    );
    let _ = detector
        .detect("This sentence is written in English.")
        .await;
    let captured = provider.last_prompt.lock().unwrap().clone().unwrap();
    assert!(
        captured.system.is_some(),
        "default detection must send a system message"
    );
    assert!(
        captured.user.starts_with("Detect the language"),
        "default detection prompt must be in English: {}",
        captured.user
    );
}

/// Unit tests for the LLM detection response parser: score-range
/// handling, parenthesized language names, and internal-code vs
/// alias-code resolution.
#[test]
fn test_parse_detection_response() {
    use crate::detection::parse_detection_response;

    // Map to (internal_code, confidence) so the assertions don't depend
    // on &'static Language identity.
    let parsed = |s: &str| -> Option<(String, i32)> {
        parse_detection_response(s).map(|(l, c)| (l.internal_code.to_string(), c))
    };

    // Standard "<language> <score>" forms.
    assert_eq!(parsed("English 95"), Some(("en".to_string(), 95)));
    assert_eq!(parsed("Chinese 80"), Some(("zh".to_string(), 80)));
    // Boundary scores.
    assert_eq!(parsed("English 0"), Some(("en".to_string(), 0)));
    assert_eq!(parsed("English 100"), Some(("en".to_string(), 100)));
    // Internal code + score.
    assert_eq!(parsed("en 90"), Some(("en".to_string(), 90)));
    // Alias code + score (case-insensitive).
    assert_eq!(parsed("zh-Hans 85"), Some(("zh".to_string(), 85)));
    assert_eq!(parsed("zh-Hant 75"), Some(("zt".to_string(), 75)));
    assert_eq!(parsed("PT-BR 80"), Some(("pb".to_string(), 80)));
    // Parenthesized language NAME: "Portuguese (Brazil)" is a supported
    // language's own display name — its trailing paren is part of the
    // name, not wrapper punctuation, and must survive matching.
    assert_eq!(
        parsed("Portuguese (Brazil) 80"),
        Some(("pb".to_string(), 80)),
        "parenthetical in the language name must match"
    );
    // Out-of-range score: the number is NOT a confidence; the whole
    // string is treated as a language name, matches nothing → None (the
    // detector then falls back to whatlang).
    assert_eq!(parsed("English 150"), None);
    assert_eq!(parsed("English -5"), None);
    // No score at all → matched name with the default confidence 100.
    assert_eq!(parsed("English"), Some(("en".to_string(), 100)));
    // Quoted name (one layer of surrounding quotes is stripped).
    assert_eq!(parsed("\"English\" 90"), Some(("en".to_string(), 90)));
    // Name quoted + score OUTSIDE the quotes (the layer around the name
    // only, not the whole response) — regression guard: this shape
    // already worked before the whole-response quote stripping existed.
    assert_eq!(
        parsed("\"Portuguese (Brazil)\" 95"),
        Some(("pb".to_string(), 95))
    );
    // WHOLE response quoted, score included: the score token must not be
    // read as `95"` (non-numeric → whole string treated as a name → no
    // match). One layer of matching surrounding quotes is stripped from
    // the whole response before splitting.
    assert_eq!(
        parsed("\"Portuguese (Brazil) 95\""),
        Some(("pb".to_string(), 95))
    );
    assert_eq!(parsed("\"English 95\""), Some(("en".to_string(), 95)));
    // Single-quote flavour of the same whole-response shape.
    assert_eq!(parsed("'English 95'"), Some(("en".to_string(), 95)));
    // Mismatched quote characters are NOT a matching layer — nothing is
    // stripped, and the result is treated as a (non-matching) name.
    assert_eq!(parsed("\"English' 95"), None);
    // A bare `\"\"` must not be stripped to an empty name.
    assert_eq!(parsed("\"\""), None);
    // Unparseable → None.
    assert_eq!(parsed("gibberish xyzzy"), None);
    assert_eq!(parsed(""), None);
}

/// `match_language` strips up to TWO layers of paired surrounding
/// quotes/parens (the model occasionally double-wraps the whole answer)
/// while leaving parentheticals that belong to the language name
/// itself intact.
#[test]
fn test_match_language_double_wrapped_answers() {
    use crate::detection::match_language;

    fn matched(s: &str) -> Option<String> {
        match_language(s).map(|l| l.internal_code.to_string())
    }

    // Single-layer wrappings (pre-existing capability, regression guard).
    assert_eq!(matched("\"English\""), Some("en".to_string()));
    assert_eq!(matched("'English'"), Some("en".to_string()));
    assert_eq!(matched("(English)"), Some("en".to_string()));
    assert_eq!(matched("Portuguese (Brazil)"), Some("pb".to_string()));
    assert_eq!(matched("(Portuguese (Brazil))"), Some("pb".to_string()));

    // DOUBLE-wrapped answers (outer paren + inner quotes, or the
    // reverse): both layers must come off for the name to match.
    assert_eq!(matched("(\"Portuguese (Brazil)\")"), Some("pb".to_string()));
    assert_eq!(matched("(\"English\")"), Some("en".to_string()));
    assert_eq!(matched("\"(English)\""), Some("en".to_string()));
    assert_eq!(matched("((English))"), Some("en".to_string()));

    // Unbalanced wrapping is NOT rescued: after the (non-)stripped
    // string no longer matches a name or code.
    assert_eq!(matched("\"(English\""), None);
    assert_eq!(matched("(English"), None);

    // Unknown language strings are NOT rescued by the stripping either.
    assert_eq!(matched("Klingon"), None);
    assert_eq!(matched("\"Klingon\""), None);

    // The plain, unwrapped forms still work.
    assert_eq!(matched("English"), Some("en".to_string()));
    assert_eq!(matched("pb"), Some("pb".to_string()));
}

/// ML-13 end-to-end: a double-wrapped LLM answer
/// `("Portuguese (Brazil)")` must be PARSED as the model's own answer
/// (`detector: "llm"`) instead of degrading to the whatlang fallback
/// (which would answer from the source text's actual language and tag
/// the result `detector: "llm-fallback"`).
#[tokio::test]
async fn test_llm_detector_double_wrapped_answer_is_parsed_not_fallback() {
    use crate::detection::LanguageDetector;

    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(FixedAnswerProvider {
            answer: "(\"Portuguese (Brazil)\")",
        }),
        ProviderConfig::default(),
    ));

    let detector = crate::detection::LlmDetector::new(
        provider_manager,
        crate::prompt::TranslationSyntax::Default,
        fresh_detect_stop_flag(),
    );
    // The source text itself is English: a whatlang fallback would
    // therefore answer `en` — asserting `pb` proves the LLM answer was
    // used, not the fallback.
    let detection = detector
        .detect("This sentence is written in English.")
        .await;
    assert_eq!(detection.language.internal_code, "pb");
    assert_eq!(detection.confidence, 100);
    assert_eq!(detection.detector, Some("llm"));
}

// =====================================================================
// /detect endpoint behavior (wire level): --request-deadline coverage
// and payload validation.
// =====================================================================

/// /detect honors `--request-deadline`: with `--llm-detect`, each
/// detection is a backend round-trip, and a round-trip that outlives the
/// deadline must fail the whole request with 504 ("Request timed out
/// after {N}s ...") — previously the deadline only covered /translate
/// and a stuck detection round-trip could hold the request unboundedly.
#[actix_web::test]
async fn test_detect_endpoint_deadline_expires_with_504() {
    let mut args = test_args();
    args.llm_detect = true;
    args.request_deadline = 1; // expires before the ~1.2s detection sleep
    args.api_key = String::new(); // isolate shape behavior from the 403 key path
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(SlowDetectProvider),
        ProviderConfig::default(),
    ));

    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(test_server_config(&args)))
            .app_data(web::Data::new(provider_manager))
            .service(detect),
    )
    .await;

    let req = actix_test::TestRequest::post()
        .uri("/detect")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(r#"{"q":"This sentence is written in English."}"#)
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(
        resp.status(),
        504,
        "a detection round-trip past the deadline must be 504"
    );
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(
        body["error"],
        "Request timed out after 1s waiting on the detection backend (see --request-deadline); try a smaller payload or a faster backend"
    );
}

/// Control for the deadline test above: the same slow detection provider
/// with `request_deadline = 0` (disabled, `test_args()` default)
/// completes normally — the 504 comes from the deadline wrapper, not
/// from the detection itself.
#[actix_web::test]
async fn test_detect_endpoint_deadline_disabled_completes_slow_detection() {
    let mut args = test_args();
    args.llm_detect = true;
    args.api_key = String::new();
    // request_deadline stays at test_args()'s 0 (disabled).
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(SlowDetectProvider),
        ProviderConfig::default(),
    ));

    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(test_server_config(&args)))
            .app_data(web::Data::new(provider_manager))
            .service(detect),
    )
    .await;

    let req = actix_test::TestRequest::post()
        .uri("/detect")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(r#"{"q":"This sentence is written in English."}"#)
        .to_request();
    let resp: Vec<serde_json::Value> = actix_test::call_and_read_body_json(&app, req).await;
    assert_eq!(resp[0]["language"], "en");
    assert_eq!(resp[0]["detector"], "llm");
}

/// /detect payload validation (shared `check_params`, same semantics as
/// /translate): missing `q` → 400 "missing q parameter", blank `q` →
/// 400 "q parameter is empty", over-`--char-limit` `q` → 400 with the
/// actual length in the message. No backend call happens on any of
/// these paths.
#[actix_web::test]
async fn test_detect_endpoint_payload_validation_400s() {
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
        ProviderConfig::default(),
    ));

    // Missing q entirely → 400 "missing q parameter".
    {
        let mut args = test_args();
        args.api_key = String::new();
        let pm = provider_manager.clone();
        let app = actix_test::init_service(
            App::new()
                .app_data(web::Data::new(test_server_config(&args)))
                .app_data(web::Data::new(pm))
                .service(detect),
        )
        .await;
        let resp = actix_test::call_service(
            &app,
            actix_test::TestRequest::post()
                .uri("/detect")
                .insert_header(("Content-Type", "application/json"))
                .set_payload("{}")
                .to_request(),
        )
        .await;
        assert_eq!(resp.status(), 400);
        let body: serde_json::Value = actix_test::read_body_json(resp).await;
        assert_eq!(body["error"], "Invalid request: missing q parameter");
    }

    // Blank q (whitespace-only) → 400 "q parameter is empty".
    {
        let mut args = test_args();
        args.api_key = String::new();
        let pm = provider_manager.clone();
        let app = actix_test::init_service(
            App::new()
                .app_data(web::Data::new(test_server_config(&args)))
                .app_data(web::Data::new(pm))
                .service(detect),
        )
        .await;
        let resp = actix_test::call_service(
            &app,
            actix_test::TestRequest::post()
                .uri("/detect")
                .insert_header(("Content-Type", "application/json"))
                .set_payload(r#"{"q":"   "}"#)
                .to_request(),
        )
        .await;
        assert_eq!(resp.status(), 400);
        let body: serde_json::Value = actix_test::read_body_json(resp).await;
        assert_eq!(body["error"], "Invalid request: q parameter is empty");
    }

    // Over-char-limit q → 400 with the length in the message.
    {
        let mut args = test_args();
        args.api_key = String::new();
        args.char_limit = 5;
        let pm = provider_manager.clone();
        let app = actix_test::init_service(
            App::new()
                .app_data(web::Data::new(test_server_config(&args)))
                .app_data(web::Data::new(pm))
                .service(detect),
        )
        .await;
        let resp = actix_test::call_service(
            &app,
            actix_test::TestRequest::post()
                .uri("/detect")
                .insert_header(("Content-Type", "application/json"))
                .set_payload(r#"{"q":"Hello World"}"#)
                .to_request(),
        )
        .await;
        assert_eq!(resp.status(), 400);
        let body: serde_json::Value = actix_test::read_body_json(resp).await;
        assert_eq!(
            body["error"],
            "Invalid request: total text length (11) exceeds maximum allowed (5)"
        );
    }
}
