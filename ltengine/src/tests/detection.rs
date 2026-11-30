//! LLM language-detector behavior (thinking-block stripping and whatlang
//! fallbacks).

use super::support::*;
use crate::backend::{ProviderConfig, ProviderManager};
use crate::detect::detect;
use actix_web::test as actix_test;
use actix_web::{App, web};
use std::sync::Arc;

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
    );
    let detection = detector
        .detect("This sentence is written in English.")
        .await;
    assert_eq!(detection.language.internal_code, "en");
    assert_eq!(detection.confidence, 95);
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
    );
    let text = "This sentence is written in English.";
    let detection = detector.detect(text).await;

    let fallback = crate::detection::WhatlangDetector.detect(text).await;
    assert_eq!(
        detection.language.internal_code,
        fallback.language.internal_code
    );
    assert_eq!(detection.confidence, fallback.confidence);
}

/// LlmDetector: a provider error must fall back to whatlang, not propagate.
#[tokio::test]
async fn test_llm_detector_provider_error_falls_back_to_whatlang() {
    use crate::detection::LanguageDetector;

    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(FailingDetectProvider),
        ProviderConfig::default(),
    ));
    let detector = crate::detection::LlmDetector::new(
        provider_manager,
        crate::prompt::TranslationSyntax::Default,
    );
    let text = "This sentence is written in English.";
    let detection = detector.detect(text).await;

    let fallback = crate::detection::WhatlangDetector.detect(text).await;
    assert_eq!(
        detection.language.internal_code,
        fallback.language.internal_code
    );
    assert_eq!(detection.confidence, fallback.confidence);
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
            .app_data(web::Data::new(Arc::new(args)))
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
    // Unparseable → None.
    assert_eq!(parsed("gibberish xyzzy"), None);
    assert_eq!(parsed(""), None);
}

/// The provider manager is REQUIRED for /detect in both server modes
/// (detect_texts takes it unconditionally — even a whatlang-only
/// deployment registers it, because the LLM-detector path is selected
/// at request time), so an app without it must fail with a clear 500
/// message, not hang or panic on extraction.
#[actix_web::test]
async fn test_detect_without_provider_manager_returns_500() {
    // Only the Args app data is registered — the provider-manager app
    // data is deliberately absent.
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(test_args())))
            .service(detect),
    )
    .await;

    let req = actix_test::TestRequest::post()
        .uri("/detect")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(r#"{"q":"This sentence is written in English."}"#)
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 500);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(
        body["error"],
        "Provider manager not available; cannot detect languages"
    );
}
