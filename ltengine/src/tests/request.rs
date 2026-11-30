//! Request wire shapes, validation, and CLI argument checks.

use crate::backend::{ProviderConfig, ProviderManager};
use crate::detect::detect;
use crate::translate::translate;

use super::support::*;
use crate::endpoints::{suggest, translate_file};
use crate::request::{QueryText, TranslateRequest, check_params};
use actix_web::test as actix_test;
use actix_web::{App, http::StatusCode, web};
use clap::Parser as _;
use std::sync::Arc;

/// `q` deserializes from either a JSON scalar (Single) or an array
/// (Batch) — the two wire shapes of the query text.
#[actix_web::test]
async fn test_query_text_deserializes_string_and_array() {
    let scalar: TranslateRequest = serde_json::from_value(serde_json::json!({
        "q": "Hello",
        "source": "en",
        "target": "es"
    }))
    .unwrap();
    assert_eq!(scalar.q, Some(QueryText::Single("Hello".to_string())));

    let batch: TranslateRequest = serde_json::from_value(serde_json::json!({
        "q": ["Hello", "World"],
        "source": "en",
        "target": "es"
    }))
    .unwrap();
    assert_eq!(
        batch.q,
        Some(QueryText::Batch(vec![
            "Hello".to_string(),
            "World".to_string()
        ]))
    );
}

/// `check_params` rejects absent, blank, or over-limit `q` (and
/// missing `source`/`target`) with the specific 400 messages, without
/// calling the backend.
#[actix_web::test]
async fn test_query_text_validation_rejects_empty_blank_and_over_limit_requests() {
    let mut args = test_args();
    args.char_limit = 5;

    let empty_batch = TranslateRequest {
        q: Some(QueryText::Batch(Vec::new())),
        source: Some("en".to_string()),
        target: Some("es".to_string()),
        format: None,
        tone: None,
        syntax: None,
        inst_trans_hard: None,
        inst_trans_soft: None,
        inst_trans_genre: None,
        api_key: None,
        alternatives: None,
        enable_cleanup_reporting: None,
        enable_performance_reporting: None,
    };
    assert_eq!(
        check_params(
            &empty_batch,
            &args,
            &[
                ("source", &empty_batch.source),
                ("target", &empty_batch.target)
            ]
        )
        .unwrap_err()
        .status,
        400
    );

    let blank_item = TranslateRequest {
        q: Some(QueryText::Batch(vec![
            "Hello".to_string(),
            "  ".to_string(),
        ])),
        source: Some("en".to_string()),
        target: Some("es".to_string()),
        format: None,
        tone: None,
        syntax: None,
        inst_trans_hard: None,
        inst_trans_soft: None,
        inst_trans_genre: None,
        api_key: None,
        alternatives: None,
        enable_cleanup_reporting: None,
        enable_performance_reporting: None,
    };
    assert_eq!(
        check_params(
            &blank_item,
            &args,
            &[
                ("source", &blank_item.source),
                ("target", &blank_item.target)
            ]
        )
        .unwrap_err()
        .status,
        400
    );

    // Total length over char_limit should be rejected with 400.
    let total_over_limit = TranslateRequest {
        q: Some(QueryText::Batch(vec![
            "Hello".to_string(),
            "World".to_string(),
        ])),
        source: Some("en".to_string()),
        target: Some("es".to_string()),
        format: None,
        tone: None,
        syntax: None,
        inst_trans_hard: None,
        inst_trans_soft: None,
        inst_trans_genre: None,
        api_key: None,
        alternatives: None,
        enable_cleanup_reporting: None,
        enable_performance_reporting: None,
    };
    assert_eq!(
        check_params(
            &total_over_limit,
            &args,
            &[
                ("source", &total_over_limit.source),
                ("target", &total_over_limit.target)
            ]
        )
        .unwrap_err()
        .status,
        400
    ); // Should reject because total length (10) > char_limit (5)

    // Total length exactly at char_limit is accepted (the limit is
    // inclusive: only strictly greater totals are rejected). The single
    // text "Hello" is exactly 5 characters, matching char_limit above.
    let total_at_limit = TranslateRequest {
        q: Some(QueryText::Single("Hello".to_string())),
        source: Some("en".to_string()),
        target: Some("es".to_string()),
        format: None,
        tone: None,
        syntax: None,
        inst_trans_hard: None,
        inst_trans_soft: None,
        inst_trans_genre: None,
        api_key: None,
        alternatives: None,
        enable_cleanup_reporting: None,
        enable_performance_reporting: None,
    };
    assert!(
        check_params(
            &total_at_limit,
            &args,
            &[
                ("source", &total_at_limit.source),
                ("target", &total_at_limit.target)
            ]
        )
        .is_ok(),
        "total length == char_limit must be accepted"
    );

    args.batch_limit = 1;
    let batch_over_limit = TranslateRequest {
        q: Some(QueryText::Batch(vec!["Hi".to_string(), "Yo".to_string()])),
        source: Some("en".to_string()),
        target: Some("es".to_string()),
        format: None,
        tone: None,
        syntax: None,
        inst_trans_hard: None,
        inst_trans_soft: None,
        inst_trans_genre: None,
        api_key: None,
        alternatives: None,
        enable_cleanup_reporting: None,
        enable_performance_reporting: None,
    };
    let err = check_params(
        &batch_over_limit,
        &args,
        &[
            ("source", &batch_over_limit.source),
            ("target", &batch_over_limit.target),
        ],
    )
    .unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.error.contains("batch size"));
}

/// `/translate` response shape: a scalar `q` yields scalar
/// `translatedText`; an array `q` yields an array of the same length,
/// in input order.
#[actix_web::test]
async fn test_translate_scalar_and_batch_response_shapes() {
    let args = Arc::new(test_args());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
        ProviderConfig::default(),
    ));

    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(args))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    let scalar_req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(r#"{"q":"Hello","source":"en","target":"es","alternatives":1}"#)
        .to_request();
    let scalar_resp: serde_json::Value =
        actix_test::call_and_read_body_json(&app, scalar_req).await;
    assert_eq!(scalar_resp["translatedText"], "TranslatedText");
    assert!(
        scalar_resp["alternatives"]
            .as_array()
            .is_some_and(Vec::is_empty)
    );

    let batch_req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(r#"{"q":["Hello","World"],"source":"en","target":"es","alternatives":1}"#)
        .to_request();
    let batch_resp: serde_json::Value = actix_test::call_and_read_body_json(&app, batch_req).await;
    assert_eq!(
        batch_resp["translatedText"],
        serde_json::json!(["TranslatedText", "TranslatedText"])
    );
    assert_eq!(batch_resp["alternatives"], serde_json::json!([[], []]));

    let form_req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/x-www-form-urlencoded"))
        .set_payload("q=Hello&source=en&target=es")
        .to_request();
    let form_resp: serde_json::Value = actix_test::call_and_read_body_json(&app, form_req).await;
    assert_eq!(form_resp["translatedText"], "TranslatedText");
}

/// With `source="auto"` and a batch `q`, `detectedLanguage` is an
/// array aligned with `q` (one detection result per text).
#[actix_web::test]
async fn test_translate_auto_batch_detected_language_shape() {
    let args = Arc::new(test_args());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
        ProviderConfig::default(),
    ));

    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(args))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            r#"{"q":["This sentence is written in English with several common English words","Cette phrase est écrite en français avec plusieurs mots français courants"],"source":"auto","target":"es"}"#,
        )
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
    assert_eq!(
        resp["translatedText"],
        serde_json::json!(["TranslatedText", "TranslatedText"])
    );
    assert_eq!(resp["detectedLanguage"].as_array().map(Vec::len), Some(2));
    assert_eq!(resp["detectedLanguage"][0]["language"], "en");
    assert_eq!(resp["detectedLanguage"][1]["language"], "fr");
}

/// `/detect` accepts a batch `q` array and returns one
/// `{language, confidence}` entry per text, in input order.
#[actix_web::test]
async fn test_detect_accepts_batch_q() {
    let args = Arc::new(test_args());
    // The server always registers a provider manager as app data (the
    // detection orchestration takes one even on the whatlang path, where
    // it goes unused).
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(args))
            .app_data(web::Data::new(provider_manager))
            .service(detect),
    )
    .await;

    let req = actix_test::TestRequest::post()
        .uri("/detect")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            r#"{"q":["This sentence is written in English with several common English words","Cette phrase est écrite en français avec plusieurs mots français courants"]}"#,
        )
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(body.as_array().map(Vec::len), Some(2));
    assert_eq!(body[0]["language"], "en");
    assert_eq!(body[1]["language"], "fr");
    assert!(body[0]["confidence"].is_number());
    assert!(body[1]["confidence"].is_number());
}

/// The LibreTranslate-compatible endpoints that LTEngine intentionally
/// does not implement must answer 501 (not 404/500) so LibreTranslate
/// clients can feature-detect them.
#[actix_web::test]
async fn test_not_implemented_endpoints_return_501() {
    let app = actix_test::init_service(App::new().service(translate_file).service(suggest)).await;

    for path in ["/translate_file", "/suggest"] {
        let req = actix_test::TestRequest::post()
            .uri(path)
            .insert_header(("Content-Type", "application/json"))
            .set_payload(r#"{"q":"hello"}"#)
            .to_request();
        let resp = actix_test::call_service(&app, req).await;
        assert_eq!(
            resp.status(),
            StatusCode::NOT_IMPLEMENTED,
            "{path} must answer 501"
        );
        let body: serde_json::Value = actix_test::read_body_json(resp).await;
        assert_eq!(body["error"], "Not implemented");
    }
}

/// A `syntax` value outside the enum's wire values is rejected with 400
/// (the supported-values list in the message is derived from the enum).
#[actix_web::test]
async fn test_translate_rejects_invalid_syntax() {
    let args = Arc::new(test_args());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
        ProviderConfig::default(),
    ));

    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(args))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(r#"{"q":"Hello","source":"en","target":"es","syntax":"bogus"}"#)
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 400);
}

/// Effective syntax: without a per-request `syntax` field the server-level
/// default is used; a per-request value overrides it.
#[actix_web::test]
async fn test_translate_effective_syntax_precedence() {
    let provider = Arc::new(CapturingProvider::new());
    let args = Arc::new(test_args()); // server-level default: TranslationSyntax::Default
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig::default(),
    ));

    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(args))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    // No per-request syntax → server default (English prompt, no temperature).
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(r#"{"q":"hello","source":"en","target":"zh"}"#)
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
    assert_eq!(resp["translatedText"], "翻译结果");
    let captured = {
        let guard = provider.last_prompt.lock().unwrap();
        guard.as_ref().unwrap().clone()
    };
    assert!(
        captured
            .system
            .as_deref()
            .is_some_and(|s| s.starts_with("You are an expert linguist"))
    );
    assert_eq!(captured.temperature, None);

    // Per-request syntax=index-translate overrides the server default.
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(r#"{"q":"hello","source":"en","target":"zh","syntax":"index-translate"}"#)
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
    assert_eq!(resp["translatedText"], "翻译结果");
    let captured = {
        let guard = provider.last_prompt.lock().unwrap();
        guard.as_ref().unwrap().clone()
    };
    assert!(captured.system.is_none());
    assert_eq!(captured.temperature, Some(0.0));
    assert_eq!(
        captured.user,
        "请将以下英语文本翻译为中文，直接输出翻译结果，不要进行任何解释。\n\nhello"
    );
}

/// The `syntax` field is honored in multipart/form-data requests too.
#[actix_web::test]
async fn test_translate_multipart_syntax_field() {
    let args = Arc::new(test_args());
    let provider = Arc::new(CapturingProvider::new());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig::default(),
    ));

    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(args))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    // Invalid syntax value → 400.
    let body = "--b\r\n".to_string()
        + "Content-Disposition: form-data; name=\"q\"\r\n\r\nHello\r\n--b\r\n"
        + "Content-Disposition: form-data; name=\"source\"\r\n\r\nen\r\n--b\r\n"
        + "Content-Disposition: form-data; name=\"target\"\r\n\r\nes\r\n--b\r\n"
        + "Content-Disposition: form-data; name=\"syntax\"\r\n\r\nbogus\r\n--b--\r\n";
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "multipart/form-data; boundary=b"))
        .set_payload(body)
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 400);

    // Valid syntax value → 200 (translated).
    let body = "--b\r\n".to_string()
        + "Content-Disposition: form-data; name=\"q\"\r\n\r\nHello\r\n--b\r\n"
        + "Content-Disposition: form-data; name=\"source\"\r\n\r\nen\r\n--b\r\n"
        + "Content-Disposition: form-data; name=\"target\"\r\n\r\nes\r\n--b\r\n"
        + "Content-Disposition: form-data; name=\"syntax\"\r\n\r\nindex-translate\r\n--b--\r\n";
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "multipart/form-data; boundary=b"))
        .set_payload(body)
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 200);

    // The syntax must have actually taken effect: the captured prompt has
    // the index-translate shape (no system message, temperature 0,
    // Chinese instruction) rather than the default English prompt.
    let captured = provider.last_prompt.lock().unwrap().clone().unwrap();
    assert!(captured.system.is_none());
    assert_eq!(captured.temperature, Some(0.0));
    assert!(
        captured.user.contains("请将以下英语文本翻译为西班牙语"),
        "expected index-translate instruction, got: {}",
        captured.user
    );
}

/// The `inst_trans_*` constraint fields are honored in
/// multipart/form-data requests too: the server assembles the same
/// instruction scaffold from them as it does from JSON/form bodies.
#[actix_web::test]
async fn test_translate_multipart_inst_trans_fields() {
    let args = Arc::new(test_args());
    let provider = Arc::new(CapturingProvider::new());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig::default(),
    ));

    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(args))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    let body = "--b\r\n".to_string()
        + "Content-Disposition: form-data; name=\"q\"\r\n\r\nHello\r\n--b\r\n"
        + "Content-Disposition: form-data; name=\"source\"\r\n\r\nen\r\n--b\r\n"
        + "Content-Disposition: form-data; name=\"target\"\r\n\r\nzh\r\n--b\r\n"
        + "Content-Disposition: form-data; name=\"syntax\"\r\n\r\nindex-translate\r\n--b\r\n"
        + "Content-Disposition: form-data; name=\"inst_trans_hard\"\r\n\r\n保持简短\n使用敬语\r\n--b\r\n"
        + "Content-Disposition: form-data; name=\"inst_trans_soft\"\r\n\r\n正式语气\r\n--b\r\n"
        + "Content-Disposition: form-data; name=\"inst_trans_genre\"\r\n\r\n小说\r\n--b--\r\n";
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "multipart/form-data; boundary=b"))
        .set_payload(body)
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
    assert_eq!(resp["translatedText"], "翻译结果");

    // The multipart fields must have produced the server-assembled
    // scaffold (same shape as the JSON wire path): the genre appears in
    // the subject line (英语小说), hard lines are numbered 【硬性要求】, the
    // soft line is a 【注意】 entry.
    let captured = provider.last_prompt.lock().unwrap().clone().unwrap();
    assert!(captured.system.is_none());
    assert_eq!(captured.temperature, Some(0.0));
    assert!(
        captured
            .user
            .contains("请将以下英语小说翻译成中文，并且严格遵循所有约束要求。"),
        "genre missing from subject line, got: {}",
        captured.user
    );
    assert!(
        captured.user.contains("1. 【硬性要求】保持简短"),
        "first hard line missing, got: {}",
        captured.user
    );
    assert!(
        captured.user.contains("2. 【硬性要求】使用敬语"),
        "second hard line missing, got: {}",
        captured.user
    );
    assert!(
        captured.user.contains("3. 【注意】正式语气"),
        "soft line missing, got: {}",
        captured.user
    );
    assert!(
        captured.user.contains("【源文】\nHello"),
        "raw q must appear under 【源文】, got: {}",
        captured.user
    );
}

/// `--chunk-size` below the 256-character floor would fan out thousands
/// of chunk requests (and, at the extreme, an effectively non-terminating
/// request); clap rejects it up front.
///
/// `--translation-syntax` is passed explicitly on purpose: clap only
/// falls back to an argument's env var when the flag is ABSENT on the
/// command line (clap_builder `Parser::add_env`: "Use env only if the arg
/// was absent among command line args"). Passing it here keeps this parse
/// from reading `LTE_TRANSLATION_SYNTAX` at all — otherwise it would race
/// with the `env::remove_var` mutation in
/// `test_cli_translation_syntax_parsing` under parallel `cargo test`
/// (process-wide env mutation is unsafe to mix with concurrent reads).
#[test]
fn test_cli_chunk_size_below_min_rejected() {
    let result: Result<crate::cli::Args, clap::Error> = crate::cli::Args::try_parse_from([
        "ltengine",
        "--chunk-size",
        "0",
        "--translation-syntax",
        "default",
    ]);
    assert!(result.is_err(), "chunk-size 0 must be rejected");

    let result: Result<crate::cli::Args, clap::Error> = crate::cli::Args::try_parse_from([
        "ltengine",
        "--chunk-size",
        "255",
        "--translation-syntax",
        "default",
    ]);
    assert!(result.is_err(), "chunk-size below 256 must be rejected");

    let args = crate::cli::Args::try_parse_from([
        "ltengine",
        "--chunk-size",
        "256",
        "--translation-syntax",
        "default",
    ])
    .unwrap();
    assert_eq!(args.chunk_size, 256);
}

/// --char-limit counts characters, not bytes (CJK text must not be
/// triple-counted against the limit).
#[test]
fn test_query_text_total_len_counts_chars_not_bytes() {
    let single = QueryText::Single("啊啊啊啊".to_string()); // 4 chars, 12 bytes
    assert_eq!(single.total_len(), 4);
    let batch = QueryText::Batch(vec!["hi".to_string(), "你好".to_string()]); // 2 + 2 chars
    assert_eq!(batch.total_len(), 4);
}

/// --max-parallel 0 would create a Semaphore::new(0) whose permits never
/// resolve, hanging every chunked request forever; clap rejects it up front
/// (must be >= 1), mirroring the --chunk-size validation.
///
/// `--translation-syntax` is passed explicitly to avoid the env-var read
/// racing `test_cli_translation_syntax_parsing`'s `env::remove_var` (see
/// `test_cli_chunk_size_below_min_rejected`).
#[test]
fn test_cli_max_parallel_zero_rejected() {
    let result: Result<crate::cli::Args, clap::Error> = crate::cli::Args::try_parse_from([
        "ltengine",
        "--max-parallel",
        "0",
        "--translation-syntax",
        "default",
    ]);
    assert!(result.is_err(), "max-parallel 0 must be rejected");

    let args = crate::cli::Args::try_parse_from([
        "ltengine",
        "--max-parallel",
        "1",
        "--translation-syntax",
        "default",
    ])
    .unwrap();
    assert_eq!(args.max_parallel, 1);
}

// ---------------------------------------------------------------------------
// index-translate × chunking, detector fallbacks, and remaining coverage
// Request-layer validation gaps.
// ---------------------------------------------------------------------------

/// The `syntax` field is honored in application/x-www-form-urlencoded
/// requests too (not just JSON and multipart).
#[actix_web::test]
async fn test_translate_form_urlencoded_syntax() {
    let provider = Arc::new(CapturingProvider::new());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(test_args())))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/x-www-form-urlencoded"))
        .set_payload("q=Hello&source=en&target=zh&syntax=index-translate")
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
    assert_eq!(resp["translatedText"], "翻译结果");

    let captured = provider.last_prompt.lock().unwrap().clone().unwrap();
    assert!(captured.system.is_none());
    assert_eq!(captured.temperature, Some(0.0));
    assert!(
        captured.user.contains("请将以下英语文本翻译为中文"),
        "{}",
        captured.user
    );
}

/// index-translate + batch `q`: every string in the batch is wrapped in
/// its own index-translate instruction (one backend call per string), and
/// the response stays array-shaped.
#[actix_web::test]
async fn test_translate_index_translate_batch_q() {
    let provider = Arc::new(CapturingProvider::new());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(test_args())))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            r#"{"q":["Good morning","Good night"],"source":"en","target":"zh","syntax":"index-translate"}"#,
        )
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;

    let arr = resp["translatedText"]
        .as_array()
        .expect("batch response must stay array-shaped");
    assert_eq!(arr.len(), 2);
    assert_eq!(arr[0], "翻译结果");
    assert_eq!(arr[1], "翻译结果");

    // The last per-string prompt is index-translate-shaped and wraps the
    // SECOND item (proving per-string wrapping, not a single joined prompt).
    let captured = provider.last_prompt.lock().unwrap().clone().unwrap();
    assert!(captured.system.is_none());
    assert_eq!(captured.temperature, Some(0.0));
    assert!(captured.user.ends_with("Good night"), "{}", captured.user);
    assert!(
        captured.user.contains("请将以下英语文本翻译为中文"),
        "{}",
        captured.user
    );
}

/// Server started with `--api-key`: a missing or wrong request key is
/// rejected with 403; the correct key translates normally.
#[actix_web::test]
async fn test_translate_api_key_enforced() {
    let mut args = test_args();
    args.api_key = "secret-key".to_string();
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
        ProviderConfig::default(),
    ));

    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    // Missing key → 403.
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(r#"{"q":"Hello","source":"en","target":"es"}"#)
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 403);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(body["error"], "Invalid API key");

    // Wrong key → 403.
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(r#"{"q":"Hello","source":"en","target":"es","api_key":"wrong"}"#)
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 403);

    // Correct key → 200.
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(r#"{"q":"Hello","source":"en","target":"es","api_key":"secret-key"}"#)
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
    assert_eq!(resp["translatedText"], "TranslatedText");
}

// ---------------------------------------------------------------------------
// Request-layer gaps from the code review: exact blank-item messages,
// oversized-payload error mapping, and the two new CLI timeout flags.
// ---------------------------------------------------------------------------

/// `check_params` distinguishes a batch with SOME blank items from an
/// ALL-blank batch: the former gets a count ("q contains N blank
/// item(s)"), the latter the empty-parameter message — both 400.
#[test]
fn test_check_params_blank_item_messages() {
    let args = test_args();

    // One of two items blank → "q contains 1 blank item(s)".
    let some_blank = TranslateRequest {
        q: Some(QueryText::Batch(vec![
            "hello".to_string(),
            "  ".to_string(),
        ])),
        source: Some("en".to_string()),
        target: Some("es".to_string()),
        format: None,
        tone: None,
        syntax: None,
        inst_trans_hard: None,
        inst_trans_soft: None,
        inst_trans_genre: None,
        api_key: None,
        alternatives: None,
        enable_cleanup_reporting: None,
        enable_performance_reporting: None,
    };
    let err = check_params(
        &some_blank,
        &args,
        &[
            ("source", &some_blank.source),
            ("target", &some_blank.target),
        ],
    )
    .unwrap_err();
    assert_eq!(err.status, 400);
    assert_eq!(err.error, "Invalid request: q contains 1 blank item(s)");

    // Every item blank → "q parameter is empty" (a batch was sent on
    // the wire, but it carries no translatable text).
    let all_blank = TranslateRequest {
        q: Some(QueryText::Batch(vec![String::new(), "   ".to_string()])),
        source: Some("en".to_string()),
        target: Some("es".to_string()),
        format: None,
        tone: None,
        syntax: None,
        inst_trans_hard: None,
        inst_trans_soft: None,
        inst_trans_genre: None,
        api_key: None,
        alternatives: None,
        enable_cleanup_reporting: None,
        enable_performance_reporting: None,
    };
    let err = check_params(
        &all_blank,
        &args,
        &[("source", &all_blank.source), ("target", &all_blank.target)],
    )
    .unwrap_err();
    assert_eq!(err.status, 400);
    assert_eq!(err.error, "Invalid request: q parameter is empty");
}

/// A JSON body above actix-web's default `JsonConfig` limit (2 MiB — the
/// server registers no custom `JsonConfig`, so the crate default applies)
/// fails during payload extraction — BEFORE `check_params` — and maps
/// through `From<actix_web::Error> for ErrorResponse` to 413 with the
/// generic "Invalid request payload" message (actix's error detail is
/// server-side only).
// Gated out of MIRI: building + transmitting + parsing a ~2 MiB JSON
// payload under the MIRI interpreter (100–1000× slower than native)
// takes an unreasonably long time. The behavior being pinned (413 +
// generic message on payload-limit overflow) has no native-speed
// dependency, so the gate is about runtime cost, not flakiness.
#[cfg(not(miri))]
#[actix_web::test]
async fn test_translate_oversized_json_payload_maps_to_generic_error() {
    let args = Arc::new(test_args());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
        ProviderConfig::default(),
    ));

    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(args))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    // Well-formed JSON whose body (~2 MiB + field overhead) exceeds
    // actix-web's 2 MiB default JSON limit. If extraction had succeeded,
    // `check_params` would have produced its own 400 message (the 2M-char
    // text also blows past char_limit); the 413 + generic message proves
    // extraction failed first.
    let body = serde_json::json!({
        "q": "a".repeat(2_097_160),
        "source": "en",
        "target": "es"
    });
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(body.to_string())
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
    let err_body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(err_body["error"], "Invalid request payload");
}

/// `--request-deadline` and `--backend-timeout` parse into `Args`;
/// `--backend-timeout 0` is accepted (it means "no per-call timeout",
/// not a parse error — there is no clap range constraint on it).
///
/// `--translation-syntax` is passed explicitly to avoid the env-var read
/// racing `test_cli_translation_syntax_parsing`'s `env::remove_var`
/// (see `test_cli_chunk_size_below_min_rejected`).
#[test]
fn test_cli_request_deadline_and_backend_timeout_parsing() {
    let args = crate::cli::Args::try_parse_from([
        "ltengine",
        "--request-deadline",
        "5",
        "--backend-timeout",
        "30",
        "--translation-syntax",
        "default",
    ])
    .unwrap();
    assert_eq!(args.request_deadline, 5);
    assert_eq!(args.backend_timeout, 30);

    let args = crate::cli::Args::try_parse_from([
        "ltengine",
        "--backend-timeout",
        "0",
        "--translation-syntax",
        "default",
    ])
    .unwrap();
    assert_eq!(args.backend_timeout, 0);
}
