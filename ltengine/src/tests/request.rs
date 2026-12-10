//! Request wire shapes, validation, and CLI argument checks.

use super::support::*;
use crate::backend::{ProviderConfig, ProviderManager};
use crate::detect::detect;
use crate::translate::translate;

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
    let config = test_server_config(&args);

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
            &config,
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
            &config,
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
            &config,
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
            &config,
            &[
                ("source", &total_at_limit.source),
                ("target", &total_at_limit.target)
            ]
        )
        .is_ok(),
        "total length == char_limit must be accepted"
    );

    args.batch_limit = 1;
    let config = test_server_config(&args);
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
        &config,
        &[
            ("source", &batch_over_limit.source),
            ("target", &batch_over_limit.target),
        ],
    )
    .unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.error.contains("batch size"));

    // Item count exactly at batch_limit is accepted (the limit is
    // inclusive: only strictly greater counts are rejected) — the
    // sibling of the char-limit boundary pin above. The single "Hi"
    // item is exactly batch_limit (1) above, and its 2-char length
    // also stays under char_limit (5).
    let batch_at_limit = TranslateRequest {
        q: Some(QueryText::Batch(vec!["Hi".to_string()])),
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
            &batch_at_limit,
            &config,
            &[
                ("source", &batch_at_limit.source),
                ("target", &batch_at_limit.target)
            ]
        )
        .is_ok(),
        "item count == batch_limit must be accepted"
    );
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
            .app_data(web::Data::new(test_server_config(&args)))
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
            .app_data(web::Data::new(test_server_config(&args)))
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
            .app_data(web::Data::new(test_server_config(&args)))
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
            .app_data(web::Data::new(test_server_config(&args)))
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
            .app_data(web::Data::new(test_server_config(&args)))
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
            .app_data(web::Data::new(test_server_config(&args)))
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
            .app_data(web::Data::new(test_server_config(&args)))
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
/// triple-counted against the limit); the blank-item count comes from
/// the same single pass.
#[test]
fn test_query_text_blank_and_total_len_counts_chars_not_bytes() {
    let single = QueryText::Single("啊啊啊啊".to_string()); // 4 chars, 12 bytes
    assert_eq!(single.blank_and_total_len(), (0, 4));
    let batch = QueryText::Batch(vec!["hi".to_string(), "你好".to_string()]); // 2 + 2 chars
    assert_eq!(batch.blank_and_total_len(), (0, 4));
    let blanky = QueryText::Batch(vec!["".to_string(), "hi".to_string()]); // one blank item
    assert_eq!(blanky.blank_and_total_len(), (1, 2));
}

/// `shaped_translated_text`'s Single-shape defensive branch: an EMPTY
/// results vector (unreachable in the pipeline — a Single `q` always
/// yields exactly one translated text before the response is built)
/// must shape to JSON `null` rather than panic or invent a shape.
/// `shaped_empty_alternatives`' two branches were likewise never
/// unit-asserted (only their end-to-end wire shape in response bodies
/// was exercised), so they are pinned here at zero extra cost:
/// Single → bare `[]`, Batch → one empty array per item.
#[test]
fn test_shaped_translated_text_single_empty_results_is_null() {
    let single = QueryText::Single("Hello".to_string());

    // The defensive branch: Single + empty results → Value::Null.
    assert_eq!(
        single.shaped_translated_text(Vec::new()),
        serde_json::Value::Null,
        "an empty Single result must shape to JSON null"
    );

    // The same function's normal Single branch stays a scalar string.
    assert_eq!(
        single.shaped_translated_text(vec!["Hola".to_string()]),
        serde_json::json!("Hola"),
        "a non-empty Single result must shape to a JSON string"
    );

    // The batch branch passes the vector through as a JSON array
    // (empty batch → empty array, not null).
    let empty_batch = QueryText::Batch(Vec::new());
    assert_eq!(
        empty_batch.shaped_translated_text(Vec::new()),
        serde_json::json!([]),
        "an empty Batch result must shape to []"
    );

    // `shaped_empty_alternatives`: Single → bare empty array ...
    assert_eq!(
        single.shaped_empty_alternatives(),
        serde_json::json!([]),
        "a Single request must shape alternatives to a bare []"
    );
    // ... Batch → one empty array per item (the LibreTranslate wire
    // shape).
    let batch3 = QueryText::Batch(vec!["a".to_string(), "b".to_string(), "c".to_string()]);
    assert_eq!(
        batch3.shaped_empty_alternatives(),
        serde_json::json!([[], [], []]),
        "a 3-item Batch must shape alternatives to three empty arrays"
    );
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

/// --char-limit 0 would reject every non-empty /translate with 400
/// (the service comes up healthy but can never translate anything,
/// silently); --batch-limit 0 rejects every batch q the same way. clap
/// rejects both up front (range 1..), mirroring the --chunk-size and
/// --max-parallel validation.
///
/// `--translation-syntax` is passed explicitly to avoid the env-var read
/// racing `test_cli_translation_syntax_parsing`'s `env::remove_var` (see
/// `test_cli_chunk_size_below_min_rejected`).
#[test]
fn test_cli_char_limit_and_batch_limit_zero_rejected() {
    let result: Result<crate::cli::Args, clap::Error> = crate::cli::Args::try_parse_from([
        "ltengine",
        "--char-limit",
        "0",
        "--translation-syntax",
        "default",
    ]);
    assert!(result.is_err(), "char-limit 0 must be rejected");

    let args = crate::cli::Args::try_parse_from([
        "ltengine",
        "--char-limit",
        "1",
        "--translation-syntax",
        "default",
    ])
    .unwrap();
    assert_eq!(args.char_limit, 1);

    let result: Result<crate::cli::Args, clap::Error> = crate::cli::Args::try_parse_from([
        "ltengine",
        "--batch-limit",
        "0",
        "--translation-syntax",
        "default",
    ]);
    assert!(result.is_err(), "batch-limit 0 must be rejected");

    let args = crate::cli::Args::try_parse_from([
        "ltengine",
        "--batch-limit",
        "1",
        "--translation-syntax",
        "default",
    ])
    .unwrap();
    assert_eq!(args.batch_limit, 1);
}

/// `--backend-host ""` would build the base URL `"http://"`, so every
/// request would burn the full retry chain (~15 s at defaults: instant
/// transport failures + 1+2+4+8 s backoff) before a misleading 503 —
/// clap rejects it up front as a startup config error, mirroring the
/// char-limit/batch-limit zero-rejection above.
///
/// `--translation-syntax` is passed explicitly to avoid the env-var
/// read racing `test_cli_translation_syntax_parsing`'s
/// `env::remove_var("LTE_TRANSLATION_SYNTAX")` (house pattern — see
/// `test_cli_char_limit_and_batch_limit_zero_rejected`).
#[test]
fn test_cli_empty_backend_host_rejected() {
    let result: Result<crate::cli::Args, clap::Error> = crate::cli::Args::try_parse_from([
        "ltengine",
        "--backend-host",
        "",
        "--translation-syntax",
        "default",
    ]);
    assert!(
        result.is_err(),
        "an empty backend host must be rejected at parse time"
    );

    // A normal host still parses.
    let args = crate::cli::Args::try_parse_from([
        "ltengine",
        "--backend-host",
        "localhost:11434",
        "--translation-syntax",
        "default",
    ])
    .unwrap();
    assert_eq!(args.backend_host, "localhost:11434");

    // A whitespace-padded host parses, with surrounding whitespace
    // trimmed (a padded value must not survive into URL construction).
    let args = crate::cli::Args::try_parse_from([
        "ltengine",
        "--backend-host",
        " localhost:11434 ",
        "--translation-syntax",
        "default",
    ])
    .unwrap();
    assert_eq!(
        args.backend_host, "localhost:11434",
        "surrounding whitespace in the backend host must be trimmed"
    );
}

/// --retry-attempts is bounded 1..=20 by clap's RangedU64ValueParser:
/// 0 would disable retries entirely (silently degrading the service
/// below its documented retry semantics) and values past 20 buy almost
/// no recovery while feeding the exponential backoff exponent (`2^(n-1)`
/// overflows a 64-bit integer at attempt 64). Both ends are rejected
/// up front, mirroring the other bounded CLI flags.
///
/// `--translation-syntax` is passed explicitly to avoid the env-var
/// read racing `test_cli_translation_syntax_parsing`'s
/// `env::remove_var` (see `test_cli_chunk_size_below_min_rejected`).
#[test]
fn test_cli_retry_attempts_out_of_range_rejected() {
    let result: Result<crate::cli::Args, clap::Error> = crate::cli::Args::try_parse_from([
        "ltengine",
        "--retry-attempts",
        "0",
        "--translation-syntax",
        "default",
    ]);
    assert!(result.is_err(), "retry-attempts 0 must be rejected");

    let result: Result<crate::cli::Args, clap::Error> = crate::cli::Args::try_parse_from([
        "ltengine",
        "--retry-attempts",
        "21",
        "--translation-syntax",
        "default",
    ]);
    assert!(result.is_err(), "retry-attempts 21 must be rejected");

    // Both ends of the accepted range parse cleanly.
    let args = crate::cli::Args::try_parse_from([
        "ltengine",
        "--retry-attempts",
        "1",
        "--translation-syntax",
        "default",
    ])
    .unwrap();
    assert_eq!(args.retry_attempts, 1);

    let args = crate::cli::Args::try_parse_from([
        "ltengine",
        "--retry-attempts",
        "20",
        "--translation-syntax",
        "default",
    ])
    .unwrap();
    assert_eq!(args.retry_attempts, 20);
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
            .app_data(web::Data::new(test_server_config(&test_args())))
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
            .app_data(web::Data::new(test_server_config(&test_args())))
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
            .app_data(web::Data::new(test_server_config(&args)))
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

/// Pins the ordering of the API-key gate vs. domain field-value
/// validation: the gate is a wire-shape step that runs BEFORE `tone`
/// is checked in `run_translation` (step 5 vs. step 7 of the ordered
/// rejection contract in `request.rs`). A payload with an invalid
/// `tone` and no key on a key-protected server must therefore fail at
/// the gate with 403 "Invalid API key", not with 400 "Invalid
/// tone..."; running `tone` validation ahead of the key gate would
/// flip this 403 into a 400.
#[actix_web::test]
async fn test_translate_invalid_tone_without_api_key_gates_to_403() {
    let mut args = test_args();
    args.api_key = "secret-key".to_string();
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
        ProviderConfig::default(),
    ));

    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(test_server_config(&args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    // Invalid `tone` + missing key → the gate fires first → 403.
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(r#"{"q":"Hello","source":"en","target":"es","tone":"loud"}"#)
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 403);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(body["error"], "Invalid API key");
}

/// `--api-key` is enforced on /detect too (it calls the same
/// `check_params` gate as /translate): a missing or wrong request key
/// is rejected with 403; the correct key passes the gate and detection
/// runs normally.
#[actix_web::test]
async fn test_detect_api_key_enforced() {
    let mut args = test_args();
    args.api_key = "secret-key".to_string();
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

    // Missing key → 403.
    let req = actix_test::TestRequest::post()
        .uri("/detect")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            r#"{"q":"This sentence is written in English with several common English words"}"#,
        )
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 403);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(body["error"], "Invalid API key");

    // Wrong key → 403.
    let req = actix_test::TestRequest::post()
        .uri("/detect")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            r#"{"q":"This sentence is written in English with several common English words","api_key":"wrong"}"#,
        )
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 403);

    // Correct key → passes the auth gate; detection succeeds (the
    // response is the whatlang result, not a 403).
    let req = actix_test::TestRequest::post()
        .uri("/detect")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            r#"{"q":"This sentence is written in English with several common English words","api_key":"secret-key"}"#,
        )
        .to_request();
    let resp: Vec<serde_json::Value> = actix_test::call_and_read_body_json(&app, req).await;
    assert_eq!(resp[0]["language"], "en");
}

/// /translate with `--api-key` configured: a payload whose `q` is
/// present but `source` is missing must fail with the 400 SHAPE error
/// ("Invalid request: missing source parameter"), NOT the 403 key
/// error.
///
/// The shared validation gate (`validate_q_params` via `check_params`)
/// checks q presence/blankness and the required scalar params BEFORE
/// the API-key gate, so an unauthenticated caller still gets a
/// diagnostic 400 for a malformed payload on a key-protected
/// deployment. That order is documented, deliberate behavior — the
/// key-enforcement tests above only use WELL-FORMED payloads, so
/// reordering the key gate ahead of shape validation would pass all
/// of them while silently changing the client-visible status of every
/// malformed request. This test pins the order at the wire level.
#[actix_web::test]
async fn test_translate_missing_source_shape_400_precedes_api_key_403() {
    let mut args = test_args();
    args.api_key = "secret-key".to_string();
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
        ProviderConfig::default(),
    ));

    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(test_server_config(&args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    // q present, source missing, no api_key field in the body: the
    // required-params shape check must fire before the key gate.
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(r#"{"q":"Hello","target":"es"}"#)
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(
        resp.status(),
        400,
        "a missing source must fail the shape check (400) before the API-key gate (403)"
    );
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(body["error"], "Invalid request: missing source parameter");
}

/// Batch variant of the order pin above: a JSON-array `q` (one valid
/// item) with `source` missing must fail with the SAME 400 shape error
/// before the 403 key gate. The array form walks the identical
/// `validate_q_params` gate as the scalar form (q present → not blank
/// → required params → key), so a reordered key gate would flip
/// malformed batch requests to 403 too.
#[actix_web::test]
async fn test_translate_batch_missing_source_shape_400_precedes_api_key_403() {
    let mut args = test_args();
    args.api_key = "secret-key".to_string();
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
        ProviderConfig::default(),
    ));

    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(test_server_config(&args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    // q is a one-item JSON array (present, not blank), source missing,
    // no api_key field: the required-params check must fire first.
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(r#"{"q":["Hello"],"target":"es"}"#)
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(
        resp.status(),
        400,
        "a batch q with a missing source must fail the shape check (400) before the API-key gate (403)"
    );
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(body["error"], "Invalid request: missing source parameter");
}

/// /detect with `--api-key` configured: a body with NO `q` at all must
/// fail with the 400 "Invalid request: missing q parameter" — NOT the
/// 403 key error. /detect's gate (`check_detect_params`) passes an
/// EMPTY required-params list (the detect wire shape carries no
/// source/target), but the q-presence check is the gate's FIRST check
/// — the same shared gate /translate uses — so the shape error still
/// precedes the key gate here. Pins the documented order on the second
/// endpoint sharing `validate_q_params`.
#[actix_web::test]
async fn test_detect_missing_q_shape_400_precedes_api_key_403() {
    let mut args = test_args();
    args.api_key = "secret-key".to_string();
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

    // Empty JSON body: q entirely absent, no api_key field either.
    let req = actix_test::TestRequest::post()
        .uri("/detect")
        .insert_header(("Content-Type", "application/json"))
        .set_payload("{}")
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(
        resp.status(),
        400,
        "a missing q must fail the shape check (400) before the API-key gate (403)"
    );
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(body["error"], "Invalid request: missing q parameter");
}

/// The /detect wire shape (DetectRequest) reads only `q` + `api_key`:
/// a JSON body carrying translation-only fields (`source`, `target`,
/// `format`, `tone`, `syntax`, `inst_trans_*`, `alternatives`, ...) must
/// parse and detect exactly as when /detect funneled through the full
/// `TranslateRequest` (unknown fields are ignored by serde, and the
/// extractors never bind fields that are not declared) — a client that
/// posts the same body to /translate and /detect gets identical
/// detection behavior from /detect.
#[actix_web::test]
async fn test_detect_ignores_translate_only_fields_in_json_body() {
    let args = Arc::new(test_args());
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
        .set_payload(
            r#"{"q":"This sentence is written in English with several common English words","source":"auto","target":"zh","format":"text","tone":"neutral","syntax":"default","inst_trans_hard":"line","inst_trans_soft":"line","inst_trans_genre":"genre","alternatives":2}"#,
        )
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(body[0]["language"], "en");
}

/// The shared content-type dispatch is exercised on /detect via
/// application/x-www-form-urlencoded (the /translate form tests above
/// only pin the shared path on /translate): the body's `q` field is
/// URL-decoded (`%20` → space) into a single-text detection request,
/// and the response shape is the `{language, confidence}` array the
/// JSON /detect tests assert. The query text is the same long English
/// sentence the JSON /detect tests use (NOT a short one like "Hello
/// world" — whatlang is weak on short texts and classifies that one as
/// Dutch, which would make the `language` assertion pin the detector
/// instead of the wire path).
#[actix_web::test]
async fn test_detect_form_urlencoded_q() {
    let args = Arc::new(test_args());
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
        .insert_header(("Content-Type", "application/x-www-form-urlencoded"))
        .set_payload(
            "q=This%20sentence%20is%20written%20in%20English%20with%20several%20common%20English%20words",
        )
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(body.as_array().map(Vec::len), Some(1));
    assert_eq!(body[0]["language"], "en");
    assert!(body[0]["confidence"].is_number());
}

/// Multipart /detect: a multipart body carrying a `q` part parses
/// through `MPDetectRequest` (single-string `q`, no batch arrays on the
/// multipart path) and detects normally — the response shape is the
/// same `{language, confidence}` array.
#[actix_web::test]
async fn test_detect_multipart_q() {
    let args = Arc::new(test_args());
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

    let body = "--b\r\n".to_string()
        + "Content-Disposition: form-data; name=\"q\"\r\n\r\nThis sentence is written in English with several common English words\r\n--b--\r\n";
    let req = actix_test::TestRequest::post()
        .uri("/detect")
        .insert_header(("Content-Type", "multipart/form-data; boundary=b"))
        .set_payload(body)
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let resp_body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(resp_body.as_array().map(Vec::len), Some(1));
    assert_eq!(resp_body[0]["language"], "en");
    assert!(resp_body[0]["confidence"].is_number());
}

/// Content-type matching is case-insensitive per RFC 9110 §8.3:
/// `Application/JSON` (uppercase media type) dispatches through the
/// same JSON path as the lowercase `application/json` the wire-shape
/// tests above pin — 200 + the echo provider's `translatedText`
/// (before the fix this header was rejected 400 "Unsupported
/// content-type").
#[actix_web::test]
async fn test_translate_json_content_type_uppercase_accepted() {
    let args = Arc::new(test_args());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(test_server_config(&args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "Application/JSON"))
        .set_payload(r#"{"q":"Hello","source":"en","target":"es"}"#)
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(body["translatedText"], "TranslatedText");
}

/// Uppercase media type WITH parameters (`APPLICATION/JSON;
/// charset=utf-8`) still dispatches through the JSON path — the
/// one-shot lowercase normalization must keep the media-type prefix
/// match working past the `;` boundary (parameters survive lowercasing
/// intact).
#[actix_web::test]
async fn test_translate_json_content_type_uppercase_with_charset_accepted() {
    let args = Arc::new(test_args());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(test_server_config(&args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "APPLICATION/JSON; charset=utf-8"))
        .set_payload(r#"{"q":"Hello","source":"en","target":"es"}"#)
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(body["translatedText"], "TranslatedText");
}

/// Mixed-case `Application/X-WWW-Form-Urlencoded` dispatches through
/// the form path (the lowercase mirror of
/// `test_translate_form_urlencoded_syntax` without the syntax
/// assertions): the URL-encoded body is parsed and translated.
#[actix_web::test]
async fn test_translate_form_urlencoded_content_type_mixed_case_accepted() {
    let args = Arc::new(test_args());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(test_server_config(&args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "Application/X-WWW-Form-Urlencoded"))
        .set_payload("q=Hello&source=en&target=es")
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(body["translatedText"], "TranslatedText");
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
    let config = test_server_config(&args);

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
        &config,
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
        &config,
        &[("source", &all_blank.source), ("target", &all_blank.target)],
    )
    .unwrap_err();
    assert_eq!(err.status, 400);
    assert_eq!(err.error, "Invalid request: q parameter is empty");
}

/// A JSON body above actix-web's 2 MiB `JsonConfig` limit (this test app
/// registers no custom `JsonConfig`, so the crate default applies; the
/// production server registers the same 2 MiB cap explicitly in `app.rs`)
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
            .app_data(web::Data::new(test_server_config(&args)))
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

/// Affirmative env-binding coverage: every CLI flag has a clap
/// `env = "LTE_..."` binding (cli.rs), but no test ever asserted an
/// env var actually flows into the parsed `Args` — the suite only
/// exercised flag-based parsing. This pins the binding in both
/// directions with `LTE_BACKEND_API_KEY` (default "") and
/// `LTE_MODEL_RECHECK_INTERVAL` (default 30).
///
/// Env-mutation safety (Edition 2024: `set_var`/`remove_var` are
/// unsafe): `test_cli_default_values_match_provider_config_default`
/// (tests/app.rs) touches `LTE_MODEL_RECHECK_INTERVAL` — it removes
/// the binding and asserts `model_recheck_interval` on a
/// defaults-only parse — so this test's `set_var` of "42" could land
/// in that reader's `remove_var → Args::try_parse_from` window and
/// make its drift assertion fail with a misleading `42 != 30`. The
/// two tests are therefore serialized behind `ENV_LOCK`
/// (tests/support.rs): each holds the lock across its FULL
/// mutate → parse → assert → cleanup window, so a writer-side
/// `set_var` landing in the reader's window is impossible. Same
/// house pattern as `test_cli_translation_syntax_parsing`
/// (tests/prompt.rs); unlike that test we REMOVE the vars at the end
/// of the happy path so a developer shell exporting either one keeps
/// working after the suite runs.
#[test]
fn test_cli_env_vars_flow_into_parsed_args() {
    // Serialized against the drift guard
    // (test_cli_default_values_match_provider_config_default,
    // tests/app.rs) via ENV_LOCK; the guard lives until end-of-
    // function, covering set_var → both parses/asserts → the cleanup
    // remove_vars below.
    let _env_lock = ENV_LOCK.lock().unwrap();

    unsafe {
        // Safe: the unsafe env mutation is sound because ENV_LOCK
        // (acquired above) serializes this test with the only other
        // test that asserts env-affected fields from a parse — the
        // drift guard
        // test_cli_default_values_match_provider_config_default in
        // tests/app.rs — so no concurrent test can interleave its
        // remove_var → try_parse_from window with these set_vars.
        std::env::set_var("LTE_BACKEND_API_KEY", "env-backend-key");
        std::env::set_var("LTE_MODEL_RECHECK_INTERVAL", "42");
    }

    // Env values land in the parsed fields when the flags are absent
    // (clap's documented fallback: env is consulted only when the arg
    // is absent from the command line).
    let args = crate::cli::Args::try_parse_from(["ltengine"]).unwrap();
    assert_eq!(
        args.backend_api_key, "env-backend-key",
        "LTE_BACKEND_API_KEY must flow into Args.backend_api_key"
    );
    assert_eq!(
        args.model_recheck_interval, 42,
        "LTE_MODEL_RECHECK_INTERVAL must flow into Args.model_recheck_interval"
    );

    // CLI-over-env precedence: with the env var set, an explicit flag
    // still wins (clap semantics: the command line beats env).
    let args =
        crate::cli::Args::try_parse_from(["ltengine", "--model-recheck-interval", "99"]).unwrap();
    assert_eq!(
        args.model_recheck_interval, 99,
        "the command line must beat LTE_MODEL_RECHECK_INTERVAL"
    );

    // Restore the environment at the end of the happy path (a mid-test
    // assertion failure leaking the vars is acceptable; the happy
    // path must not leave them behind).
    unsafe {
        std::env::remove_var("LTE_BACKEND_API_KEY");
        std::env::remove_var("LTE_MODEL_RECHECK_INTERVAL");
    }
}

// =====================================================================
// Multipart wire path: single-string `q` semantics and the server-
// registered body-size cap.
// =====================================================================

/// `MPTranslateRequest::into_translate_request` (the multipart wire
/// path): the multipart path is structurally SINGLE-string — `q`
/// becomes `QueryText::Single`, so the JSON-only batch shape can never
/// arise from form fields (form/multipart cannot express arrays), and
/// unset optionals stay `None`.
#[test]
fn test_multipart_request_into_translate_request_produces_single_q() {
    use actix_multipart::form::text::Text as MPText;
    let mp = crate::request::MPTranslateRequest {
        q: Some(MPText("Hello world".to_string())),
        source: Some(MPText("en".to_string())),
        target: Some(MPText("es".to_string())),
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
    let req = mp.into_translate_request();
    assert_eq!(
        req.q,
        Some(QueryText::Single("Hello world".to_string())),
        "multipart q must deserialize as Single, never Batch"
    );
    assert_eq!(req.source.as_deref(), Some("en"));
    assert_eq!(req.target.as_deref(), Some("es"));

    // Unset optionals stay None.
    let mp = crate::request::MPTranslateRequest {
        q: Some(MPText("Hello".to_string())),
        source: None,
        target: None,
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
    let req = mp.into_translate_request();
    assert_eq!(req.q, Some(QueryText::Single("Hello".to_string())));
    assert!(req.source.is_none());
    assert!(req.target.is_none());
    assert!(req.format.is_none());
    assert!(req.alternatives.is_none());
}

/// Build a well-formed `multipart/form-data` body (boundary `b`) with
/// a `q` field of the given fill, an optional unknown `pad` field
/// (ignored by the extractor after counting against the total limit),
/// and `source`/`target` fields. Every field is separated by its own
/// boundary line (RFC 7578).
fn multipart_body(q_fill: &str, pad_fill: Option<&str>) -> String {
    let mut body = String::new();
    body.push_str("--b\r\nContent-Disposition: form-data; name=\"q\"\r\n\r\n");
    body.push_str(q_fill);
    body.push_str("\r\n--b\r\n");
    if let Some(pad) = pad_fill {
        body.push_str("Content-Disposition: form-data; name=\"pad\"\r\n\r\n");
        body.push_str(pad);
        body.push_str("\r\n--b\r\n");
    }
    body.push_str("Content-Disposition: form-data; name=\"source\"\r\n\r\nen\r\n--b\r\n");
    body.push_str("Content-Disposition: form-data; name=\"target\"\r\n\r\nes\r\n--b--\r\n");
    body
}

/// A multipart body OVER the server-registered total limit (2 MiB,
/// `MultipartFormConfig::default().total_limit(2 * 1024 * 1024)` in
/// app.rs — overriding actix-multipart's 50 MiB library default) is
/// rejected by the extractor before application code runs.
///
/// The body is shaped so that the rejection is attributable to
/// `total_limit` specifically: the `q` field (~1.9 MiB) stays UNDER
/// actix-multipart's 2 MiB per-field `memory_limit`, and an unknown
/// `pad` field (ignored by the extractor after counting against the
/// total limit) pushes the body total over 2 MiB.
///
/// The observed status is **400** (the extractor's `PayloadError` flows
/// through `From<actix_web::Error> for ErrorResponse`, which answers
/// with the generic "Invalid request payload" body — "Payload error" is
/// actix-multipart's server-side `Display` text, never sent to the
/// client) — this test pins the ACTUAL behavior so a library change or
/// a switch to a custom error handler cannot silently change the
/// client-visible status without tripping it here.
///
/// Gated out of MIRI: building + transmitting + parsing a ~2 MiB
/// multipart payload under the MIRI interpreter (100–1000× slower than
/// native) takes an unreasonably long time (same precedent as
/// `test_translate_oversized_json_payload_maps_to_generic_error`). The
/// behavior being pinned (400 + extractor rejection at the registered
/// total cap) has no native-speed dependency, so the gate is about
/// runtime cost, not flakiness.
#[cfg(not(miri))]
#[actix_web::test]
async fn test_translate_multipart_oversized_body_rejected_by_extracted_limit() {
    let args = Arc::new(test_args());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(CapturingProvider::new()),
        ProviderConfig::default(),
    ));

    // The cap exactly as registered in app.rs.
    let app = actix_test::init_service(
        App::new()
            .app_data(
                actix_multipart::form::MultipartFormConfig::default().total_limit(2 * 1024 * 1024),
            )
            .app_data(web::Data::new(test_server_config(&args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    // ~2.15 MiB total body (well over the 2 MiB total cap) while no
    // single field exceeds the 2 MiB memory limit.
    let body = multipart_body(&"x".repeat(2_000_000), Some(&"y".repeat(150_000)));
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "multipart/form-data; boundary=b"))
        .set_payload(body)
        .to_request();
    let resp = actix_test::call_service(&app, req).await;

    assert_eq!(
        resp.status(),
        400,
        "oversized multipart body must be rejected by the extractor \
         (its PayloadError maps through ErrorResponse to \
         400 'Invalid request payload')"
    );
}

/// Control for the oversized-body test above: the SAME body against an
/// app with NO server-registered cap. actix-multipart's library
/// defaults apply then (total 50 MiB, per-field memory 2 MiB): the `q`
/// field fits in memory and the body total fits under 50 MiB, so the
/// body parses and translates successfully — proof that the rejection
/// in the other test is the registered total cap doing its work, not
/// the payload itself.
///
/// Gated out of MIRI for the same runtime-cost reason as the
/// oversized-body test above (~2 MiB body under the interpreter).
#[cfg(not(miri))]
#[actix_web::test]
async fn test_translate_multipart_under_library_default_limit_succeeds() {
    let mut args = test_args();
    // Raise the char limit so the oversized q passes application-level
    // validation (the point here is the extractor, not --char-limit).
    args.char_limit = 4 * 1024 * 1024;
    let args = Arc::new(args); // the handler extracts `Data<Arc<ServerConfig>>` (test_server_config maps this Args into it)
    let provider = Arc::new(CapturingProvider::new());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig::default(),
    ));

    // No MultipartFormConfig registered → the library defaults
    // (total 50 MiB, per-field memory 2 MiB) apply.
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(test_server_config(&args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    // The SAME body as in the oversized-body test above (~2.15 MiB
    // total, largest field ~1.9 MiB < the 2 MiB memory limit).
    let body = multipart_body(&"x".repeat(2_000_000), Some(&"y".repeat(150_000)));
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "multipart/form-data; boundary=b"))
        .set_payload(body)
        .to_request();
    let resp = actix_test::call_service(&app, req).await;

    assert_eq!(
        resp.status(),
        200,
        "under the library defaults the body must parse"
    );
    let resp: serde_json::Value = actix_test::read_body_json(resp).await;
    // Every chunk translates to the provider's fixed output, so the
    // joined answer carries it (the exact join shape is not the point
    // — the body was parsed and translated end-to-end, not rejected).
    assert!(
        resp["translatedText"]
            .as_str()
            .unwrap_or("")
            .contains("翻译结果"),
        "translatedText must carry the provider's output, got: {}",
        resp["translatedText"]
    );

    // Backend calls actually happened (the ~1.9 MiB q was chunked and
    // translated end-to-end — the body was parsed, not rejected).
    assert!(!provider.prompt_history.lock().unwrap().is_empty());
}
