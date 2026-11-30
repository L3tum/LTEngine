//! /translate pipeline behavior: chunking, instTrans constraints, thinking
//! blocks, error mapping, same-language handling.

use super::support::*;
use crate::backend::{ProviderConfig, ProviderManager};
use crate::prompt::{PromptBuilder, TranslationSyntax};
use crate::translate::translate;
use actix_web::test as actix_test;
use actix_web::{App, http::StatusCode, web};
use std::sync::Arc;

/// Test that enable_cleanup_reporting=true includes cleanup stats in the response.
/// Also verifies that the cleanup itself ran correctly (removed 1 char, replaced 1).
#[actix_web::test]
async fn test_cleanup_reporting_enabled_shows_stats() {
    let args = Arc::new(test_args());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(PollutedProvider),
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
            r#"{"q":"Hello world","source":"en","target":"es","enable_cleanup_reporting":true}"#,
        )
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;

    // Cleanup removes the zero-width space and replaces the soft hyphen
    // Original: "Hello" + ZWSP + "wo" + soft-hyphen + "rld" -> "Hellowo-rld"
    assert_eq!(resp["translatedText"], "Hellowo-rld");
    assert!(resp["reports"].is_object());
    assert_eq!(resp["reports"]["cleanup"]["removed"], 1);
    assert_eq!(resp["reports"]["cleanup"]["replaced"], 1);
}

/// Test that enable_cleanup_reporting=false or omitting it results in no reports key.
#[actix_web::test]
async fn test_cleanup_reporting_disabled_no_reports() {
    let args = Arc::new(test_args());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(PollutedProvider),
        ProviderConfig::default(),
    ));

    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(args))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    // With explicit false
    let req_false = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            r#"{"q":"Hello world","source":"en","target":"es","enable_cleanup_reporting":false}"#,
        )
        .to_request();
    let resp_false: serde_json::Value = actix_test::call_and_read_body_json(&app, req_false).await;
    assert_eq!(resp_false["translatedText"], "Hellowo-rld"); // cleanup still runs, just no stats
    assert!(resp_false.get("reports").is_none());

    // Without the field at all
    let req_omitted = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(r#"{"q":"Hello world","source":"en","target":"es"}"#)
        .to_request();
    let resp_omitted: serde_json::Value =
        actix_test::call_and_read_body_json(&app, req_omitted).await;
    assert_eq!(resp_omitted["translatedText"], "Hellowo-rld");
    assert!(resp_omitted.get("reports").is_none());
}

/// `--disable-cleanup` (server-level flag): the LLM output is returned
/// verbatim — invisible Unicode is neither removed nor replaced, and the
/// cleanup stats report zeros (the flag had no pipeline coverage before;
/// only the cleanup-ON path was tested).
#[actix_web::test]
async fn test_translate_disable_cleanup_returns_raw_llm_output() {
    let mut args = test_args();
    args.disable_cleanup = true;
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(PollutedProvider),
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            r#"{"q":"Hello world","source":"en","target":"es","enable_cleanup_reporting":true}"#,
        )
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;

    // With cleanup ON the same reply would be "Hellowo-rld" (zero-width
    // space removed, soft hyphen replaced); the flag skips cleanup
    // entirely, so the invisible characters survive verbatim.
    assert_eq!(resp["translatedText"], "Hello\u{200B}wo\u{00AD}rld");
    assert_eq!(resp["reports"]["cleanup"]["removed"], 0);
    assert_eq!(resp["reports"]["cleanup"]["replaced"], 0);
}

/// Multipart `enable_cleanup_reporting` (the stringly-typed form field
/// the frontend sends) flows through `str_to_bool` into the response
/// `reports` key — "true" includes the stats, "false" omits them (the
/// multipart bool fields had no coverage before).
#[actix_web::test]
async fn test_translate_multipart_enable_cleanup_reporting() {
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(PollutedProvider),
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(test_args())))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    let boundary = "X-32423-test-boundary";
    let multipart_body = |flag: &str| -> String {
        format!(
            "--{boundary}\r\n\
             Content-Disposition: form-data; name=\"q\"\r\n\r\n\
             Hello world\r\n\
             --{boundary}\r\n\
             Content-Disposition: form-data; name=\"source\"\r\n\r\n\
             en\r\n\
             --{boundary}\r\n\
             Content-Disposition: form-data; name=\"target\"\r\n\r\n\
             es\r\n\
             --{boundary}\r\n\
             Content-Disposition: form-data; name=\"enable_cleanup_reporting\"\r\n\r\n\
             {flag}\r\n\
             --{boundary}--\r\n"
        )
    };

    for (flag, reports_expected) in [("true", true), ("false", false)] {
        let req = actix_test::TestRequest::post()
            .uri("/translate")
            .insert_header((
                "Content-Type",
                format!("multipart/form-data; boundary={boundary}"),
            ))
            .set_payload(multipart_body(flag))
            .to_request();
        let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
        assert_eq!(resp["translatedText"], "Hellowo-rld");
        if reports_expected {
            assert!(resp["reports"].is_object());
            assert_eq!(resp["reports"]["cleanup"]["removed"], 1);
            assert_eq!(resp["reports"]["cleanup"]["replaced"], 1);
        } else {
            assert!(resp.get("reports").is_none());
        }
    }
}

/// Test that a long text exceeding chunk_size is chunked and translated in parallel.
#[actix_web::test]
async fn test_chunked_translation() {
    let mut args = test_args();
    args.chunk_size = 50; // small limit to force chunking
    let provider = CallCountProvider::new();
    let call_count = provider.call_count.clone();
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(provider),
        ProviderConfig::default(),
    ));

    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    // Send a long text (120 chars, will be chunked into 3+ pieces)
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(format!(
            r#"{{"q":"{}","source":"en","target":"es"}}"#,
            "a".repeat(120)
        ))
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;

    // The translated text should be the concatenation of chunks (lowercased to match source casing)
    let translated = resp["translatedText"].as_str().unwrap();
    // Each chunk is translated to "Translated chunk N" but source is all lowercase, so the translation gets lowercased
    assert!(
        translated.contains("translated chunk"),
        "Should contain translations of all chunks, but got {:?}",
        translated
    );

    // Call count should be > 1 (chunked translation)
    let total_calls = *call_count.lock().unwrap();
    assert!(
        total_calls >= 2,
        "Should have been called multiple times for chunks, but was called {} time(s)",
        total_calls
    );
}

/// Test chunked translation with auto-detection.
#[actix_web::test]
async fn test_chunked_translation_auto_detect() {
    let mut args = test_args();
    args.chunk_size = 30;
    let provider = CallCountProvider::new();
    let call_count = provider.call_count.clone();
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(provider),
        ProviderConfig::default(),
    ));

    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(format!(
            r#"{{"q":"{}","source":"auto","target":"es"}}"#,
            "This is a long sentence that exceeds the limit. This is another sentence."
        ))
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;

    let translated = resp["translatedText"].as_str().unwrap();
    assert!(!translated.is_empty());
    let total_calls = *call_count.lock().unwrap();
    assert!(total_calls >= 2, "Should have chunked the long text");
}

/// Test that chunking respects paragraph boundaries.
#[actix_web::test]
async fn test_chunked_translation_paragraphs() {
    let mut args = test_args();
    args.chunk_size = 40;
    let provider = CallCountProvider::new();
    let call_count = provider.call_count.clone();
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(provider),
        ProviderConfig::default(),
    ));

    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            r#"{"q":"First paragraph with some content.\n\nSecond paragraph with more content that should be separated.","source":"en","target":"es"}"#,
        )
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;

    let translated = resp["translatedText"].as_str().unwrap();
    assert!(
        translated.contains("Translated chunk"),
        "Should contain translated chunks"
    );
    let total_calls = *call_count.lock().unwrap();
    assert_eq!(
        total_calls, 3,
        "Should have 3 chunks (1st para, 2nd para split into 2 by fixed-size)"
    );
}

// NOTE: the think tags below are written with \u{3c}/\u{3e} escapes so the
// source stays plain text (open = "think" in angle brackets, close = its closing form).

/// End-to-end over the wire: `inst_trans_*` fields ride the request as
/// first-class fields, the server assembles the scaffold, and the backend
/// receives the raw text inside it. Also covers the validation rejections:
/// inst_trans fields without index-translate syntax, and batch `q`.
#[actix_web::test]
async fn test_translate_inst_trans_wire_fields_e2e() {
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
            serde_json::json!({
                "q": "hello world!",
                "source": "en",
                "target": "zh-Hans",
                "syntax": "index-translate",
                "inst_trans_hard": "保持简短\n使用敬语",
                "inst_trans_soft": "正式语气",
                "inst_trans_genre": "小说"
            })
            .to_string(),
        )
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
    // The trailing '!' is mirrored onto the backend response by
    // improve_formatting (source ends with '!').
    assert_eq!(resp["translatedText"], "翻译结果!");

    let user = provider
        .last_prompt
        .lock()
        .unwrap()
        .as_ref()
        .expect("backend must be called")
        .user
        .clone();
    // The raw text sits inside the server-assembled scaffold.
    assert!(
        user.contains("【源文】\nhello world!"),
        "scaffold must embed the raw text: {user}"
    );
    assert!(
        user.contains("1. 【硬性要求】保持简短"),
        "hard line 1 missing: {user}"
    );
    assert!(
        user.contains("2. 【硬性要求】使用敬语"),
        "hard line 2 missing: {user}"
    );
    assert!(
        user.contains("3. 【注意】正式语气"),
        "soft line 1 missing: {user}"
    );
    // Upstream canonical shape: when constraints are present the
    // scaffold is sent ALONE — its subject line is the instruction;
    // the generic line is never stacked on top of it.
    assert!(
        user.starts_with("请将以下英语小说翻译成中文，并且严格遵循所有约束要求。"),
        "scaffold alone (no stacked generic line): {user}"
    );
    assert!(
        !user.contains("直接输出翻译结果，不要进行任何解释"),
        "generic instruction line must not accompany the scaffold: {user}"
    );

    // inst_trans_* fields require index-translate syntax.
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            serde_json::json!({
                "q": "hello",
                "source": "en",
                "target": "zh-Hans",
                "syntax": "default",
                "inst_trans_hard": "保持简短"
            })
            .to_string(),
        )
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 400);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(
        body["error"],
        "inst_trans_* fields require syntax=index-translate"
    );

    // inst_trans_* fields are not supported with batch q.
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            serde_json::json!({
                "q": ["hello", "world"],
                "source": "en",
                "target": "zh-Hans",
                "syntax": "index-translate",
                "inst_trans_hard": "保持简短"
            })
            .to_string(),
        )
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 400);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(
        body["error"],
        "inst_trans constraints are not supported with batch q"
    );
}

/// An instTrans request whose server-assembled prompt exceeds
/// `--chunk-size` must be rejected with 400 before any backend call. The
/// check must measure the assembled prompt (scaffold + text), not just
/// the raw text: the en → zh scaffold overhead is ~71 characters with one
/// hard constraint (the scaffold is sent alone), so a raw text that fits
/// comfortably in 256 characters can still push the assembled prompt
/// over the limit.
#[actix_web::test]
async fn test_translate_inst_trans_prompt_exceeds_chunk_size() {
    let mut args = test_args();
    args.chunk_size = 256; // the minimum legal value (clap enforces >= 256)

    let provider = Arc::new(CapturingProvider::new());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    // Raw text fits in 256 chars on its own; scaffold overhead pushes the
    // assembled prompt past the limit.
    let mut q = "This is an English sentence long enough that, combined with the assembled Chinese instruction scaffold overhead, the total prompt exceeds the configured chunk size limit.".to_string();
    while q.chars().count() < 200 {
        q.push('.');
    }
    assert!(q.chars().count() < 256, "test premise: the raw text fits");

    // Verify the premise against the same builder config the handler
    // uses for source="en", target="zh", one hard constraint.
    use crate::prompt::{InstTransConstraints, PromptBuilder, TranslationSyntax};
    let mut pb = PromptBuilder::new();
    pb.set_syntax(TranslationSyntax::IndexTranslate);
    pb.set_source_language("English");
    pb.set_source_language_zh("英语");
    pb.set_target_language("Chinese");
    pb.set_target_language_zh("中文");
    pb.set_inst_trans(Some(InstTransConstraints {
        hard: vec!["保持简短".to_string()],
        soft: vec![],
        genre: "文本".to_string(),
    }));
    let assembled_len = pb.build(&q).user.chars().count();
    assert!(
        assembled_len > 256,
        "test premise: assembled prompt exceeds the chunk size ({assembled_len})"
    );

    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            serde_json::json!({
                "q": q,
                "source": "en",
                "target": "zh",
                "syntax": "index-translate",
                "inst_trans_hard": "保持简短"
            })
            .to_string(),
        )
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 400);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert!(
        body["error"]
            .as_str()
            .unwrap_or_default()
            .contains("exceeds the chunk size"),
        "unexpected error: {body}"
    );
    // Rejected before any backend call.
    assert!(
        provider.last_prompt.lock().unwrap().is_none(),
        "backend must not be called for an oversized instTrans prompt"
    );
}

/// An instTrans request whose assembled prompt exceeds `--char-limit`
/// (while the raw text fits, and the chunk-size check passes) must be
/// rejected with 400 before any backend call — the limit applies to the
/// assembled prompt, not just `q`.
#[actix_web::test]
async fn test_translate_inst_trans_prompt_exceeds_char_limit() {
    use crate::prompt::{InstTransConstraints, PromptBuilder, TranslationSyntax};

    let q = "This is an English sentence long enough that, combined with the assembled Chinese instruction scaffold overhead, the total prompt exceeds the configured character limit.";

    // Mirror the /translate handler's builder configuration for
    // source="en", target="zh", one hard constraint (default genre), and
    // derive the limit from the ACTUAL assembled length so the test
    // survives prompt-format changes.
    let mut pb = PromptBuilder::new();
    pb.set_syntax(TranslationSyntax::IndexTranslate);
    pb.set_source_language("English");
    pb.set_source_language_zh("英语");
    pb.set_target_language("Chinese");
    pb.set_target_language_zh("中文");
    pb.set_inst_trans(Some(InstTransConstraints {
        hard: vec!["保持简短".to_string()],
        soft: vec![],
        genre: "文本".to_string(),
    }));
    let assembled_len = pb.build(q).user.chars().count();

    let mut args = test_args();
    args.char_limit = assembled_len - 1; // raw text fits; assembled does not
    // chunk_size stays at its default 5000 so the chunk-size branch does
    // not fire first.

    let provider = Arc::new(CapturingProvider::new());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            serde_json::json!({
                "q": q,
                "source": "en",
                "target": "zh",
                "syntax": "index-translate",
                "inst_trans_hard": "保持简短"
            })
            .to_string(),
        )
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 400);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert!(
        body["error"]
            .as_str()
            .unwrap_or_default()
            .contains("exceeds the server's character limit"),
        "unexpected error: {body}"
    );
    assert!(
        provider.last_prompt.lock().unwrap().is_none(),
        "backend must not be called for an oversized instTrans prompt"
    );
}

/// Assembled-prompt length exactly at the limit is accepted (the checks
/// reject only strictly greater lengths) — mirroring the inclusive
/// semantics of the raw-text limits.
#[actix_web::test]
async fn test_translate_inst_trans_prompt_at_limit_accepted() {
    use crate::prompt::InstTransConstraints;

    // Mirror the /translate handler's builder configuration for
    // source="en", target="zh", one hard constraint (default genre).
    let mut pb = PromptBuilder::new();
    pb.set_syntax(TranslationSyntax::IndexTranslate);
    pb.set_source_language("English");
    pb.set_source_language_zh("英语");
    pb.set_target_language("Chinese");
    pb.set_target_language_zh("中文");
    pb.set_inst_trans(Some(InstTransConstraints {
        hard: vec!["保持简短".to_string()],
        soft: vec![],
        genre: "文本".to_string(),
    }));
    let mut q = "This is an English sentence long enough that, combined with the assembled Chinese instruction scaffold overhead, the total prompt exceeds the configured chunk size limit.".to_string();
    while q.chars().count() < 200 {
        q.push('.');
    }
    let assembled_len = pb.build(&q).user.chars().count();
    // With this text the assembled prompt lands inside clap's legal range
    // for --chunk-size (>= 256).
    assert!(assembled_len >= 256, "test premise: {assembled_len}");

    let mut args = test_args();
    args.chunk_size = assembled_len; // exactly at the limit → accepted
    args.char_limit = assembled_len;

    let provider = Arc::new(CapturingProvider::new());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            serde_json::json!({
                "q": q,
                "source": "en",
                "target": "zh",
                "syntax": "index-translate",
                "inst_trans_hard": "保持简短"
            })
            .to_string(),
        )
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
    // improve_formatting appends the source's trailing `.` to the
    // translation (the source sentence ends with one).
    assert_eq!(resp["translatedText"], "翻译结果.");
    assert!(
        provider.last_prompt.lock().unwrap().is_some(),
        "backend must be called when the assembled prompt exactly fits"
    );
}

/// A constraint field that will reach the scaffold and is longer than
/// `--chunk-size` can never produce a prompt that fits (the assembled
/// scaffold embeds the field text verbatim), so
/// `check_inst_trans_prompt_fits` rejects the request with 400 — without
/// a backend call.
#[actix_web::test]
async fn test_translate_inst_trans_field_longer_than_chunk_size_rejected() {
    let mut args = test_args();
    args.chunk_size = 256; // the minimum legal value (clap enforces >= 256)

    let provider = Arc::new(CapturingProvider::new());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    // 300 chars > chunk_size (256); the raw q fits comfortably.
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            serde_json::json!({
                "q": "hello",
                "source": "en",
                "target": "zh",
                "syntax": "index-translate",
                "inst_trans_hard": "a".repeat(300)
            })
            .to_string(),
        )
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 400);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    let error = body["error"].as_str().unwrap_or_default();
    assert!(
        error.contains("constraint line") && error.contains("can never produce a prompt that fits"),
        "unexpected error: {body}"
    );
    // Rejected at the parse boundary (early reject: the scaffold embeds
    // each line verbatim, so a line not shorter than the chunk size can
    // never produce a prompt that fits), before any backend call.
    assert!(
        provider.last_prompt.lock().unwrap().is_none(),
        "backend must not be called for an oversized constraint field"
    );
}

/// The same early rejection covers `inst_trans_genre`: the genre is
/// embedded in the scaffold's subject line, so a content-bearing genre
/// longer than the chunk size can never produce a prompt that fits either.
#[actix_web::test]
async fn test_translate_inst_trans_genre_longer_than_chunk_size_rejected() {
    let mut args = test_args();
    args.chunk_size = 256;

    let provider = Arc::new(CapturingProvider::new());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            serde_json::json!({
                "q": "hello",
                "source": "en",
                "target": "zh",
                "syntax": "index-translate",
                "inst_trans_hard": "保持简短",
                "inst_trans_genre": "a".repeat(300)
            })
            .to_string(),
        )
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 400);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    let error = body["error"].as_str().unwrap_or_default();
    assert!(
        error.contains("constraint line") && error.contains("can never produce a prompt that fits"),
        "unexpected error: {body}"
    );
    assert!(
        provider.last_prompt.lock().unwrap().is_none(),
        "backend must not be called for an oversized genre field"
    );
}

/// A whitespace-only constraint field longer than the chunk size is a
/// no-op (no scaffold is triggered — a blank hard/soft line set is
/// dropped, and a genre alone does not scaffold), so the assembled prompt
/// never contains it and the request proceeds as a plain index-translate
/// translation.
#[actix_web::test]
async fn test_translate_inst_trans_blank_field_longer_than_chunk_size_accepted() {
    let mut args = test_args();
    args.chunk_size = 256;

    let provider = Arc::new(CapturingProvider::new());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    // 300 chars of whitespace > chunk_size, but nothing reaches the
    // scaffold, so there is nothing to reject.
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            serde_json::json!({
                "q": "hello",
                "source": "en",
                "target": "zh",
                "syntax": "index-translate",
                "inst_trans_hard": " ".repeat(300)
            })
            .to_string(),
        )
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
    assert_eq!(resp["translatedText"], "翻译结果");
    assert!(
        provider.last_prompt.lock().unwrap().is_some(),
        "backend must be called: a blank constraint field triggers no scaffold"
    );
}

/// Error precedence (Tests m2 / Architecture Mi4): when `syntax` is not
/// index-translate, the syntax-applicability error is reported — not a
/// prompt-length error. (Before the early per-field cap was removed,
/// the field-cap error fired first and masked this message.)
#[actix_web::test]
async fn test_translate_inst_trans_oversized_field_wrong_syntax_reports_syntax_error_first() {
    let mut args = test_args();
    args.chunk_size = 256;

    let provider = Arc::new(CapturingProvider::new());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    // Oversized hard field + no syntax field (default syntax): the
    // syntax error must win, not any length error.
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            serde_json::json!({
                "q": "hello",
                "source": "en",
                "target": "zh",
                "inst_trans_hard": "a".repeat(300)
            })
            .to_string(),
        )
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 400);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(
        body["error"],
        "inst_trans_* fields require syntax=index-translate"
    );
    assert!(
        provider.last_prompt.lock().unwrap().is_none(),
        "backend must not be called"
    );
}

/// A genre alone never triggers the scaffold (`from_wire` returns None),
/// so an oversized genre-only field is accepted: the request proceeds as
/// a plain index-translate translation and the genre is simply ignored.
#[actix_web::test]
async fn test_translate_inst_trans_oversized_genre_without_constraints_accepted() {
    let mut args = test_args();
    args.chunk_size = 256;

    let provider = Arc::new(CapturingProvider::new());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    // index-translate + source == target: no identity short-circuit, so
    // the request reaches the backend with the generic prompt (no
    // scaffold, no fits check — the genre field triggers nothing).
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            serde_json::json!({
                "q": "hello",
                "source": "en",
                "target": "en",
                "syntax": "index-translate",
                "inst_trans_genre": "a".repeat(300)
            })
            .to_string(),
        )
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
    assert_eq!(resp["translatedText"], "翻译结果");
    // The generic (non-scaffold) prompt was sent: no 【约束要求】 section.
    let captured = provider.last_prompt.lock().unwrap().clone().unwrap();
    assert!(!captured.user.contains("【约束要求】"), "{}", captured.user);
}

/// Effective syntax: `inst_trans_*` fields under the SERVER-LEVEL default
/// (--translation-syntax index-translate) without a per-request `syntax`
/// field still get the server-assembled scaffold.
#[actix_web::test]
async fn test_translate_inst_trans_with_server_level_syntax_and_no_per_request_syntax() {
    let mut args = test_args();
    args.translation_syntax = TranslationSyntax::IndexTranslate;

    let provider = Arc::new(CapturingProvider::new());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            serde_json::json!({
                "q": "hello world!",
                "source": "en",
                "target": "zh-Hans",
                "inst_trans_hard": "保持简短"
            })
            .to_string(),
        )
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
    // improve_formatting mirrors the source's trailing `!`.
    assert_eq!(resp["translatedText"], "翻译结果!");

    let captured = provider.last_prompt.lock().unwrap().clone().unwrap();
    assert!(captured.system.is_none());
    assert_eq!(captured.temperature, Some(0.0));
    assert!(
        captured.user.contains("1. 【硬性要求】保持简短"),
        "server-level index-translate must still assemble the scaffold: {}",
        captured.user
    );
}

/// End-to-end: with `syntax=index-translate` a leading thinking block is
/// stripped from the final `translatedText`; in default syntax it is kept,
/// and a thinking-block-only response is rejected with 502.
#[actix_web::test]
async fn test_translate_strips_thinking_block_only_in_index_mode() {
    let open = "\u{3c}think\u{3e}";
    let close = "\u{3c}/think\u{3e}";

    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(ThinkingBlockProvider),
        ProviderConfig::default(),
    ));

    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(test_args())))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    // index-translate mode: thinking block stripped, translation kept.
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            r#"{"q":"Hello world","source":"en","target":"zh","syntax":"index-translate"}"#,
        )
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
    assert_eq!(resp["translatedText"], "你好，世界");

    // Default mode: no stripping.
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(r#"{"q":"Hello world","source":"en","target":"zh"}"#)
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
    assert_eq!(
        resp["translatedText"].as_str(),
        Some(format!("{open}deciding how to translate\n{close}\n你好，世界").as_str())
    );

    // index-translate mode with a thinking-block-only response: the backend
    // produced no translation, so the handler errors (502) instead of
    // echoing the source text.
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(ThinkingOnlyProvider),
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
            r#"{"q":"Hello world","source":"en","target":"zh","syntax":"index-translate"}"#,
        )
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 502);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(
        body["error"],
        "Backend returned an empty response; please try again"
    );
}

/// An empty/whitespace-only backend response is rejected with 502 in
/// DEFAULT syntax mode as well (not just index-translate). Before the
/// empty-response check was extended to all syntaxes, default mode would
/// return the raw whitespace as the "translation".
#[actix_web::test]
async fn test_translate_empty_response_rejected_in_default_mode() {
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(EmptyResponseProvider),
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
        .set_payload(r#"{"q":"Hello world","source":"en","target":"zh"}"#)
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 502);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(
        body["error"],
        "Backend returned an empty response; please try again"
    );
}

/// map_translation_error must return generic client-facing messages:
/// BackendError variant payloads can carry the backend URL, the backend's
/// model list, or other server-side details that belong in the server log,
/// not the API response.
#[actix_web::test]
async fn test_translate_error_responses_are_sanitized() {
    // Backend 401 → 403, generic message (no backend status pass-through
    // — which backend status occurred is a server-side detail).
    let (status, body) = post_translate_with(Arc::new(PermanentErrorProvider), test_args()).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"], "Translation backend error");

    // Backend 500 → 503, generic message.
    let (status, body) = post_translate_with(Arc::new(FailingDetectProvider), test_args()).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"], "Translation backend error");

    // The ModelNotFound payload carries the backend URL + model list: none
    // of it may appear in the response.
    let (status, body) =
        post_translate_with(Arc::new(ModelNotFoundLeakProvider), test_args()).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        v["error"],
        "Requested model is not available on the backend"
    );
    for secret in ["192.168.77.42", "gemma3-4b", "llama3", "Available models"] {
        assert!(
            !body.contains(secret),
            "server detail leaked into the response: {secret} in {body}"
        );
    }

    // The Retryable payload carries the backend URL: same treatment.
    let (status, body) = post_translate_with(Arc::new(RetryableLeakProvider), test_args()).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"], "Backend temporarily unavailable");
    assert!(
        !body.contains("192.168.77.42"),
        "backend URL leaked: {body}"
    );

    // `BackendError::Other` (empty response, malformed JSON): the backend
    // answered but the answer is unusable — a permanent wire failure, so
    // a 502 with a generic message (distinct from the transient-outage
    // 503 of `Retryable`), no payload details.
    let (status, body) = post_translate_with(Arc::new(UnknownErrorProvider), test_args()).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY);
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        v["error"],
        "Backend returned an unusable response; please try again"
    );
    assert!(!body.contains("10.1.2.3"), "backend URL leaked: {body}");
}

/// Backend HTTP 404 maps to a client-visible 404 with the generic
/// "Translation backend error" message (map_translation_error's Http(404)
/// arm is the only 404-producing arm — pin it so it cannot silently
/// regress to the 503 catch-all).
#[actix_web::test]
async fn test_translate_backend_http_404_maps_to_404() {
    let (status, body) = post_translate_with(Arc::new(Http404Provider), test_args()).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"], "Translation backend error");
}

/// A punctuation-only backend response (e.g. `。`) is emptied by
/// improve_formatting's mark peeling (the source had no trailing mark) and
/// must be rejected with 502 like an empty response — not returned as the
/// translation.
#[actix_web::test]
async fn test_translate_punctuation_only_response_rejected() {
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(PunctuationOnlyProvider),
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
        .set_payload(r#"{"q":"Hello world","source":"en","target":"zh"}"#)
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 502);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(
        body["error"],
        "Backend returned an empty response; please try again"
    );
}

/// E2E: `source="auto"` + `syntax="index-translate"` — the exact path the
/// frontend's instTrans panel drives. Whatlang detects the raw text, and
/// the index-translate prompt is built from the detected language's Chinese
/// name and the target's Chinese name.
#[actix_web::test]
async fn test_translate_auto_index_translate_e2e() {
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
            r#"{"q":"This sentence is written in English with several common English words","source":"auto","target":"zh-Hans","syntax":"index-translate"}"#,
        )
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
    assert_eq!(resp["translatedText"], "翻译结果");
    assert_eq!(resp["detectedLanguage"]["language"], "en");

    let captured = provider.last_prompt.lock().unwrap().clone().unwrap();
    assert!(captured.system.is_none());
    assert_eq!(captured.temperature, Some(0.0));
    assert_eq!(
        captured.user,
        "请将以下英语文本翻译为中文，直接输出翻译结果，不要进行任何解释。\n\nThis sentence is written in English with several common English words"
    );
}

/// E2E: `source="auto"` + `inst_trans_*` fields — the primary UI path
/// (the frontend's instTrans panel uses auto source): detection runs on
/// the RAW text, the detected language's Chinese name feeds the scaffold's
/// subject line, and the assembled-prompt fits-check runs on the handler's
/// auto branch.
#[actix_web::test]
async fn test_translate_auto_inst_trans_e2e() {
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
            serde_json::json!({
                "q": "This sentence is written in English with several common English words",
                "source": "auto",
                "target": "zh-Hans",
                "syntax": "index-translate",
                "inst_trans_hard": "保持简短",
                "inst_trans_soft": "正式语气",
                "inst_trans_genre": "小说"
            })
            .to_string(),
        )
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
    assert_eq!(resp["translatedText"], "翻译结果");
    assert_eq!(resp["detectedLanguage"]["language"], "en");

    let captured = provider.last_prompt.lock().unwrap().clone().unwrap();
    assert!(captured.system.is_none());
    assert_eq!(captured.temperature, Some(0.0));
    // Upstream canonical shape: with constraints the scaffold is sent
    // alone — its subject line carries the detected language's zh name
    // (英语), and the generic instruction line is absent.
    assert!(
        captured
            .user
            .starts_with("请将以下英语小说翻译成中文，并且严格遵循所有约束要求。"),
        "scaffold alone, subject line from the detected language: {}",
        captured.user
    );
    assert!(
        !captured.user.contains("直接输出翻译结果，不要进行任何解释"),
        "no stacked generic line: {}",
        captured.user
    );
    assert!(
        captured.user.contains(
            "【源文】\nThis sentence is written in English with several common English words"
        ),
        "raw text must sit inside the scaffold: {}",
        captured.user
    );
    assert!(
        captured.user.contains("1. 【硬性要求】保持简短"),
        "{}",
        captured.user
    );
    assert!(
        captured.user.contains("2. 【注意】正式语气"),
        "{}",
        captured.user
    );
}

/// index-translate + source == target must reach the backend (a constrained
/// same-language rewrite) instead of short-circuiting and echoing the
/// wrapped prompt back to the user.
#[actix_web::test]
async fn test_index_translate_same_language_reaches_backend() {
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
        ProviderConfig::default(),
    ));

    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(test_args())))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    // A wrapped instTrans-style scaffold with identical source and target.
    // The old identity short-circuit would have echoed it back verbatim.
    let q = "请将以下中文文本翻译成中文，并且严格遵循所有约束要求。\n\n【源文】\n你好\n\n【约束要求】\n1. 【硬性要求】保持简短";
    let payload = serde_json::to_string(&serde_json::json!({
        "q": q,
        "source": "zh-Hans",
        "target": "zh-Hans",
        "syntax": "index-translate"
    }))
    .unwrap();
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(payload)
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
    assert_eq!(resp["translatedText"], "TranslatedText");
}

/// A request whose `q` already contains an assembled instruction
/// scaffold (e.g. copied from another tool) is treated like any other raw
/// text: the server inserts it verbatim beneath the generic instruction
/// line and the backend translates the whole thing as content. There is
/// no special-casing of scaffold-shaped `q` — the composition semantics
/// are "q is inserted as-is", so this pins what that means for
/// scaffold-shaped input.
#[actix_web::test]
async fn test_index_translate_scaffold_shaped_q_wrapped_verbatim() {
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

    // The assembled Index-Translate scaffold (bilibili format), sent
    // verbatim as `q`.
    let scaffold_in_q = "请将以下中文文本翻译成中文，并且严格遵循所有约束要求。\n\n【源文】\n你好\n\n【约束要求】\n1. 【硬性要求】保持简短\n\n只输出译文，不要有任何额外说明。";
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            serde_json::json!({
                "q": scaffold_in_q,
                "source": "zh-Hans",
                "target": "zh-Hans",
                "syntax": "index-translate"
            })
            .to_string(),
        )
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
    // improve_formatting mirrors the source's trailing `。`.
    assert_eq!(resp["translatedText"], "翻译结果。");

    let captured = provider.last_prompt.lock().unwrap().clone().unwrap();
    assert!(captured.system.is_none());
    assert_eq!(captured.temperature, Some(0.0));
    // Byte-exact: generic instruction line + blank line + `q` verbatim
    // beneath it.
    assert_eq!(
        captured.user,
        format!(
            "请将以下中文文本翻译为中文，直接输出翻译结果，不要进行任何解释。\n\n{}",
            scaffold_in_q
        )
    );
}

/// Default syntax with source == target short-circuits and echoes `q`
/// unchanged, without calling the backend at all.
#[actix_web::test]
async fn test_translate_default_same_language_short_circuit() {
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
        .set_payload(r#"{"q":"Hello world","source":"en","target":"en"}"#)
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
    assert_eq!(resp["translatedText"], "Hello world");
    assert!(
        provider.last_prompt.lock().unwrap().is_none(),
        "backend must not be called for same-language default-syntax requests"
    );
}

/// Same-language identity request with CONTENT-FREE (punctuation-only)
/// input must echo the input verbatim, not 502: the identity path makes
/// NO backend call, so the degenerate-MODEL-output guard ("Backend
/// response contained no translatable content") must not fire on user
/// input — reporting user input as an upstream failure was a false 502
/// (empirically verified: `{"q":"!!!","source":"en","target":"en"}`
/// previously returned 502).
#[actix_web::test]
async fn test_translate_identity_content_free_input_echoes_not_502() {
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
        .set_payload(r#"{"q":"!!!","source":"en","target":"en"}"#)
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
    assert_eq!(
        resp["translatedText"], "!!!",
        "identity path echoes the input verbatim"
    );
    assert!(
        provider.last_prompt.lock().unwrap().is_none(),
        "identity path must not call the backend"
    );
}

/// `tone` is intentionally ignored by the index-translate syntax (its
/// prompt format has no tone slot): the built prompt must be identical
/// with and without a tone.
#[actix_web::test]
async fn test_translate_index_translate_ignores_tone() {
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

    // Without tone.
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(r#"{"q":"hello","source":"en","target":"zh","syntax":"index-translate"}"#)
        .to_request();
    let _: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
    let without_tone = provider.last_prompt.lock().unwrap().clone().unwrap();

    // With tone.
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            r#"{"q":"hello","source":"en","target":"zh","syntax":"index-translate","tone":"formal"}"#,
        )
        .to_request();
    let _: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
    let with_tone = provider.last_prompt.lock().unwrap().clone().unwrap();

    assert_eq!(with_tone.user, without_tone.user);
    assert!(with_tone.system.is_none());
    assert_eq!(with_tone.temperature, Some(0.0));
}

/// A backend reply whose thinking block is never closed (truncated
/// mid-thought) fails the request with 502 instead of returning raw
/// reasoning as the translation.
#[tokio::test]
async fn test_translate_rejects_truncated_thinking_response() {
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(TruncatedThinkingProvider),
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
            r#"{"q":"Hello world","source":"en","target":"zh","syntax":"index-translate"}"#,
        )
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 502);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert!(
        body["error"]
            .as_str()
            .unwrap_or_default()
            .contains("truncated"),
        "unexpected error: {body}"
    );
}

/// E2E: `syntax=index-translate` on text longer than `chunk_size` — each
/// chunk is wrapped in its own index-translate instruction and each
/// response's thinking block is stripped per chunk; per-chunk results are
/// joined with "\n". A chunk whose response is empty after stripping
/// fails the whole request with 502 (documenting current semantics).
#[actix_web::test]
async fn test_translate_index_translate_chunked() {
    let mut args = test_args();
    args.chunk_size = 20; // small enough to force chunking (in-process value)
    let args = Arc::new(args);

    let provider = Arc::new(ThinkingCapturingProvider::new());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig::default(),
    ));

    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(args.clone()))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    // Three 12-char sentences; with chunk_size=20 they cannot merge
    // (12 + 1 + 12 = 25 > 20), so each becomes its own chunk.
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            r#"{"q":"Hello world. Foo bar baz. Qux qux qux.","source":"en","target":"zh","syntax":"index-translate"}"#,
        )
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;

    // Each chunk: thinking block stripped → 你好，世界, then the source
    // sentence's trailing "." is mirrored → joined with "\n".
    assert_eq!(
        resp["translatedText"],
        "你好，世界.\n你好，世界.\n你好，世界."
    );

    // Every backend call (not just the last) received its own
    // index-translate-wrapped prompt: three chunks → three calls, each
    // wrapping exactly its own chunk's text (the calls run in parallel,
    // so match by content rather than by history order).
    let history = provider.prompt_history.lock().unwrap().clone();
    assert_eq!(
        history.len(),
        3,
        "chunked request must make exactly one backend call per chunk"
    );
    for prompt in &history {
        assert!(prompt.system.is_none());
        assert_eq!(prompt.temperature, Some(0.0));
        assert!(
            prompt.user.starts_with(
                "请将以下英语文本翻译为中文，直接输出翻译结果，不要进行任何解释。\n\n"
            ),
            "every chunk must carry the index-translate instruction: {}",
            prompt.user
        );
    }
    for chunk_text in ["Hello world.", "Foo bar baz.", "Qux qux qux."] {
        let wrapping: Vec<_> = history
            .iter()
            .filter(|p| p.user.ends_with(chunk_text))
            .collect();
        assert_eq!(
            wrapping.len(),
            1,
            "exactly one backend call must wrap chunk {chunk_text:?}"
        );
    }

    // A chunk whose response is empty after stripping fails the whole
    // request (the first chunk's error propagates via `?`).
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(ThinkingOnlyProvider),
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
            r#"{"q":"Hello world. Foo bar baz. Qux qux qux.","source":"en","target":"zh","syntax":"index-translate"}"#,
        )
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 502);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(
        body["error"],
        "Backend returned an empty response; please try again"
    );
}

/// index-translate + format=html: the Chinese instruction gains the
/// "preserve all HTML tags" clause (保留所有HTML标签和元素).
#[actix_web::test]
async fn test_translate_index_translate_html_format() {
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
            r#"{"q":"<b>Hello</b> world","source":"en","target":"zh","format":"html","syntax":"index-translate"}"#,
        )
        .to_request();
    let _: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;

    let captured = provider.last_prompt.lock().unwrap().clone().unwrap();
    assert!(
        captured.user.contains("保留所有HTML标签和元素"),
        "{}",
        captured.user
    );
    assert!(captured.system.is_none());
    assert_eq!(captured.temperature, Some(0.0));
}

/// Regression: a backend response that `cleanup_output` empties
/// (invisible Unicode only) must be rejected with 502 like an empty
/// response — before the fix, `improve_formatting(q, "")` returned `q`
/// itself, so the source text came back as the "translation" with 200.
#[actix_web::test]
async fn test_translate_invisible_only_response_rejected_as_empty() {
    let (status, body) = post_translate_with(Arc::new(InvisibleOnlyProvider), test_args()).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY);
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        v["error"],
        "Backend returned an empty response; please try again"
    );
}

/// An unsupported `source` language code must be rejected with 400 and
/// the documented message (not silently auto-detected or treated as a
/// pass-through).
#[actix_web::test]
async fn test_translate_unsupported_source_rejected_400() {
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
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
        .set_payload(r#"{"q":"Hello","source":"xx","target":"zh"}"#)
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 400);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(body["error"], "xx is not supported");
}

/// The rejection mirrors of the q/source/target wire tests: each required
/// field missing → 400 with the specific message (the wire tests had
/// pinned only the happy paths before).
#[actix_web::test]
async fn test_translate_missing_required_fields_rejected_400() {
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(test_args())))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    let cases = [
        (
            r#"{"source":"en","target":"es"}"#,
            "Invalid request: missing q parameter",
        ),
        (
            r#"{"q":"Hello","target":"es"}"#,
            "Invalid request: missing source parameter",
        ),
        (
            r#"{"q":"Hello","source":"en"}"#,
            "Invalid request: missing target parameter",
        ),
        // A blank q (scalar) is not "missing" — it was sent, it's just
        // blank: the message says so.
        (
            r#"{"q":"   ","source":"en","target":"es"}"#,
            "Invalid request: q parameter is empty",
        ),
        // A batch with a blank item names the actual problem.
        (
            r#"{"q":["Hello",""],"source":"en","target":"es"}"#,
            "Invalid request: q contains 1 blank item(s)",
        ),
    ];
    for (payload, expected_error) in cases {
        let req = actix_test::TestRequest::post()
            .uri("/translate")
            .insert_header(("Content-Type", "application/json"))
            .set_payload(payload)
            .to_request();
        let resp = actix_test::call_service(&app, req).await;
        assert_eq!(resp.status(), 400, "payload {payload}");
        let body: serde_json::Value = actix_test::read_body_json(resp).await;
        assert_eq!(
            body["error"], expected_error,
            "payload {payload}: {}",
            body["error"]
        );
    }
}

/// An unsupported `target` code is rejected with 400 (mirrors the
/// `source` rejection test above; the `target` side had no pin).
#[actix_web::test]
async fn test_translate_unsupported_target_rejected_400() {
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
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
        .set_payload(r#"{"q":"Hello","source":"en","target":"xx"}"#)
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 400);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(body["error"], "xx is not supported");
}

/// An unknown `format` value must be rejected with 400 (the whitelist is
/// text/html).
#[actix_web::test]
async fn test_translate_invalid_format_rejected_400() {
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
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
        .set_payload(r#"{"q":"Hello","source":"en","target":"zh","format":"markdown"}"#)
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 400);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(
        body["error"],
        "Invalid format. Supported formats: text, html"
    );
}

/// A request with an unsupported Content-Type must be rejected with 400
/// before any parameter validation.
#[actix_web::test]
async fn test_translate_unsupported_content_type_rejected_400() {
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(MockProvider),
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
        .insert_header(("Content-Type", "application/xml"))
        .set_payload(r#"{"q":"Hello","source":"en","target":"zh"}"#)
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 400);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(body["error"], "Unsupported content-type");
}

/// The `enable_performance_reporting` response branch: when the request
/// sets it, the response carries `reports.performance` including the
/// backend timings reported by the provider (`BackendTimings`
/// serializes as a flat map of timing keys).
#[actix_web::test]
async fn test_translate_performance_reporting_branch() {
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(TimingsProvider),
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
            r#"{"q":"Hello","source":"en","target":"zh","enable_performance_reporting":true}"#,
        )
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 200);
    let v: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(v["translatedText"], "TranslatedText");
    let perf = &v["reports"]["performance"];
    assert!(
        perf["translate"]["total_ms"].is_u64(),
        "translate.total_ms must be present: {v}"
    );
    assert!(perf["detect"]["per_text_ms"].is_array());
    // The provider-reported timings pass through under their keys
    // (BackendTimings is a flattened map).
    assert_eq!(perf["backend_timings"][0]["predicted_ms"], 12.5);
    assert_eq!(perf["backend_timings"][0]["prompt_n"], 7);
}

/// The process-wide backend-call budget bounds concurrent chunk
/// translation: with 5 chunks and a budget of 2 (ProviderConfig::
/// max_parallel feeds the manager's semaphore — NOT `args.max_parallel`,
/// which no longer reaches the pipeline) the provider must never see
/// more than 2 in-flight calls (and must actually reach 2, i.e. the
/// semaphore is not accidentally serializing).
#[actix_web::test]
async fn test_translate_max_parallel_limits_chunk_concurrency() {
    let mut args = test_args();
    args.chunk_size = 100; // unit tests bypass clap's >= 256 validation

    let provider = Arc::new(ConcurrencyProvider::new(20));
    // Make the budget EXPLICIT: it comes from ProviderConfig (the
    // manager's process-wide semaphore), not from args — Default's
    // max_parallel=2 would make this test pass for the wrong reason.
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig {
            max_parallel: 2,
            max_attempts: 1,
            base_delay_ms: 1,
            ..Default::default()
        },
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    // Five 57-char sentences joined by spaces: each sentence alone fits
    // the 100-char window, but any merge (sentence + " " + sentence =
    // 115 chars) does not, so chunking yields exactly five
    // single-sentence chunks.
    let sentence = "The quick brown fox jumps over the lazy dog by the river.";
    assert_eq!(
        sentence.chars().count(),
        57,
        "test premise: sentence length"
    );
    let q = [sentence; 5].join(" ");
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(serde_json::json!({"q": q, "source": "en", "target": "zh"}).to_string())
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 200, "request must succeed");

    let peak = provider.peak.load(std::sync::atomic::Ordering::SeqCst);
    assert!(
        peak <= 2,
        "max-parallel=2 must bound in-flight chunk calls, peak was {peak}"
    );
    assert!(
        peak >= 2,
        "the semaphore must allow (not serialize) parallel chunks, peak was {peak}"
    );
}

/// E2E: `/translate` with `source=auto` and `--llm-detect` uses the LLM
/// detector (the detection call goes through the backend provider),
/// reports the detected language, and builds the translation prompt with
/// the detected source language name.
#[actix_web::test]
async fn test_translate_auto_source_with_llm_detect() {
    let mut args = test_args();
    args.llm_detect = true;
    let provider = Arc::new(DetectThenTranslateProvider::new());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(r#"{"q":"Hello world","source":"auto","target":"zh"}"#)
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 200);
    let v: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(v["translatedText"], "翻译结果");
    assert_eq!(v["detectedLanguage"]["language"], "en");
    assert_eq!(v["detectedLanguage"]["confidence"], 95);

    // The translation prompt was built with the LLM-detected source
    // language (not "auto").
    let captured = provider.last_prompt.lock().unwrap().clone().unwrap();
    assert!(
        captured.user.contains("from English to Chinese"),
        "translation prompt must name the detected source: {}",
        captured.user
    );
}

/// Regression: `--request-deadline` must cover the LLM-detection phase,
/// not just the translation pipeline (the documented "detection + all
/// chunks, all retries"). SlowDetectProvider sleeps ~1200ms on
/// detection prompts and answers instantly on translation prompts: with
/// `llm_detect` on and a 1s deadline, the detection phase ALONE exceeds
/// the deadline → 504, even though the translation itself would finish
/// instantly. Under the old semantics (the deadline wrapped only the
/// translation join) this exact request returned 200 after ~1.2s — so
/// the assertion deterministically pins the fix without wall-clock
/// tolerance games.
#[actix_web::test]
async fn test_translate_request_deadline_covers_llm_detection() {
    let mut args = test_args();
    args.llm_detect = true;
    args.request_deadline = 1; // expire before the ~1.2s detection sleep

    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(SlowDetectProvider),
        ProviderConfig {
            max_attempts: 1, // fail fast: no backoff sleeps
            base_delay_ms: 1,
            ..Default::default()
        },
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(r#"{"q":"Hello world","source":"auto","target":"zh"}"#)
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(
        resp.status(),
        504,
        "the detection phase alone exceeds the 1s deadline"
    );
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert!(
        body["error"]
            .as_str()
            .unwrap_or_default()
            .contains("Request timed out after 1s"),
        "unexpected error: {body:?}"
    );
}

/// Batch texts must be translated in parallel (bounded by the
/// process-wide `--max-parallel` backend-call budget), not serially:
/// pre-fix, the execution loop issued the texts as N sequential backend
/// round-trips (2N with `--llm-detect` + `source=auto`). Four 150ms
/// texts at a budget of 2 must complete in ~2 rounds (~300ms), not 4
/// rounds (~600ms), with at most 2 in-flight backend calls at any
/// moment.
#[actix_web::test]
async fn test_translate_batch_texts_run_in_parallel_bounded() {
    let args = test_args();

    let provider = Arc::new(ConcurrencyProvider::new(150));
    // Make the budget EXPLICIT: it comes from ProviderConfig (the
    // manager's process-wide semaphore), not from args — Default's
    // max_parallel=2 would make this test pass for the wrong reason.
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig {
            max_parallel: 2,
            max_attempts: 1,
            base_delay_ms: 1,
            ..Default::default()
        },
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            serde_json::json!({
                "q": ["one", "two", "three", "four"],
                "source": "en",
                "target": "zh"
            })
            .to_string(),
        )
        .to_request();

    let start = std::time::Instant::now();
    let resp = actix_test::call_service(&app, req).await;
    let elapsed = start.elapsed();
    assert_eq!(resp.status(), 200, "request must succeed");
    let v: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(
        v["translatedText"].as_array().map(|a| a.len()),
        Some(4),
        "all four batch texts must be translated: {v}"
    );

    // The semaphore must still bound in-flight backend calls...
    let peak = provider.peak.load(std::sync::atomic::Ordering::SeqCst);
    assert!(
        peak <= 2,
        "max-parallel=2 must bound in-flight batch-text calls, peak was {peak}"
    );
    // ...while actually overlapping texts (a serial regression would keep
    // the peak at 1)...
    assert!(
        peak >= 2,
        "batch texts must run concurrently (serial-loop regression), peak was {peak}"
    );
    // ...and the batch must not take the full serial duration
    // (4 x 150ms = 600ms): two rounds ~= 300ms + overhead. The 750ms
    // bound is the serial time (600ms) + a 25% margin for scheduling
    // jitter on loaded CI runners: overlap must finish comfortably
    // before serial time even with overhead, while a serial regression
    // (600ms + overhead) exceeds it.
    // (Skipped under MIRI: the interpreter's instrumentation inflates
    // wall-clock time well beyond any real-world bound.)
    if cfg!(not(miri)) {
        assert!(
            elapsed < std::time::Duration::from_millis(750),
            "batch of 4 x 150ms texts at max-parallel=2 took {elapsed:?} — texts appear serialized"
        );
    }
}

/// Concurrent translation must not reorder results: `translatedText[i]`
/// must correspond to `q[i]` (the join preserves input order even though
/// the texts execute in parallel).
#[actix_web::test]
async fn test_translate_batch_result_order_preserved() {
    let args = Arc::new(test_args());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(PromptEchoProvider),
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
            serde_json::json!({
                "q": ["alpha", "beta", "gamma"],
                "source": "en",
                "target": "zh"
            })
            .to_string(),
        )
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 200, "request must succeed");
    let v: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(
        v["translatedText"].as_array().map(|a| a.len()),
        Some(3),
        "all three batch texts must be translated: {v}"
    );
    let texts: Vec<&str> = v["translatedText"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_str().unwrap())
        .collect();
    assert_eq!(
        texts,
        vec!["alpha-echo", "beta-echo", "gamma-echo"],
        "translatedText[i] must correspond to q[i]"
    );
}

/// A text that would chunk into more than MAX_CHUNKS_PER_TEXT (2048)
/// backend calls is rejected with 400 before any backend call — the
/// guard against config-driven fan-out (a huge `--char-limit` combined
/// with a tiny `--chunk-size`). The test uses `chunk_size = 2` to keep
/// the payload small (unit tests bypass clap's >= 256 validation; the
/// floor itself is covered by `test_cli_chunk_size_below_min_rejected`).
#[actix_web::test]
async fn test_translate_chunk_count_cap_rejects_400() {
    let mut args = test_args();
    args.chunk_size = 2;

    let provider = Arc::new(CapturingProvider::new());
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    // 4,099 chars at chunk size 2: a single unbroken word (no paragraph,
    // sentence, or space boundaries) so chunking falls through to the
    // fixed-size fallback: 2049 two-char chunks + 1 one-char chunk =
    // 2050 chunks > 2048.
    let q = "a".repeat(4_099);
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(serde_json::json!({"q": q, "source": "en", "target": "zh"}).to_string())
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 400, "over-chunk-limit text must be rejected");
    let v: serde_json::Value = actix_test::read_body_json(resp).await;
    let msg = v["error"].as_str().unwrap_or("");
    assert!(
        msg.contains("2050"),
        "error must name the would-be chunk count: {msg}"
    );
    assert!(
        msg.contains("2048"),
        "error must name the chunk limit: {msg}"
    );
    // No backend call was made.
    assert!(
        provider.last_prompt.lock().unwrap().is_none(),
        "the rejection must happen before any backend call"
    );
}

/// Regression: same-language requests expressed with
/// alias code pairs (`zh-Hans` → `zh-Hans`, `zh-Hant` → `zh-Hant`,
/// `pt-BR` → `pt-BR`, and mixed base/alias `zh` → `zh-Hans`) must hit the
/// same-language identity short-circuit. The handler resolves BOTH sides
/// to internal codes before the identity check, so alias codes that
/// denote the same language compare equal — no backend round-trip.
#[actix_web::test]
async fn test_translate_same_language_alias_pairs_short_circuit() {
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

    let q = "这是一段中文测试文本。";
    for (source, target) in [
        ("zh-Hans", "zh-Hans"),
        ("zh-Hant", "zh-Hant"),
        ("pt-BR", "pt-BR"),
        ("zh", "zh-Hans"),
    ] {
        let req = actix_test::TestRequest::post()
            .uri("/translate")
            .insert_header(("Content-Type", "application/json"))
            .set_payload(
                serde_json::json!({"q": q, "source": source, "target": target}).to_string(),
            )
            .to_request();
        let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
        assert_eq!(
            resp["translatedText"], q,
            "{source} -> {target}: identity short-circuit must echo the input"
        );
        assert!(
            provider.last_prompt.lock().unwrap().is_none(),
            "{source} -> {target}: backend must not be called for a same-language pair"
        );
    }
}

/// Regression: when one batch text fails, no NEW
/// backend call may be dispatched for the remaining texts. With
/// `max_parallel = 1` the pipeline is serial and deterministic: text
/// #2's call yields an empty response (pipeline 502), texts #3/#4 must
/// be skipped by the stop flag — exactly 2 backend calls, not 4.
///
/// Like the chunk-granularity twin, the failure is at the PIPELINE level
/// (empty response → provider never dropped), so only the stop flag can
/// keep texts #3/#4 from being counted — provider-recreation failures
/// against the empty `from_provider` host cannot mask the flag's absence.
#[actix_web::test]
async fn test_translate_batch_stop_flag_prevents_remaining_calls() {
    let args = test_args();

    // Call #2 answers with an empty body → pipeline rejects it with 502.
    let provider = Arc::new(NthCallEmptyProvider::new(2));
    // Budget of 1 → the pipeline is serial and deterministic, as the doc
    // comment promises. The budget is process-wide: it comes from
    // ProviderConfig (the manager's semaphore), not from args.
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig {
            max_parallel: 1,
            max_attempts: 1,
            base_delay_ms: 1,
            ..Default::default()
        },
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            serde_json::json!({
                "q": ["one", "two", "three", "four"],
                "source": "en",
                "target": "es"
            })
            .to_string(),
        )
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    // Empty backend response maps to a 502.
    assert_eq!(resp.status(), 502);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(
        body["error"],
        "Backend returned an empty response; please try again"
    );
    // Texts after the failing one must not have paid for a backend call.
    let total = provider
        .call_count
        .load(std::sync::atomic::Ordering::SeqCst);
    assert_eq!(
        total, 2,
        "texts after the failing one must be skipped by the stop flag, got {total} calls"
    );
}

/// Same stop-flag semantics at chunk granularity: a long text that chunks
/// into 4 pieces; chunk #2's call yields an empty response (pipeline
/// 502) → chunks #3/#4 are skipped (no backend calls) and the request
/// fails with the chunk's error.
///
/// The failure is deliberately at the PIPELINE level (empty response),
/// not the backend level: a `BackendError` would drop the provider via
/// `ProviderManager`, after which not-yet-stopped chunks #3/#4 would
/// fail at provider *recreation* (against `from_provider`'s empty host)
/// before ever reaching the mock — passing the call-count assertion for
/// an unrelated reason. An empty response is an `Ok` result, so the
/// provider stays alive and only the stop flag can keep chunks #3/#4
/// from being counted.
#[actix_web::test]
async fn test_translate_chunked_stop_flag_prevents_remaining_calls() {
    let mut args = test_args();
    args.chunk_size = 50;

    // Call #2 answers with an empty body → pipeline rejects it with 502
    // → PipelineError::Failed → the chunk's map_err sets the stop flag.
    let provider = Arc::new(NthCallEmptyProvider::new(2));
    // Budget of 1 → the pipeline is serial and deterministic, as the doc
    // comment promises. The budget is process-wide: it comes from
    // ProviderConfig (the manager's semaphore), not from args.
    let provider_manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig {
            max_parallel: 1,
            max_attempts: 1,
            base_delay_ms: 1,
            ..Default::default()
        },
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(args)))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;

    // 200 chars of one unbroken word at chunk size 50 → exactly 4 chunks
    // (fixed-size fallback; no paragraph/sentence boundaries).
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(
            serde_json::json!({"q": "a".repeat(200), "source": "en", "target": "es"}).to_string(),
        )
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 502);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    assert_eq!(
        body["error"],
        "Backend returned an empty response; please try again"
    );
    let total = provider
        .call_count
        .load(std::sync::atomic::Ordering::SeqCst);
    assert_eq!(
        total, 2,
        "chunks after the failing one must be skipped by the stop flag, got {total} calls"
    );
}

/// Regression: a response consisting solely of the
/// punctuation mark the source ends in survives improve_formatting
/// (trailing-punctuation mirroring keeps it), so without a content check
/// it would be returned as a "translation". It must be rejected like an
/// empty response.
#[actix_web::test]
async fn test_translate_punctuation_echo_rejected() {
    let provider_manager = Arc::new(ProviderManager::from_provider(
        Arc::new(PunctuationOnlyProvider), // always answers "。"
        ProviderConfig::default(),
    ));
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(Arc::new(test_args())))
            .app_data(web::Data::new(provider_manager))
            .service(translate),
    )
    .await;
    // The source ends in "。", so mirroring does NOT peel the mark from
    // the reply — the reply survives formatting as a lone "。".
    let req = actix_test::TestRequest::post()
        .uri("/translate")
        .insert_header(("Content-Type", "application/json"))
        .set_payload(r#"{"q":"你好。","source":"zh","target":"en"}"#)
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 502);
    let body: serde_json::Value = actix_test::read_body_json(resp).await;
    // The reply WAS received (a lone "。" survived formatting), so the
    // message must not claim the backend returned nothing.
    assert_eq!(
        body["error"],
        "Backend response contained no translatable content; please try again"
    );
}
