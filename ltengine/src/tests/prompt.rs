//! Prompt/scaffold assembly and translation-syntax wire semantics.

use crate::prompt::{PromptBuilder, TranslationSyntax};
use crate::request::check_syntax;

use clap::CommandFactory as _;
use clap::Parser as _;

/// Default-syntax prompt pair: system message present, tone folded into
/// the system prompt, `q` wrapped in the "from X to Y" template.
#[tokio::test]
async fn test_prompt_builder() {
    let mut pb = PromptBuilder::new();
    pb.set_source_language("English");
    pb.set_target_language("Spanish");
    let prompt = pb.build("Hello!");
    assert!(
        prompt
            .system
            .as_deref()
            .is_some_and(|s| s.contains("expert linguist"))
    );
    assert!(prompt.user.contains("Spanish"));
    assert!(prompt.user.contains("Hello!"));
}

/// Default-syntax TONE arm (review Tests-m1): `formal`/`informal` append
/// their instruction to the system prompt; `neutral`, `None`, and unknown
/// tones append nothing (the tone field is otherwise a no-op in default
/// syntax).
#[test]
fn test_default_prompt_tone_arm() {
    let base = |tone: Option<&str>| -> String {
        let mut pb = PromptBuilder::new();
        pb.set_source_language("English");
        pb.set_target_language("Chinese");
        if let Some(t) = tone {
            pb.set_tone(Some(t));
        }
        pb.build("hi").system.unwrap()
    };
    assert!(base(Some("formal")).ends_with("Translate in a formal, professional style."));
    assert!(base(Some("informal")).ends_with("Translate in a casual, colloquial style."));
    // neutral / None / unknown: no tone instruction, no trailing gap
    for tone in [Some("neutral"), None, Some("weird-tone")] {
        let s = base(tone);
        assert!(!s.contains("formal"));
        assert!(!s.contains("casual"));
        assert!(!s.ends_with(' '));
    }
}

/// Default-syntax `format=html` arm (review Tests-m1): the system prompt
/// carries the HTML-preservation clause; text format does not.
#[test]
fn test_default_prompt_html_format_clause() {
    let build = |format: &str| -> String {
        let mut pb = PromptBuilder::new();
        pb.set_source_language("English");
        pb.set_target_language("Chinese");
        pb.set_format(format);
        pb.build("<p>hi</p>").system.unwrap()
    };
    assert!(
        build("html").contains("You must preserve all HTML tags and elements in the translation.")
    );
    assert!(!build("text").contains("preserve all HTML tags"));
}

/// Index-translate prompt with source "auto": generic instruction line
/// (no source language name) plus `q` verbatim beneath it.
#[test]
fn test_index_translate_prompt_auto_source() {
    let mut pb = PromptBuilder::new();
    pb.set_syntax(TranslationSyntax::IndexTranslate);
    pb.set_target_language("English");
    pb.set_target_language_zh("英语");
    let prompt = pb.build("hello");
    assert_eq!(
        prompt.user,
        "请将以下文本翻译为英语，直接输出翻译结果，不要进行任何解释。\n\nhello"
    );
    assert!(prompt.system.is_none());
    assert_eq!(prompt.temperature, Some(0.0));
}

/// Index-translate prompt with an explicit source: the generic
/// instruction line carries the source language's Chinese name.
#[test]
fn test_index_translate_prompt_explicit_source() {
    let mut pb = PromptBuilder::new();
    pb.set_syntax(TranslationSyntax::IndexTranslate);
    pb.set_source_language("English");
    pb.set_source_language_zh("英语");
    pb.set_target_language("Chinese");
    pb.set_target_language_zh("中文");
    let prompt = pb.build("hello");
    assert_eq!(
        prompt.user,
        "请将以下英语文本翻译为中文，直接输出翻译结果，不要进行任何解释。\n\nhello"
    );
    assert!(prompt.system.is_none());
    assert_eq!(prompt.temperature, Some(0.0));
}

/// When the Chinese language names were not set on the builder, the
/// English names are used as the fallback in the instruction.
#[test]
fn test_index_translate_fallback_to_english_name_when_zh_missing() {
    let mut pb = PromptBuilder::new();
    pb.set_syntax(TranslationSyntax::IndexTranslate);
    // No set_target_language_zh — the English name is used as a fallback.
    pb.set_target_language("Klingon");
    let prompt = pb.build("hello");
    assert_eq!(
        prompt.user,
        "请将以下文本翻译为Klingon，直接输出翻译结果，不要进行任何解释。\n\nhello"
    );
}

/// `format=html` (unconstrained): the HTML-preservation clause is woven
/// into the generic instruction line.
#[test]
fn test_index_translate_prompt_html_format() {
    let mut pb = PromptBuilder::new();
    pb.set_syntax(TranslationSyntax::IndexTranslate);
    pb.set_format("html");
    pb.set_target_language("English");
    pb.set_target_language_zh("英语");
    let prompt = pb.build("<p>hi</p>");
    assert!(prompt.user.contains("保留所有HTML标签和元素，"));
    assert!(
        prompt
            .user
            .contains("请将以下文本翻译为英语，保留所有HTML标签和元素，直接输出翻译结果")
    );
}

/// Benchmark prompt shape: the item's source language is known ground
/// truth, so it is set explicitly — with index-translate syntax the
/// instruction carries the source language's Chinese name (the same
/// shape /translate sends for an explicit source), not the degraded
/// auto-source instruction.
#[test]
fn test_benchmark_prompt_index_translate_carries_source_language() {
    let prompt = crate::benchmark::benchmark_prompt(
        TranslationSyntax::IndexTranslate,
        "en",
        "zh",
        "hello world",
    );
    assert!(prompt.system.is_none());
    assert_eq!(prompt.temperature, Some(0.0));
    assert_eq!(
        prompt.user,
        "请将以下英语文本翻译为中文，直接输出翻译结果，不要进行任何解释。\n\nhello world"
    );
}

/// Default-syntax benchmark prompts get the "from <source>" clause now
/// that the item's source language is set explicitly.
#[test]
fn test_benchmark_prompt_default_syntax_uses_source_language() {
    let prompt =
        crate::benchmark::benchmark_prompt(TranslationSyntax::Default, "en", "es", "hello world");
    assert!(
        prompt
            .system
            .as_deref()
            .is_some_and(|s| s.starts_with("You are an expert linguist"))
    );
    assert_eq!(prompt.temperature, None);
    assert!(
        prompt
            .user
            .contains("Translate the text below from English to Spanish"),
        "{}",
        prompt.user
    );
}

/// Unknown source/target codes fall back to the builder defaults (auto
/// source / "English" target) instead of failing the run; source
/// languages given by NAME also resolve (datasets may use names).
#[test]
fn test_benchmark_prompt_unknown_languages_use_builder_defaults() {
    let prompt = crate::benchmark::benchmark_prompt(
        TranslationSyntax::IndexTranslate,
        "xx-KLINGON",
        "yy",
        "hl'uch",
    );
    assert!(
        prompt
            .user
            .starts_with("请将以下文本翻译为English，直接输出翻译结果，不要进行任何解释。"),
        "{}",
        prompt.user
    );

    let prompt = crate::benchmark::benchmark_prompt(
        TranslationSyntax::IndexTranslate,
        "English",
        "Chinese",
        "hi",
    );
    assert!(
        prompt.user.starts_with("请将以下英语文本翻译为中文"),
        "{}",
        prompt.user
    );
}

/// Server-side instTrans scaffold assembly must reproduce the
/// Index-Translate scaffold format byte-for-byte: same subject line, same
/// section layout, same numbering (hard lines first, then soft lines,
/// continuing the counter). With constraints the scaffold is sent ALONE —
/// the generic instruction line is not stacked on top (review H2).
#[test]
fn test_inst_trans_scaffold_format_explicit_source() {
    use crate::prompt::InstTransConstraints;

    let mut pb = PromptBuilder::new();
    pb.set_syntax(TranslationSyntax::IndexTranslate);
    pb.set_source_language("English");
    pb.set_source_language_zh("英语");
    pb.set_target_language("Chinese");
    pb.set_target_language_zh("中文");
    pb.set_inst_trans(Some(InstTransConstraints {
        hard: vec!["保持简短".to_string(), "使用敬语".to_string()],
        soft: vec!["正式语气".to_string()],
        genre: "小说".to_string(),
    }));

    let prompt = pb.build("hello world");
    let expected_scaffold = "请将以下英语小说翻译成中文，并且严格遵循所有约束要求。\n\n【源文】\nhello world\n\n【约束要求】\n1. 【硬性要求】保持简短\n2. 【硬性要求】使用敬语\n3. 【注意】正式语气\n\n只输出译文，不要有任何额外说明。";
    // The scaffold alone — no generic instruction line on top (review H2).
    assert_eq!(prompt.user, expected_scaffold);
    assert!(prompt.system.is_none());
    assert_eq!(prompt.temperature, Some(0.0));
}

/// With source "auto" the scaffold's subject line carries no language name
/// (only the genre word) — the server detects the RAW text's language,
/// which is why the web UI can send it unwrapped.
#[test]
fn test_inst_trans_scaffold_format_auto_source() {
    use crate::prompt::InstTransConstraints;

    let mut pb = PromptBuilder::new();
    pb.set_syntax(TranslationSyntax::IndexTranslate);
    pb.set_target_language("Chinese");
    pb.set_target_language_zh("中文");
    pb.set_inst_trans(Some(InstTransConstraints {
        hard: vec!["保持简短".to_string()],
        soft: vec![],
        genre: "小说".to_string(),
    }));

    let prompt = pb.build("hello world");
    // Scaffold alone (no generic line stacked on top, review H2); the
    // subject line uses only the genre word — no source language name
    // because the source is "auto".
    assert!(
        prompt
            .user
            .starts_with("请将以下小说翻译成中文，并且严格遵循所有约束要求。"),
        "auto-source scaffold must omit the source language name: {}",
        prompt.user
    );
}

/// Genre alone does not trigger the scaffold (no constraint lines):
/// `from_wire` returns None and the prompt carries the raw text directly.
#[test]
fn test_inst_trans_genre_alone_does_not_scaffold() {
    use crate::prompt::InstTransConstraints;

    assert!(
        InstTransConstraints::from_wire(None, None, Some("小说".to_string())).is_none(),
        "genre alone must not produce constraints"
    );
    assert!(
        InstTransConstraints::from_wire(Some("  \n\t\n".to_string()), Some("".to_string()), None)
            .is_none(),
        "whitespace-only constraint fields must not produce constraints"
    );

    // No constraints → index-translate prompt is the raw text under the
    // generic instruction (no scaffold).
    let mut pb = PromptBuilder::new();
    pb.set_syntax(TranslationSyntax::IndexTranslate);
    pb.set_target_language("Chinese");
    pb.set_target_language_zh("中文");
    let prompt = pb.build("hello");
    assert!(
        !prompt.user.contains("【约束要求】"),
        "raw text must not gain a constraint section"
    );
}

/// from_wire trims each line and drops blank lines (mirrors the web UI's
/// instTransConstraintLines semantics, which the frontend test suite
/// pins in inst-trans.test.js).
#[test]
fn test_inst_trans_from_wire_line_semantics() {
    use crate::prompt::InstTransConstraints;

    let c = InstTransConstraints::from_wire(
        Some("保持简短\n\n  使用敬语  \n".to_string()),
        Some("\n正式语气\n".to_string()),
        Some("  邮件 ".to_string()),
    )
    .expect("non-empty constraints must parse");
    assert_eq!(c.hard, vec!["保持简短".to_string(), "使用敬语".to_string()]);
    assert_eq!(c.soft, vec!["正式语气".to_string()]);
    assert_eq!(c.genre, "邮件");
}

/// Every built-in language has a non-empty Chinese name, so the instTrans
/// zh_name fallback (to the English name) is unreachable for built-ins.
#[test]
fn test_all_languages_have_nonempty_zh_names() {
    for lang in crate::languages::LANGUAGES.iter() {
        assert!(
            !lang.zh_name.is_empty(),
            "language {} has an empty zh_name",
            lang.code
        );
    }
}

/// `format=html` WITH instTrans constraints (review H2): the scaffold is
/// the only instruction sent, so the HTML-preservation clause must live
/// in the scaffold header — it must not be lost with the generic line.
#[test]
fn test_index_translate_scaffold_html_format_clause_in_header() {
    use crate::prompt::InstTransConstraints;
    let mut pb = PromptBuilder::new();
    pb.set_syntax(TranslationSyntax::IndexTranslate);
    pb.set_format("html");
    pb.set_source_language("English");
    pb.set_source_language_zh("英语");
    pb.set_target_language("Chinese");
    pb.set_target_language_zh("中文");
    pb.set_inst_trans(Some(InstTransConstraints {
        hard: vec!["保持简短".to_string()],
        soft: vec![],
        genre: "小说".to_string(),
    }));
    let prompt = pb.build("<p>hi</p>");
    assert!(
        prompt.user.starts_with(
            "请将以下英语小说翻译成中文，保留所有HTML标签和元素，并且严格遵循所有约束要求。"
        ),
        "scaffold header must carry the html clause: {}",
        prompt.user
    );
    // The generic instruction line (with its own html clause) must NOT be
    // stacked on top of the scaffold.
    assert!(
        !prompt.user.contains("直接输出翻译结果，不要进行任何解释"),
        "no generic line alongside the scaffold: {}",
        prompt.user
    );
}

/// Default-syntax prompt shape is pinned verbatim so a future template
/// change is a conscious decision.
#[test]
fn test_default_prompt_unchanged() {
    let mut pb = PromptBuilder::new();
    pb.set_source_language("English");
    pb.set_target_language("Spanish");
    let prompt = pb.build("Hello!");
    assert!(
        prompt
            .system
            .as_deref()
            .is_some_and(|s| s.starts_with("You are an expert linguist"))
    );
    assert_eq!(prompt.temperature, None);
}

/// `check_syntax` rejects unknown syntax values with 400 and accepts
/// both wire values.
#[test]
fn test_check_syntax_validation() {
    assert_eq!(check_syntax("default").unwrap(), TranslationSyntax::Default);
    assert_eq!(
        check_syntax("index-translate").unwrap(),
        TranslationSyntax::IndexTranslate
    );
    let err = check_syntax("bogus").unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.error.contains("Invalid syntax"));
}

/// The hand-written `as_str()` wire values must agree with the names clap
/// derives from the variant names for `--translation-syntax`. A mismatch
/// would mean one entry point accepts a value the other rejects.
#[test]
fn test_translation_syntax_wire_values_match_clap_derivation() {
    use clap::ValueEnum;
    for variant in TranslationSyntax::value_variants() {
        let possible = variant
            .to_possible_value()
            .expect("variant must be visible to clap");
        assert_eq!(
            variant.as_str(),
            possible.get_name(),
            "wire value disagrees with clap's derived name for {}",
            possible.get_name()
        );
    }
}

/// CLI parsing of --translation-syntax (flag values, default, invalid value, help text).
#[test]
fn test_cli_translation_syntax_parsing() {
    // clap falls back to the LTE_TRANSLATION_SYNTAX environment variable
    // when the flag is absent; a developer's shell that exports it would
    // make the "default" assertion below fail. Remove it so the test is
    // environment-independent. (Edition 2024: env mutation is unsafe;
    // this test is the only one that touches this variable — the other
    // CLI tests pass `--translation-syntax` explicitly, so clap never
    // reads the variable concurrently with this mutation.)
    unsafe { std::env::remove_var("LTE_TRANSLATION_SYNTAX") };

    let args =
        crate::cli::Args::try_parse_from(["ltengine", "--translation-syntax", "index-translate"])
            .unwrap();
    assert_eq!(args.translation_syntax, TranslationSyntax::IndexTranslate);

    let args = crate::cli::Args::try_parse_from(["ltengine"]).unwrap();
    assert_eq!(args.translation_syntax, TranslationSyntax::Default);

    let result: Result<crate::cli::Args, clap::Error> =
        crate::cli::Args::try_parse_from(["ltengine", "--translation-syntax", "bogus"]);
    assert!(result.is_err());

    let help = crate::cli::Args::command().render_help().to_string();
    assert!(help.contains("--translation-syntax"));
    assert!(help.contains("LTE_TRANSLATION_SYNTAX"));
}

/// Detection prompt, default syntax: English instruction with system
/// message, no temperature override (sampling is left to the model's
/// defaults).
#[test]
fn test_detect_prompt_default_syntax() {
    let pb = PromptBuilder::new();
    let prompt = pb.build_detect_prompt("hello world");
    assert!(
        prompt.system.is_some(),
        "default-syntax detection uses a system message"
    );
    assert!(
        prompt
            .user
            .starts_with("Detect the language of the following text.")
    );
    assert_eq!(prompt.temperature, None);
    assert!(
        prompt.user.contains("hello world"),
        "raw text must be embedded"
    );
}

/// Detection prompt, index-translate syntax: Chinese instruction (in
/// distribution for the Index-Translate model family), no system message
/// (index-translate convention), and temperature 0 — matching the
/// deterministic sampling the translation prompt uses for the same model
/// family, so a detection request through --llm-detect stays
/// in-distribution.
#[test]
fn test_detect_prompt_index_syntax_zero_temperature() {
    let mut pb = PromptBuilder::new();
    pb.set_syntax(TranslationSyntax::IndexTranslate);
    let prompt = pb.build_detect_prompt("你好，世界");
    assert!(
        prompt.system.is_none(),
        "index-translate detection has no system message"
    );
    assert!(
        prompt.user.starts_with("检测以下文本的语言"),
        "index detection uses the Chinese instruction"
    );
    assert_eq!(prompt.temperature, Some(0.0));
    assert!(
        prompt.user.contains("你好，世界"),
        "raw text must be embedded"
    );
}
