//! Prompt assembly for the translation backend.
//!
//! [`PromptBuilder`] renders the system/user prompt pair (including the
//! Index-Translate instruction scaffold) and [`TranslationSyntax`] carries
//! the per-syntax behavior every request layer consults.

use std::borrow::Cow;

use clap::ValueEnum;

/// Prompt format ("translation syntax") used when talking to the backend.
///
/// **Per-syntax behavior lookup.** All request layers read their
/// syntax-specific behavior from the methods on this enum instead of ad-hoc
/// `syntax == TranslationSyntax::IndexTranslate` comparisons at each call
/// site:
/// * prompt dispatch in [`PromptBuilder::build`] and `inst_trans_*` field
///   validation in the `/translate` handler — [`TranslationSyntax::is_index_translate`],
/// * the same-language identity short-circuit in `translate_one_with_cleanup`
///   — [`TranslationSyntax::same_language_is_identity`],
/// * thinking-block stripping in the translation path
///   (`translate_one_with_cleanup`) and in the benchmark —
///   [`TranslationSyntax::strips_thinking_block`].
///
/// With exactly two variants each method is a single-bit decision, so this
/// indirection is a convention, not a behavior difference: it keeps the
/// call sites readable and makes a hypothetical third syntax a matter of
/// filling in these arms in one place.
///
/// The LLM language detector strips thinking blocks unconditionally (it has
/// no syntax context; behavior depends on the model family).
/// Adding a new model family = adding a variant here plus the new arms in
/// those methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
pub enum TranslationSyntax {
    /// LTEngine's default English prompt format.
    #[default]
    Default,
    /// Prompt format used by the bilibili "Index-Translate" model family
    /// (IndexTeam/Index-Translate-2B): Chinese instruction, no system
    /// message, temperature 0, and a leading thinking block stripped from
    /// the response (the text after the first closing `think` tag).
    IndexTranslate,
}

impl TranslationSyntax {
    /// The wire value used for CLI args and the per-request `syntax` field.
    pub fn as_str(&self) -> &'static str {
        match self {
            TranslationSyntax::Default => "default",
            TranslationSyntax::IndexTranslate => "index-translate",
        }
    }

    /// Whether this syntax uses the Index-Translate prompt format (Chinese
    /// instruction, no system message, temperature 0). The dispatch point
    /// for prompt building and `inst_trans_*` field validation.
    pub const fn is_index_translate(self) -> bool {
        matches!(self, TranslationSyntax::IndexTranslate)
    }

    /// A same-language request (source == target) is an identity operation:
    /// the input is echoed back without a backend call. Index-translate
    /// requests are constrained rewrites even when source == target (e.g.
    /// zh → zh with style constraints), so they must reach the backend.
    pub const fn same_language_is_identity(self) -> bool {
        matches!(self, TranslationSyntax::Default)
    }

    /// Backend responses may prepend a thinking block that must be stripped
    /// before the cleanup pipeline. An opening tag without a closing tag
    /// means the response was truncated mid-thought and the request fails
    /// (502) instead of returning raw reasoning.
    pub const fn strips_thinking_block(self) -> bool {
        matches!(self, TranslationSyntax::IndexTranslate)
    }
}

/// Structured instTrans constraints (bilibili Index-Translate constrained
/// translation).
///
/// Parsed from the request's `inst_trans_hard` / `inst_trans_soft` /
/// `inst_trans_genre` fields (one constraint per line, blank lines
/// dropped) and assembled server-side into the Chinese instruction
/// scaffold in [`PromptBuilder::build_index_translate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstTransConstraints {
    /// 硬性要求 lines.
    pub hard: Vec<String>,
    /// 注意 lines.
    pub soft: Vec<String>,
    /// 文体; never empty (defaults to "文本").
    pub genre: String,
}

impl InstTransConstraints {
    /// Parse the wire fields into constraint lines.
    ///
    /// Returns `None` when there is nothing to constrain: both hard and
    /// soft are absent or blank. A genre alone does not trigger the
    /// scaffold — an `inst_trans_genre` sent without constraint lines is
    /// simply ignored (no scaffold is assembled and nothing is rejected
    /// or warned about).
    pub fn from_wire(
        hard: Option<String>,
        soft: Option<String>,
        genre: Option<String>,
    ) -> Option<InstTransConstraints> {
        let lines = |v: Option<String>| -> Vec<String> {
            v.map(|s| {
                s.lines()
                    .map(|l| l.trim().to_string())
                    .filter(|l| !l.is_empty())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default()
        };
        let hard = lines(hard);
        let soft = lines(soft);
        if hard.is_empty() && soft.is_empty() {
            return None;
        }
        let genre = genre
            .map(|g| g.trim().to_string())
            .filter(|g| !g.is_empty())
            .unwrap_or_else(|| "文本".to_string());
        Some(InstTransConstraints { hard, soft, genre })
    }
}

impl std::fmt::Display for TranslationSyntax {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Builds system/user prompt pairs for translation requests.
#[derive(Debug, Clone)]
pub struct PromptBuilder {
    source_language: &'static str,
    source_language_zh: Option<&'static str>,
    target_language: &'static str,
    target_language_zh: Option<&'static str>,
    format: String,
    tone: Option<String>,
    syntax: TranslationSyntax,
    /// Server-side instTrans constraints (index-translate syntax only).
    inst_trans: Option<InstTransConstraints>,
}

/// A fully rendered prompt pair to send to the backend.
#[derive(Debug, Clone)]
pub struct Prompt {
    /// System message content; `None` omits the system message from the
    /// request entirely (the index-translate syntax sends no system
    /// message). `Cow` so the static base prompt can be BORROWED instead
    /// of re-allocated on every `PromptBuilder::build` call (the tone
    /// arm is the only system-prompt allocation).
    pub system: Option<Cow<'static, str>>,
    /// User message content.
    pub user: String,
    /// Sampling temperature to send to the backend; `None` omits the field
    /// from the request. Invariant today: the only value ever set is
    /// `Some(0.0)` (the index-translate syntax pins deterministic output;
    /// every other prompt omits the field entirely). `Option` keeps the
    /// wire shape honest rather than inventing a sentinel value.
    pub temperature: Option<f32>,
    /// The syntax this prompt was assembled for. Carried on the prompt so
    /// post-processing can branch on the prompt's own syntax instead of a
    /// parameter threaded in parallel through the call chain.
    pub syntax: TranslationSyntax,
}

impl PromptBuilder {
    /// Create a new builder with default values (auto source, English target,
    /// text format, default syntax).
    pub fn new() -> PromptBuilder {
        PromptBuilder {
            source_language: "auto",
            source_language_zh: None,
            target_language: "English",
            target_language_zh: None,
            format: "text".to_string(),
            tone: None,
            syntax: TranslationSyntax::default(),
            inst_trans: None,
        }
    }

    /// Set the tone instruction ("formal", "informal", or "neutral";
    /// `None` leaves the system prompt unmodified). The index-translate
    /// syntax ignores tone.
    pub fn set_tone(&mut self, tone: Option<&str>) -> &mut PromptBuilder {
        self.tone = tone.map(|s| s.to_string());
        self
    }

    /// Set the output format ("text" or "html"; html additionally
    /// instructs the model to preserve HTML tags/elements).
    pub fn set_format(&mut self, format: &str) -> &mut PromptBuilder {
        self.format = format.to_string();
        self
    }

    /// Set the translation syntax (prompt format) used when building prompts.
    pub fn set_syntax(&mut self, syntax: TranslationSyntax) -> &mut PromptBuilder {
        self.syntax = syntax;
        self
    }

    /// Set the instTrans constraints (index-translate syntax only; ignored
    /// by other syntaxes).
    pub fn set_inst_trans(&mut self, c: Option<InstTransConstraints>) -> &mut PromptBuilder {
        self.inst_trans = c;
        self
    }

    /// Set the English name of the source language ("auto" for auto-detection).
    pub fn set_source_language(&mut self, s: &'static str) -> &mut PromptBuilder {
        self.source_language = s;
        self
    }

    /// Set the Chinese name of the source language (used by index-translate syntax).
    pub fn set_source_language_zh(&mut self, s: &'static str) -> &mut PromptBuilder {
        self.source_language_zh = Some(s);
        self
    }

    /// Set the English name of the target language.
    pub fn set_target_language(&mut self, t: &'static str) -> &mut PromptBuilder {
        self.target_language = t;
        self
    }

    /// Set the Chinese name of the target language (used by index-translate syntax).
    pub fn set_target_language_zh(&mut self, t: &'static str) -> &mut PromptBuilder {
        self.target_language_zh = Some(t);
        self
    }

    /// Build the final prompt.
    pub fn build(&self, q: &str) -> Prompt {
        if self.syntax.is_index_translate() {
            return self.build_index_translate(q);
        }

        let base_system = if self.format == "html" {
            "You are an expert linguist, specializing in translation. You are able to capture the nuances of the languages you translate. You pay attention to masculine/feminine/plural and proper use of articles and grammar. You always provide natural sounding translations that fully preserve the meaning of the original text. You never provide explanations for your work. You must preserve all HTML tags and elements in the translation. You always answer with the translated text and nothing else."
        } else {
            "You are an expert linguist, specializing in translation. You are able to capture the nuances of the languages you translate. You pay attention to masculine/feminine/plural and proper use of articles and grammar. You always provide natural sounding translations that fully preserve the meaning of the original text. You never provide explanations for your work. You always answer with the translated text and nothing else."
        };

        // Hardcoded tone instructions; a lookup map if more tones needed
        let tone_instruction = match self.tone.as_deref() {
            Some("formal") => "Translate in a formal, professional style.",
            Some("informal") => "Translate in a casual, colloquial style.",
            Some("neutral") | None => "",
            _ => "",
        };

        // Without a tone instruction the system prompt is the base text
        // verbatim (no trailing space from an empty concatenation) — and
        // borrowed from the `'static` base instead of re-allocated on
        // every build (the tone arm is the only system-prompt allocation).
        let system = if tone_instruction.is_empty() {
            Cow::Borrowed(base_system)
        } else {
            Cow::Owned(format!("{} {}", base_system, tone_instruction))
        };

        // `format!` already returns an owned `String`: the historical
        // trailing `.to_string()` here CLONED the whole assembled prompt
        // on every call (per chunk on the hot path) for no reason.
        let user = if self.source_language == "auto" {
            format!(
                "Translate the text below to {}.\n\nText: {}\n\n{}:\n",
                self.target_language, q, self.target_language
            )
        } else {
            format!(
                "Translate the text below from {} to {}.\n\n{}: {}\n\n{}:\n",
                self.source_language,
                self.target_language,
                self.source_language,
                q,
                self.target_language
            )
        };

        Prompt {
            system: Some(system),
            user,
            temperature: None,
            syntax: self.syntax,
        }
    }

    /// Build the prompt pair for the Index-Translate syntax (bilibili
    /// "Index-Translate" model family). No system message is sent (it is
    /// omitted from the request), temperature is 0, and `tone` is
    /// intentionally ignored in this mode. If the Chinese language names
    /// were not set via `set_source_language_zh` / `set_target_language_zh`,
    /// the English names are used as a fallback (the built-in language table
    /// always provides Chinese names, so this only affects custom builder
    /// usage).
    ///
    /// Composition semantics (matches the upstream reference client, which
    /// sends exactly one instruction source):
    /// - Without constraints: the generic instruction line plus `q` verbatim
    ///   beneath it.
    /// - With instTrans constraints: the constraint scaffold ALONE — the
    ///   scaffold's own subject line (`请将以下…翻译成…，并且严格遵循所有
    ///   约束要求。`) replaces the generic instruction line, which upstream
    ///   never stacks on top of the scaffold.
    fn build_index_translate(&self, q: &str) -> Prompt {
        // Fall back to the English names if the Chinese names were not set.
        let zh_target = self.target_language_zh.unwrap_or(self.target_language);
        let html_clause = if self.format == "html" {
            "保留所有HTML标签和元素，"
        } else {
            ""
        };

        let instruction = if self.source_language == "auto" {
            format!(
                "请将以下文本翻译为{}，{}直接输出翻译结果，不要进行任何解释。",
                zh_target, html_clause
            )
        } else {
            let zh_source = self.source_language_zh.unwrap_or(self.source_language);
            format!(
                "请将以下{}文本翻译为{}，{}直接输出翻译结果，不要进行任何解释。",
                zh_source, zh_target, html_clause
            )
        };

        let user = match &self.inst_trans {
            // Constrained: the scaffold alone (its subject line carries the
            // instruction, HTML clause included). Stacking the generic line
            // on top would put the prompt out of the model family's
            // training distribution on the flagship path.
            Some(c) => self.build_inst_trans_scaffold(c, q),
            // Unconstrained: generic instruction line + raw text.
            None => format!("{}\n\n{}", instruction, q),
        };

        Prompt {
            system: None,
            user,
            temperature: Some(0.0),
            syntax: TranslationSyntax::IndexTranslate,
        }
    }

    /// Assemble the instTrans constrained-translation scaffold in the
    /// format the Index-Translate model family expects:
    ///
    /// ```text
    /// 请将以下<source><genre>翻译成<targetZh>[，保留所有HTML标签和元素]，并且严格遵循所有约束要求。
    ///
    /// 【源文】
    /// <text>
    ///
    /// 【约束要求】
    /// 1. 【硬性要求】<line>
    /// 2. 【注意】<line>
    ///
    /// 只输出译文，不要有任何额外说明。
    /// ```
    ///
    /// The HTML clause appears only with `format=html`; there the scaffold
    /// is the complete instruction (the generic line is not sent), so the
    /// clause must live in the header to keep the behavior.
    ///
    /// With an explicit source the subject line reads e.g. 英语文本 (or
    /// 英语邮件 with a genre); with source "auto" there is no language
    /// name, so only the genre word is used.
    fn build_inst_trans_scaffold(&self, c: &InstTransConstraints, q: &str) -> String {
        let target_zh = self.target_language_zh.unwrap_or(self.target_language);
        let subject = if self.source_language == "auto" {
            c.genre.clone()
        } else {
            let source_zh = self.source_language_zh.unwrap_or(self.source_language);
            format!("{}{}", source_zh, c.genre)
        };
        // With format=html the scaffold is the ONLY instruction sent (the
        // generic line is not stacked on top), so the HTML-preservation
        // clause moves into the scaffold header to keep the behavior.
        let html_clause = if self.format == "html" {
            "保留所有HTML标签和元素，"
        } else {
            ""
        };

        let mut lines = vec![
            format!(
                "请将以下{}翻译成{}，{}并且严格遵循所有约束要求。",
                subject, target_zh, html_clause
            ),
            String::new(),
            "【源文】".to_string(),
            q.to_string(),
            String::new(),
            "【约束要求】".to_string(),
        ];
        let mut n = 1;
        for line in &c.hard {
            lines.push(format!("{}. 【硬性要求】{}", n, line));
            n += 1;
        }
        for line in &c.soft {
            lines.push(format!("{}. 【注意】{}", n, line));
            n += 1;
        }
        lines.push(String::new());
        lines.push("只输出译文，不要有任何额外说明。".to_string());
        lines.join("\n")
    }

    /// Build a detection prompt for LLM-based language detection.
    ///
    /// The instruction is syntax-aware so it stays in-distribution for the
    /// model family being used: the English instruction (with system
    /// message) for default-syntax models, and a Chinese instruction (no
    /// system message, matching the index-translate convention) for the
    /// Index-Translate model family, which is tuned on Chinese
    /// instructions. The `<language> <score>` answer format is the same in
    /// both, so parsing is unaffected.
    pub fn build_detect_prompt(&self, text: &str) -> Prompt {
        let (system, user) = if self.syntax.is_index_translate() {
            (
                None,
                format!(
                    "检测以下文本的语言。仅输出语言名称或代码（例如 English, French, de, en）以及 0 到 100 的置信度分数，不要输出解释、理由或任何其他文本。格式：<language> <score>\n\n文本：{}",
                    text
                ),
            )
        } else {
            (
                Some(Cow::Borrowed(
                    "You are a language detector. Output ONLY the detected language name or code and a confidence score from 0 to 100. Do not provide explanations, reasoning, or any other text.",
                )),
                format!(
                    "Detect the language of the following text. Respond with the language name or code (e.g. English, French, de, en) followed by a confidence score from 0 to 100. Use this format: <language> <score>\n\nText: {}",
                    text
                ),
            )
        };

        Prompt {
            system,
            user,
            // Index-Translate models are sampled deterministically for
            // translation (temperature 0); detection goes through the
            // same model family, so keep it in-distribution.
            temperature: if self.syntax.is_index_translate() {
                Some(0.0)
            } else {
                None
            },
            syntax: self.syntax,
        }
    }
}
