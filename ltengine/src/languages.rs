//! Static language table and whatlang-based detection.

use serde::Serialize;
use std::collections::HashMap;
use std::sync::LazyLock;
use whatlang::{Detector, Lang};

const LANGS: &[(&str, &str, &str, &str)] = &[
    ("en", "", "English", "英语"),
    ("sq", "", "Albanian", "阿尔巴尼亚语"),
    ("ar", "", "Arabic", "阿拉伯语"),
    ("az", "", "Azerbaijani", "阿塞拜疆语"),
    ("eu", "", "Basque", "巴斯克语"),
    ("bn", "", "Bengali", "孟加拉语"),
    ("bg", "", "Bulgarian", "保加利亚语"),
    ("ca", "", "Catalan", "加泰罗尼亚语"),
    ("zh", "zh-Hans", "Chinese", "中文"),
    ("zt", "zh-Hant", "Chinese (traditional)", "繁体中文"),
    ("cs", "", "Czech", "捷克语"),
    ("da", "", "Danish", "丹麦语"),
    ("nl", "", "Dutch", "荷兰语"),
    ("eo", "", "Esperanto", "世界语"),
    ("et", "", "Estonian", "爱沙尼亚语"),
    ("fi", "", "Finnish", "芬兰语"),
    ("fr", "", "French", "法语"),
    ("gl", "", "Galician", "加利西亚语"),
    ("de", "", "German", "德语"),
    ("el", "", "Greek", "希腊语"),
    ("he", "", "Hebrew", "希伯来语"),
    ("hi", "", "Hindi", "印地语"),
    ("hu", "", "Hungarian", "匈牙利语"),
    ("id", "", "Indonesian", "印尼语"),
    ("ga", "", "Irish", "爱尔兰语"),
    ("it", "", "Italian", "意大利语"),
    ("ja", "", "Japanese", "日语"),
    ("ko", "", "Korean", "韩语"),
    ("lv", "", "Latvian", "拉脱维亚语"),
    ("lt", "", "Lithuanian", "立陶宛语"),
    ("ms", "", "Malay", "马来语"),
    ("nb", "", "Norwegian", "挪威语"),
    ("fa", "", "Persian", "波斯语"),
    ("pl", "", "Polish", "波兰语"),
    ("pt", "", "Portuguese", "葡萄牙语"),
    ("pb", "pt-BR", "Portuguese (Brazil)", "巴西葡萄牙语"),
    ("ro", "", "Romanian", "罗马尼亚语"),
    ("ru", "", "Russian", "俄语"),
    ("sr", "", "Serbian", "塞尔维亚语"),
    ("sk", "", "Slovak", "斯洛伐克语"),
    ("sl", "", "Slovenian", "斯洛文尼亚语"),
    ("es", "", "Spanish", "西班牙语"),
    ("sv", "", "Swedish", "瑞典语"),
    ("tl", "", "Tagalog", "他加禄语"),
    ("th", "", "Thai", "泰语"),
    ("tr", "", "Turkish", "土耳其语"),
    ("uk", "", "Ukrainian", "乌克兰语"),
    ("ur", "", "Urdu", "乌尔都语"),
    ("vi", "", "Vietnamese", "越南语"),
];

/// One supported language in the static [`LANGUAGES`] table.
///
/// `code` is the WIRE code (what the API accepts and reports — an alias
/// like "zh-Hans" or "pt-BR" when one exists, otherwise the same as
/// [`Language::internal_code`]); `internal_code` is the table's own
/// unaliased key ("zh", "en", ...); `targets` is the full set of ALL
/// wire codes embedded in every entry — the LibreTranslate `/languages`
/// wire shape (see `endpoints::get_languages`).
#[derive(Debug, Serialize)]
pub struct Language {
    /// Wire code (the alias code when one exists, e.g. "zh-Hans";
    /// otherwise identical to [`Language::internal_code`]).
    pub code: &'static str,
    /// Human-readable display name (e.g. "Chinese (traditional)").
    pub name: &'static str,
    /// Full set of all wire codes (the LibreTranslate `targets` field —
    /// the complete list for EVERY entry by design).
    pub targets: &'static [&'static str],

    /// The whatlang entry for this language, if whatlang knows it
    /// (used to build the detection allowlist).
    #[serde(skip)]
    pub lang_detect: Option<&'static Lang>,

    /// The table's own key / unaliased language code (e.g. "zh" for
    /// Chinese simplified).
    #[serde(skip)]
    pub internal_code: &'static str,

    /// Chinese language name, used by the index-translate prompt syntax.
    #[serde(skip)]
    pub zh_name: &'static str,
}

/// The static supported-language table (~50 languages), built once at
/// first use. Entry order is canonical: `LANGUAGES[0]` is English, the
/// fallback language for undetectable input.
pub static LANGUAGES: LazyLock<Vec<Language>> = LazyLock::new(|| {
    // `targets` is the SAME list for every entry — the full wire-code list
    // of ALL languages (alias-or-code per language) — so it is built once,
    // Box::leak'd once, and shared across all entries below: one permanent
    // allocation instead of ~50 identical per-entry ones.
    let mut lang_detect_map: HashMap<&'static str, &'static Lang> = HashMap::new();
    for lang in Lang::all() {
        let eng_name = lang.eng_name();
        // Whatlang's `eng_name()` does not use our table's name for three
        // languages — "Mandarin" (ours: "Chinese"), "Bokmal" (ours:
        // "Norwegian"), and "Slovene" (ours: "Slovenian"). Key each under
        // the table's name; a mapping miss drops the language from the
        // detection allowlist, making `source=auto` unable to detect it.
        let key = match eng_name {
            "Mandarin" => "Chinese",
            "Bokmal" => "Norwegian",
            "Slovene" => "Slovenian",
            _ => eng_name,
        };
        lang_detect_map.insert(key, lang);
    }

    // Built once and leaked once, then shared by every entry (a shared
    // reference is `Copy`, so the same slice goes into all ~50 entries).
    let targets: &'static [&'static str] = Box::leak(
        LANGS
            .iter()
            .map(|&(code, alias, _, _)| if alias.is_empty() { code } else { alias })
            .collect::<Vec<&str>>()
            .into_boxed_slice(),
    );

    LANGS
        .iter()
        .map(|&(code, alias, name, zh_name)| {
            let wire_code = if !alias.is_empty() { alias } else { code };
            Language {
                code: wire_code,
                name,
                targets,
                lang_detect: lang_detect_map.get(name).map(|v| &**v),
                internal_code: code,
                zh_name,
            }
        })
        .collect()
});

static LANGUAGES_MAP: LazyLock<HashMap<&'static str, &'static Language>> = LazyLock::new(|| {
    LANGUAGES
        .iter()
        .map(|lang| (lang.internal_code, lang))
        .collect()
});

static CODE_TO_INTERNAL_CODE_MAP: LazyLock<HashMap<&'static str, &'static str>> =
    LazyLock::new(|| {
        LANGUAGES
            .iter()
            .map(|lang| (lang.code, lang.internal_code))
            .collect()
    });

/// Look up a supported language by wire code — an alias code like
/// "zh-Hans" / "pt-BR" or an internal code like "zh" / "en".
///
/// Returns `None` for unsupported codes (callers map that to a
/// "not supported" request error).
pub fn get_language_from_code(code: &str) -> Option<&'static Language> {
    let internal_code = CODE_TO_INTERNAL_CODE_MAP.get(code).copied().unwrap_or(code);
    LANGUAGES_MAP.get(internal_code).map(|v| &**v)
}

/// Match `value` against a language's internal code, wire code, or display
/// name (case-sensitive; fields are tried in the order internal code,
/// wire code, display name — the table's fields never collide across
/// languages, so the order is unobservable for real inputs).
///
/// Benchmark-only (the `benchmark` feature): dataset items reference
/// languages by any of the three identifiers. The LLM-detection response
/// parser uses the [`find_language_by_identifier_ci`] variant instead.
#[cfg(feature = "benchmark")]
pub fn find_language_by_identifier(value: &str) -> Option<&'static Language> {
    LANGUAGES
        .iter()
        .find(|l| l.internal_code == value || l.code == value || l.name == value)
}

/// Case-insensitive variant of [`find_language_by_identifier`] for
/// free-text LLM detection answers: the display name and wire code are
/// compared case-insensitively (ASCII) at comparison time — the lookup
/// runs once per LLM detection answer (a rare path), so comparing the
/// raw `&'static str` fields directly costs nothing worth precomputing.
/// Internal codes are lowercase in the table, so a plain comparison
/// suffices for them. Callers may pass the value pre-lowercased (the
/// LLM-detection parser does) — that is a no-op equivalence, not a
/// requirement.
pub fn find_language_by_identifier_ci(value: &str) -> Option<&'static Language> {
    LANGUAGES.iter().find(|l| {
        l.name.eq_ignore_ascii_case(value)
            || l.internal_code == value
            || l.code.eq_ignore_ascii_case(value)
    })
}

/// The result of a language detection: which language was detected,
/// how confident the detector is, how long detection took, and — when
/// LLM detection (`--llm-detect`) was used — which detector actually
/// produced the result.
///
/// This is an in-process result struct, NOT a wire type: the endpoints
/// that put detection results on the wire (`/detect`, the `/translate`
/// `detectedLanguage` field) shape their JSON manually from these
/// values, omitting `detector` when it is `None` (which keeps the
/// default-mode response shape unchanged). `Serialize` used to be
/// derived for no consumer — nothing ever serialized a `LangDetect`
/// directly — and is gone (with the now-inert `#[serde(...)]` attribute
/// on `detector`).
///
/// Deliberately no `Debug`: it is never logged or printed, so a
/// `Debug` impl would be dead API surface.
#[derive(Clone)]
pub struct LangDetect {
    /// The detected language (an entry of the static [`LANGUAGES`] table).
    pub language: &'static Language,
    /// Confidence scaled to 0-100.
    pub confidence: i32,
    /// Wall-clock milliseconds the detection took (0 until the detector
    /// fills it in).
    pub detect_time_ms: u64,
    /// Which detector produced this result, present only when LLM
    /// detection (`--llm-detect`) was used: `"llm"` when the LLM's
    /// answer parsed successfully, `"llm-fallback"` when the LLM path
    /// failed (provider error, unparseable answer, truncated answer) and
    /// the result came from the whatlang fallback instead. `None` when
    /// detection ran with whatlang directly (the default mode) — the
    /// field is omitted from wire output in that case, keeping the
    /// default-mode response shape byte-identical to before this field
    /// existed.
    pub detector: Option<&'static str>,
}

/// The whatlang detector configured with the project's language allowlist,
/// built ONCE (the allowlist is static for the process lifetime — building
/// it + the detector per call was pure per-request overhead).
static WHATLANG_DETECTOR: LazyLock<Detector> = LazyLock::new(|| {
    let allowlist: Vec<Lang> = LANGUAGES
        .iter()
        .filter_map(|l| l.lang_detect.copied())
        .collect();
    Detector::with_allowlist(allowlist)
});

/// Detect the language of `q` with the shared whatlang detector (the
/// allowlist is the supported-language table).
///
/// `LangDetect::detect_time_ms` is left at 0 here — the detector
/// orchestrators (`WhatlangDetector` / `LlmDetector`) fill in the
/// wall-clock measurement. Undetectable input or a detection outside
/// the allowlist falls back to English (`LANGUAGES[0]`) with zero
/// confidence.
pub fn detect_lang(q: &str) -> LangDetect {
    if let Some(info) = WHATLANG_DETECTOR.detect(q) {
        let lang = info.lang();
        let confidence = info.confidence();

        LANGUAGES
            .iter()
            .find(|l| l.lang_detect == Some(&lang))
            .map(|l| LangDetect {
                language: l,
                confidence: (confidence * 100.0) as i32,
                detect_time_ms: 0, // will be set by the detector
                detector: None,
            })
            .unwrap_or_else(|| {
                tracing::warn!(
                    detected = %lang.eng_name(),
                    "whatlang detected a language outside the allowlist, falling back to English"
                );
                LangDetect {
                    language: &LANGUAGES[0],
                    confidence: 0,
                    detect_time_ms: 0,
                    detector: None,
                }
            })
    } else {
        LangDetect {
            language: &LANGUAGES[0],
            confidence: 0,
            detect_time_ms: 0,
            detector: None,
        }
    }
}
