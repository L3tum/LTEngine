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

#[derive(Serialize)]
pub struct Language {
    pub code: &'static str,
    pub name: &'static str,
    pub targets: &'static [&'static str],

    #[serde(skip)]
    pub lang_detect: Option<&'static Lang>,

    #[serde(skip)]
    pub internal_code: &'static str,

    /// Chinese language name, used by the index-translate prompt syntax.
    #[serde(skip)]
    pub zh_name: &'static str,
}

pub static LANGUAGES: LazyLock<Vec<Language>> = LazyLock::new(|| {
    // ponytail: targets are static for process lifetime; Box::leak is a conscious trade-off
    // to avoid adding dynamic allocation per language lookup at runtime.
    // This leaks ~50 small Vec<&str> allocations permanently, acceptable for a single-shot daemon.
    // To fix: use a separate Lazy<Vec<Language>> with dynamic targets, but adds indirection.
    let eng_name_map: HashMap<&'static str, &'static str> =
        [("Mandarin", "Chinese")].iter().cloned().collect();

    let mut lang_detect_map: HashMap<&'static str, &'static Lang> = HashMap::new();
    for lang in Lang::all() {
        let eng_name = lang.eng_name();
        lang_detect_map.insert(eng_name_map.get(eng_name).unwrap_or(&eng_name), lang);
    }

    LANGS
        .iter()
        .map(|&(code, alias, name, zh_name)| {
            let targets: Vec<&str> = LANGS
                .iter()
                .map(|&(c, a, _, _)| if !a.is_empty() { a } else { c })
                .collect();

            Language {
                code: if !alias.is_empty() { alias } else { code },
                name,
                targets: Box::leak(targets.into_boxed_slice()),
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

pub fn get_language_from_code(code: &str) -> Option<&'static Language> {
    let internal_code = CODE_TO_INTERNAL_CODE_MAP.get(code).copied().unwrap_or(code);
    LANGUAGES_MAP.get(internal_code).map(|v| &**v)
}

#[derive(Clone)]
pub struct LangDetect {
    pub language: &'static Language,
    pub confidence: i32,
    pub detect_time_ms: u64,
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
            })
            .unwrap_or_else(|| {
                // ponytail: silently falling back to English could mask bugs; add a warning
                tracing::warn!(
                    detected = %lang.eng_name(),
                    "whatlang detected a language outside the allowlist, falling back to English"
                );
                LangDetect {
                    language: &LANGUAGES[0],
                    confidence: 0,
                    detect_time_ms: 0,
                }
            })
    } else {
        LangDetect {
            language: &LANGUAGES[0],
            confidence: 0,
            detect_time_ms: 0,
        }
    }
}
