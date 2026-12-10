//! Language-table invariants: no duplicate codes, lookup round-trips,
//! non-empty display data, and the whatlang allowlist name mapping that
//! keeps every supported language detectable via `source=auto`. The
//! table drives `/languages`, validation, and detection, so a silently
//! duplicated or dangling entry would surface as confusing 400s rather
//! than a test failure.

use crate::languages::{LANGUAGES, find_language_by_identifier_ci, get_language_from_code};
use whatlang::Lang;

/// `internal_code` is the primary lookup key (source/target parameters,
/// LANGUAGES_MAP) — duplicates would make lookups ambiguous.
#[test]
fn test_internal_codes_are_unique() {
    let mut seen = std::collections::HashSet::new();
    for lang in LANGUAGES.iter() {
        assert!(
            seen.insert(lang.internal_code),
            "duplicate internal_code '{}'",
            lang.internal_code
        );
    }
}

/// The wire-facing `code` (alias when set, e.g. "pt-BR") is the secondary
/// lookup key — duplicates would make CODE_TO_INTERNAL_CODE_MAP lose an
/// entry (HashMap insert overwrite) and silently break lookups.
#[test]
fn test_wire_codes_are_unique() {
    let mut seen = std::collections::HashSet::new();
    for lang in LANGUAGES.iter() {
        assert!(
            seen.insert(lang.code),
            "duplicate wire code '{}' (HashMap insert would overwrite)",
            lang.code
        );
    }
}

/// Every language resolves through BOTH lookup keys and comes back as
/// itself (round-trip through get_language_from_code).
#[test]
fn test_every_language_round_trips_through_both_keys() {
    for lang in LANGUAGES.iter() {
        assert!(
            get_language_from_code(lang.internal_code).is_some(),
            "internal_code '{}' does not resolve",
            lang.internal_code
        );
        assert!(
            get_language_from_code(lang.code).is_some(),
            "wire code '{}' does not resolve",
            lang.code
        );
    }
}

/// Display data is never blank (the frontend settings page and the index-
/// translate scaffold render name + zh_name directly).
#[test]
fn test_display_names_are_non_empty() {
    for lang in LANGUAGES.iter() {
        assert!(
            !lang.name.is_empty(),
            "blank name for '{}'",
            lang.internal_code
        );
        assert!(
            !lang.zh_name.is_empty(),
            "blank zh_name for '{}'",
            lang.internal_code
        );
    }
}

/// Spot-checks that well-known entries exist with their alias codes
/// (guards against a data edit dropping a language or its alias).
#[test]
fn test_well_known_languages_resolve() {
    assert!(get_language_from_code("en").is_some());
    assert!(get_language_from_code("pt-BR").is_some());
    assert_eq!(get_language_from_code("pt-BR").unwrap().internal_code, "pb");
    assert!(get_language_from_code("does-not-exist").is_none());
}

/// Whatlang allowlist name-mapping pin: whatlang's `eng_name()` does not
/// name three of our languages in our table's words — "Mandarin" is our
/// "Chinese", "Bokmal" our "Norwegian", "Slovene" our "Slovenian" — so
/// building `lang_detect_map` must remap each onto its table name. A
/// miss drops the language out of the whatlang allowlist entirely, making
/// `source=auto` unable to detect it (this was a real bug: Norwegian and
/// Slovenian were undetectable until the mapping covered them).
#[test]
fn test_whatlang_allowlist_mapping_pins_norwegian_slovenian_chinese() {
    let norwegian = LANGUAGES.iter().find(|l| l.internal_code == "nb").unwrap();
    let slovenian = LANGUAGES.iter().find(|l| l.internal_code == "sl").unwrap();
    let chinese = LANGUAGES.iter().find(|l| l.internal_code == "zh").unwrap();
    assert_eq!(
        norwegian.lang_detect,
        Some(&Lang::Nob),
        "Norwegian ('nb') must be keyed under whatlang's 'Bokmal' name"
    );
    assert_eq!(
        slovenian.lang_detect,
        Some(&Lang::Slv),
        "Slovenian ('sl') must be keyed under whatlang's 'Slovene' name"
    );
    assert_eq!(
        chinese.lang_detect,
        Some(&Lang::Cmn),
        "Chinese ('zh') must be keyed under whatlang's 'Mandarin' name"
    );
}

/// `find_language_by_identifier_ci` regression: a mixed-case display
/// name, an internal code, and a mixed-case alias wire code must all
/// resolve — this pins the case-insensitive comparison against the raw
/// `name`/`code` fields (a regression to exact-match comparison would
/// break the mixed-case lookups, a wrong field or value would break the
/// rest). The LLM-detection response parser calls this per LLM answer,
/// so the no-match path must keep resolving the same set.
#[test]
fn test_find_language_by_identifier_ci_is_case_insensitive() {
    assert_eq!(
        find_language_by_identifier_ci("English")
            .unwrap()
            .internal_code,
        "en",
        "display name must match case-insensitively"
    );
    assert_eq!(
        find_language_by_identifier_ci("es").unwrap().internal_code,
        "es",
        "internal code must match"
    );
    assert_eq!(
        find_language_by_identifier_ci("Pt-Br")
            .unwrap()
            .internal_code,
        "pb",
        "alias wire code must match case-insensitively"
    );
    assert!(
        find_language_by_identifier_ci("Klingon").is_none(),
        "unknown identifier must not match"
    );
}

/// `targets` is the full wire-code list of ALL languages (alias-or-code
/// per LANGS entry) shared by EVERY entry — built once, leaked once.
/// This pins both halves of that one-leak/share design: the value (every
/// entry carries the complete list, not a per-entry subset) and the
/// backing allocation (pointer identity across all entries — a
/// regression back to per-entry `Vec<&str>`s would give every entry its
/// own allocation and fail the pointer check even if the values match).
#[test]
fn test_targets_is_one_shared_full_wire_code_list() {
    // The full wire-code list in LANGS order: LANGUAGES keeps table
    // order and each entry's `code` is exactly its alias-or-code wire
    // code, so the table itself yields the expected list (no hardcoded
    // length — the assertion tracks however many rows the table has).
    let full_list: Vec<&'static str> = LANGUAGES.iter().map(|l| l.code).collect();

    let shared_ptr = LANGUAGES[0].targets as *const [&'static str];
    for (i, lang) in LANGUAGES.iter().enumerate() {
        assert_eq!(
            lang.targets,
            &full_list[..],
            "entry {i} ('{}') targets must equal the full wire-code list of ALL languages",
            lang.internal_code
        );
        assert_eq!(
            lang.targets as *const [&'static str], shared_ptr,
            "entry {i} ('{}') has its own targets allocation — the list must be built once and shared",
            lang.internal_code
        );
    }
}

// =====================================================================
// `detect_lang` (languages.rs): the whatlang allowlist name mapping must
// let `source=auto` actually detect Norwegian/Slovenian, and the two
// fallback branches — whatlang returns a language that is NOT in the
// supported table (out-of-allowlist branch), or fails to return any
// script at all (undetectable branch) — must fall back to English
// (`LANGUAGES[0]`) with zero confidence instead of panicking or
// inventing a table entry.
// =====================================================================

/// Behavioral consequence of the allowlist name-mapping fix: `source=auto`
/// (whatlang with the table's allowlist) must now actually be able to
/// detect Norwegian and Slovenian — before the fix both were missing from
/// the allowlist and every detection of them fell back to English with
/// confidence 0. whatlang is heuristic, so the samples are unambiguous
/// single-language sentences kept stable on purpose; if a future whatlang
/// upgrade stops detecting one, pick a clearer sentence rather than
/// weakening the assertion.
#[test]
fn test_detect_lang_detects_norwegian_and_slovenian() {
    let d = crate::languages::detect_lang("Jeg heter Ola og jeg bor i Oslo.");
    assert_eq!(
        d.language.name, "Norwegian",
        "Norwegian text must detect as Norwegian (previously always fell back to English)"
    );
    assert!(
        d.confidence > 0,
        "Norwegian detection must carry positive confidence (got {})",
        d.confidence
    );

    let d = crate::languages::detect_lang("Ljubljana je glavno mesto Slovenije.");
    assert_eq!(
        d.language.name, "Slovenian",
        "Slovenian text must detect as Slovenian (previously always fell back to English)"
    );
    assert!(
        d.confidence > 0,
        "Slovenian detection must carry positive confidence (got {})",
        d.confidence
    );
}

/// Out-of-allowlist branch: whatlang detects GEORGIAN for Georgian-script
/// text (the Georgian script deterministically maps to `Lang::Kat`,
/// bypassing whatlang's own allowlist filtering), but Georgian is not in
/// the supported-language table — so `detect_lang` must take the
/// "detected language outside the allowlist" fallback: English
/// (`LANGUAGES[0]`) with confidence 0.
#[test]
fn test_detect_lang_out_of_allowlist_falls_back_to_english() {
    let d = crate::languages::detect_lang("სამი წლიდან");
    assert_eq!(
        d.language.internal_code, "en",
        "out-of-allowlist detection (Georgian is unsupported) must fall back to LANGUAGES[0] (English)"
    );
    assert_eq!(
        d.confidence, 0,
        "the out-of-allowlist fallback must carry zero confidence"
    );
    assert!(
        d.detector.is_none(),
        "whatlang results never carry a detector tag"
    );
}

/// Undetectable branch: text that whatlang cannot assign to any script
/// (the empty string) must take the `detect(text) == None` fallback —
/// the same observable shape (English, confidence 0), pinning that this
/// branch does not panic or produce a spurious language.
#[test]
fn test_detect_lang_undetectable_input_falls_back_to_english() {
    let d = crate::languages::detect_lang("");
    assert_eq!(d.language.internal_code, "en");
    assert_eq!(d.confidence, 0);
}
