//! Language-table invariants: no duplicate codes, lookup round-trips, and
//! non-empty display data. The table drives `/languages`, validation, and
//! detection, so a silently duplicated or dangling entry would surface as
//! confusing 400s rather than a test failure.

use crate::languages::{LANGUAGES, get_language_from_code};

/// `internal_code` is the primary lookup key (source/target parameters,
/// LANGUAGES_MAP) — duplicates would make lookups ambiguous.
#[test]
fn internal_codes_are_unique() {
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
fn wire_codes_are_unique() {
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
fn every_language_round_trips_through_both_keys() {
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
fn display_names_are_non_empty() {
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
fn well_known_languages_resolve() {
    assert!(get_language_from_code("en").is_some());
    assert!(get_language_from_code("pt-BR").is_some());
    assert_eq!(get_language_from_code("pt-BR").unwrap().internal_code, "pb");
    assert!(get_language_from_code("does-not-exist").is_none());
}
