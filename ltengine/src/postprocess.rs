//! Post-processing of translated text to improve formatting.

/// Result of [`strip_thinking_block`].
#[derive(Debug)]
pub enum StrippedResponse<'a> {
    /// No thinking tags at all — the whole input is the payload,
    /// borrowed from the input unchanged.
    Unchanged(&'a str),
    /// A leading thinking block was removed — the payload is this
    /// (possibly empty) substring of the input, borrowed from the input.
    Stripped(&'a str),
    /// An opening `think` tag without a closing tag — the model was cut
    /// off mid-thought, and the remainder is raw reasoning, not a
    /// translation. Callers should treat this as a failed response.
    Truncated,
}

/// Strip a leading thinking block from a model response.
///
/// The index-translate prompt format uses thinking-model responses; the reference client
/// keeps only the substring after the first closing `think` tag, removes a
/// stray leading opening `think` tag if present, and trims the result.
/// A literal closing tag inside legitimate content truncates the output at
/// the first occurrence — same behavior as the reference client.
///
/// Both payload variants ([`StrippedResponse::Unchanged`] and
/// [`StrippedResponse::Stripped`]) borrow from `text` (no allocation):
/// `Unchanged` is the whole input, `Stripped` is a substring of it.
/// [`StrippedResponse::Truncated`] is the failure case (no payload).
///
/// Documented trade-off: only the EXACT literal tags are
/// recognized. A model-emitted opening-tag variant (uppercase, or a space
/// after `<`) without the exact literal closing tag passes through
/// unstripped — the closing tag is the reliable anchor, and tolerating
/// opening-tag variants would risk over-stripping legitimate user content.
pub fn strip_thinking_block(text: &str) -> StrippedResponse<'_> {
    match text.split_once("</think>") {
        Some((_, rest)) => {
            // `strip_prefix` + `trim` only slice `text`, so the payload can
            // always be borrowed back from the input (no allocation).
            StrippedResponse::Stripped(rest.strip_prefix("<think>").unwrap_or(rest).trim())
        }
        None if text.contains("<think>") => StrippedResponse::Truncated,
        None => StrippedResponse::Unchanged(text),
    }
}

impl<'a> StrippedResponse<'a> {
    /// The usable payload as a borrowed slice:
    /// [`StrippedResponse::Unchanged`] and [`StrippedResponse::Stripped`]
    /// yield the payload, [`StrippedResponse::Truncated`] yields `None`
    /// (a failed response — the caller applies its own failure policy).
    ///
    /// This is the thinking-strip choke point for call sites that only
    /// need the payload text: the benchmark counts `None` as an error
    /// score, and the LLM detector falls back to whatlang. The `/translate`
    /// path deliberately does not use this accessor: its `Truncated`
    /// policy is a 502 response, and it consumes the already-owned
    /// response `String` on `Unchanged` without copying it (see
    /// `translate_one_with_cleanup`).
    pub fn payload(self) -> Option<&'a str> {
        match self {
            StrippedResponse::Unchanged(s) | StrippedResponse::Stripped(s) => Some(s),
            StrippedResponse::Truncated => None,
        }
    }
}

/// Trailing-punctuation character → class mapping. Fullwidth CJK marks
/// count as their ASCII equivalents (`！`/`？`/`，`/`；` as `!`/`?`/`,`/`;`);
/// `。` is its own class.
///
/// Single source of truth for [`punctuation_class`]. Since the instTrans
/// scaffold assembly moved server-side (prompt.rs), this table is the sole
/// authority on trailing-punctuation semantics. The Rust test
/// `test_inst_trans_punctuation_class_table_invariants` pins the table's
/// invariants so a divergence cannot silently change user-visible
/// punctuation.
pub(crate) const PUNCTUATION_CLASSES: &[(char, char)] = &[
    ('!', '!'),
    ('！', '!'),
    ('?', '?'),
    ('？', '?'),
    ('.', '.'),
    (',', ','),
    ('，', ','),
    (';', ';'),
    ('；', ';'),
    ('。', '。'),
];

/// Map a character to its trailing-punctuation class, or `None` for
/// non-punctuation. Derived from [`PUNCTUATION_CLASSES`].
fn punctuation_class(c: char) -> Option<char> {
    PUNCTUATION_CLASSES
        .iter()
        .find(|(ch, _)| *ch == c)
        .map(|(_, class)| *class)
}

/// True when `s` carries no translatable content: only whitespace and
/// the trailing-punctuation marks from [`PUNCTUATION_CLASSES`]. A
/// "translation" that reduces to this (e.g. a lone `。` echoed back
/// because the source ended in one) is degenerate model output and is
/// rejected like an empty response.
pub(crate) fn is_content_free(s: &str) -> bool {
    s.chars()
        .all(|c| c.is_whitespace() || punctuation_class(c).is_some())
}

/// Mirror the source text's casing, punctuation, and capitalization patterns.
/// Adjusts the translation's final punctuation, casing (all-lowercase, all-uppercase),
/// and first-character case to match the source. Trailing punctuation is compared
/// by class (fullwidth `！` matches `!` etc.); when the classes match but the
/// characters differ, the source's character is used.
pub fn improve_formatting(q: &str, translation: &str) -> String {
    let t = translation.trim().to_string();

    if q.is_empty() {
        return String::new();
    }

    if t.is_empty() {
        return q.to_owned();
    }

    let q_last_char = q.chars().next_back().unwrap();
    let mut result = t;

    let last_class = |s: &str| s.chars().next_back().and_then(punctuation_class);
    if let Some(qc) = punctuation_class(q_last_char) {
        // Peel trailing punctuation marks whose class differs from the
        // source's (model output can stack two marks, e.g. 你好！。),
        // stopping at the first mark of the source's class.
        while last_class(&result).is_some_and(|tc| tc != qc) {
            result.pop();
        }
        match last_class(&result) {
            // Same class remains; replace a different character of it
            // (e.g. ！ vs !). Leave an identical character as-is.
            Some(_) => {
                if result.chars().next_back().unwrap() != q_last_char {
                    result.pop();
                    result.push(q_last_char);
                }
            }
            // The last character is not (or no longer) punctuation:
            // append the source's mark.
            None => result.push(q_last_char),
        }
    } else {
        // Source has no trailing punctuation: drop any the model added.
        while last_class(&result).is_some() {
            result.pop();
        }
    }

    // Case mirroring considers alphabetic characters only: whitespace (and
    // digits/punctuation) is neither case, so a plain `all(is_lowercase)`
    // would fail on any source containing a space. Streaming fold — no
    // per-character `Vec` allocation.
    let (has_alpha, all_lower, all_upper) = q.chars().fold(
        (false, true, true),
        |(has_alpha, all_lower, all_upper), c| {
            if c.is_alphabetic() {
                (
                    true,
                    all_lower && c.is_lowercase(),
                    all_upper && c.is_uppercase(),
                )
            } else {
                (has_alpha, all_lower, all_upper)
            }
        },
    );
    // A source cannot be all-lowercase AND all-uppercase at once (it has
    // alphabetic characters), so at most ONE transform applies. Apply it
    // in a single pass that allocates the final String ONCE (the previous
    // `str::to_lowercase`/`str::to_uppercase` each allocated a new full
    // String); mapping each char through `char::to_lowercase`/
    // `char::to_uppercase` produces byte-identical output — the `str`
    // methods are exactly that char-wise mapping.
    let to_lower = has_alpha && all_lower;
    let to_upper = has_alpha && all_upper;
    if to_lower || to_upper {
        let mut transformed = String::with_capacity(result.len());
        for c in result.chars() {
            if to_lower {
                transformed.extend(c.to_lowercase());
            } else {
                transformed.extend(c.to_uppercase());
            }
        }
        result = transformed;
    }

    if let (Some(q0), Some(r0)) = (q.chars().next(), result.chars().next()) {
        if q0.is_lowercase() && r0.is_uppercase() {
            result.replace_range(0..r0.len_utf8(), &r0.to_lowercase().to_string());
        } else if q0.is_uppercase() && r0.is_lowercase() {
            result.replace_range(0..r0.len_utf8(), &r0.to_uppercase().to_string());
        }
    }

    // The trailing trim cannot actually change this string (it was
    // trimmed on entry and only punctuation was added since), so the
    // length check usually skips the final full-string copy; when it does
    // change, allocate exactly once.
    let trimmed = result.trim();
    if trimmed.len() == result.len() {
        result
    } else {
        trimmed.to_string()
    }
}
