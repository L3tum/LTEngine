//! Thinking-block stripping and formatting/punctuation post-processing.

/// `strip_thinking_block` arms: no tags (Unchanged), a closed block
/// (Stripped payload), and an unclosed block (Truncated).
#[test]
fn test_strip_thinking_block() {
    use crate::postprocess::StrippedResponse;
    let open = "\u{3c}think\u{3e}";
    let close = "\u{3c}/think\u{3e}";
    // Thinking block is stripped, remainder kept.
    assert!(matches!(
        crate::postprocess::strip_thinking_block(&format!("{open}reasoning{close}hi there")),
        StrippedResponse::Stripped(s) if s == "hi there"
    ));
    // Input without a thinking block is unchanged (and borrowed: no copy).
    assert!(matches!(
        crate::postprocess::strip_thinking_block("plain text"),
        StrippedResponse::Unchanged(s) if s == "plain text"
    ));
    // A stray opening tag right after the closing tag is removed too.
    assert!(matches!(
        crate::postprocess::strip_thinking_block(&format!("{open}reasoning{close}{open}hi there")),
        StrippedResponse::Stripped(s) if s == "hi there"
    ));
    // A literal closing tag in legitimate content truncates from the first
    // occurrence (matches the reference client).
    assert!(matches!(
        crate::postprocess::strip_thinking_block(&format!("a{close}b")),
        StrippedResponse::Stripped(s) if s == "b"
    ));
    // A thinking-block-only response strips to empty; the /translate handler
    // then rejects the request with 502 instead of echoing the source text.
    assert!(matches!(
        crate::postprocess::strip_thinking_block(&format!("{open}only{close}")),
        StrippedResponse::Stripped(s) if s.is_empty()
    ));
    // A closing tag without a preceding opening tag still truncates.
    assert!(matches!(
        crate::postprocess::strip_thinking_block(&format!("{close}b")),
        StrippedResponse::Stripped(s) if s == "b"
    ));
    // Regression: an opening tag WITHOUT a closing tag means the model was
    // cut off mid-thought — the remainder is raw reasoning, not a
    // translation, so the result must be flagged as a failed response.
    assert!(matches!(
        crate::postprocess::strip_thinking_block(&format!("{open}the model is still")),
        StrippedResponse::Truncated
    ));
    assert!(matches!(
        crate::postprocess::strip_thinking_block(&format!("{open}reasoning{close}")),
        StrippedResponse::Stripped(s) if s.is_empty()
    ));
    // Unchanged payloads borrow from the input (no allocation) — the
    // returned slice starts at the input's own pointer.
    let plain = "plain text";
    assert!(matches!(
        crate::postprocess::strip_thinking_block(plain),
        StrippedResponse::Unchanged(s) if s.as_ptr() == plain.as_ptr()
    ));
    // Documented low-risk seam: the opening tag is matched
    // by EXACT literal only. A model-emitted opening-tag variant
    // (uppercase, or a space after <) WITHOUT the exact literal closing
    // tag passes through unstripped — the closing literal is the reliable
    // anchor, and tolerating opening-tag variants would risk
    // over-stripping legitimate user content. Pin the trade-off.
    assert!(matches!(
        crate::postprocess::strip_thinking_block("<THINK>reasoning here"),
        StrippedResponse::Unchanged(s) if s == "<THINK>reasoning here"
    ));
    assert!(matches!(
        crate::postprocess::strip_thinking_block("< Think>reasoning here"),
        StrippedResponse::Unchanged(s) if s == "< Think>reasoning here"
    ));
}

/// The server-side trailing-punctuation mirror (improve_formatting)
/// classifies marks via PUNCTUATION_CLASSES; since instTrans scaffold
/// assembly moved server-side this table is the sole authority on
/// trailing-mark semantics (the frontend no longer mirrors punctuation).
/// Pin the table's invariants so a divergence cannot silently change
/// user-visible punctuation.
#[test]
fn test_inst_trans_punctuation_class_table_invariants() {
    let table = &crate::postprocess::PUNCTUATION_CLASSES;

    // Same lookup semantics as postprocess::punctuation_class: find the
    // entry whose character matches and return its class.
    let class_of = |c: char| -> Option<char> {
        table
            .iter()
            .find(|(ch, _)| *ch == c)
            .map(|(_, class)| *class)
    };

    // Fullwidth CJK variants count as their ASCII equivalents.
    for (fullwidth, ascii) in [
        ('！', '!'), // ！
        ('？', '?'), // ？
        ('，', ','), // ，
        ('；', ';'), // ；
    ] {
        assert_eq!(
            class_of(fullwidth),
            Some(ascii),
            "fullwidth {fullwidth:?} must map to ASCII {ascii:?}"
        );
    }

    // ASCII marks map to themselves; 。 is its own class.
    for c in ['!', '?', '.', ',', ';'] {
        assert_eq!(class_of(c), Some(c), "ASCII {c:?} must map to itself");
    }
    assert_eq!(class_of('。'), Some('。'), "。 must be its own class");

    // Exactly the 10 documented marks — nothing more, nothing less.
    assert_eq!(
        table.len(),
        10,
        "PUNCTUATION_CLASSES must contain exactly the 10 documented marks"
    );

    // Other CJK fullwidth punctuation (：、…～（）《》) and quote/dash
    // characters are NOT trailing-punctuation classes: they must never be
    // peeled or mirrored.
    for c in ['：', '、', '…', '～', '（', '）', '《', '》', '"', '—'] {
        assert!(
            class_of(c).is_none(),
            "{c:?} must not be classified as trailing punctuation"
        );
    }
}

// ---------------------------------------------------------------------------
// Regression: fullwidth/ASCII trailing punctuation must not double up
// (the instTrans defect: `Hi!` + scaffold `。` → `你好！！`).
// ---------------------------------------------------------------------------

/// `improve_formatting` mirrors FULLWIDTH source punctuation onto the
/// translation (and vice versa), including the mirroring of trailing
/// mark classes.
#[tokio::test]
async fn test_improve_formatting_fullwidth_punctuation() {
    use crate::postprocess::improve_formatting;

    // Source ends in `!`, model answered with the fullwidth `！`: same
    // class, different character → the source's character wins (no `！!`).
    assert_eq!(improve_formatting("Hi!", "你好！"), "你好!");
    assert_eq!(improve_formatting("Hi?", "你好？"), "你好?");
    assert_eq!(improve_formatting("Hi!", "你好!"), "你好!");

    // The remaining trailing-punctuation classes (`.`, `,`, `;`):
    // a fullwidth `。` from the model is replaced by the source's mark.
    assert_eq!(improve_formatting("Hi.", "你好。"), "你好.");
    assert_eq!(improve_formatting("Hi,", "你好。"), "你好,");
    assert_eq!(improve_formatting("Hi;", "你好。"), "你好;");

    // Stacked marks (legacy server output or a chatty model): peel the
    // mismatched mark, align the class, no doubling.
    assert_eq!(improve_formatting("Hi!", "你好！。"), "你好!");
    assert_eq!(improve_formatting("Hi?", "你好？。"), "你好?");
    assert_eq!(improve_formatting("Hi!", "你好。"), "你好!");

    // CJK source ending in 。: a fullwidth `！` from the model is
    // replaced, an identical `。` is left untouched (no double 。)。
    assert_eq!(improve_formatting("你好吗。", "你好！"), "你好。");
    assert_eq!(improve_formatting("你好吗。", "你好。"), "你好。");

    // Source without trailing punctuation: model-added marks are stripped.
    assert_eq!(improve_formatting("plain text", "你好。"), "你好");
    assert_eq!(improve_formatting("plain text", "你好！。"), "你好");

    // A 。-ending source (e.g. a Chinese source text, or any text whose
    // last mark is 。): the model answers with a fullwidth ！ — the server
    // must NOT produce 你好！。 (and the result's class follows the
    // source's 。, so an identical 。 stays untouched).
    let scaffold = "【约束要求】\n1. 【硬性要求】保持简短。\n只输出译文，不要有任何额外说明。";
    assert_eq!(improve_formatting(scaffold, "你好！"), "你好。");
    assert_eq!(improve_formatting(scaffold, "你好。"), "你好。");

    // Non-punctuation endings are untouched.
    assert_eq!(improve_formatting("hi", "世界"), "世界");
}

/// Degenerate outcome at the UNIT level (pinned here because the unit
/// still returns the mark): a source ending in `.` plus a backend reply
/// that is ONLY a trailing mark of a DIFFERENT class (`！`) mirrors to
/// just the source's mark (`"."`). improve_formatting treats the
/// trailing mark as formatting, not content. At the PIPELINE level such
/// a result is now rejected with 502 ("Backend response contained no
/// translatable content") — see
/// `test_translate_punctuation_only_response_rejected` — the mark-carrying
/// result is degenerate model output just like an empty response.
#[test]
fn test_improve_formatting_punctuation_only_result_is_intentional() {
    use crate::postprocess::improve_formatting;

    assert_eq!(improve_formatting("Hi.", "！"), ".");
    assert_eq!(improve_formatting("Hello world.", "！"), ".");
    // A same-class mark stays untouched.
    assert_eq!(improve_formatting("Hi.", "."), ".");
}

/// `improve_formatting` mirrors the source text's casing onto the
/// translation (all-lowercase, all-uppercase, first-character case).
#[test]
fn test_improve_formatting_casing_mirroring() {
    use crate::postprocess::improve_formatting;

    // All-lowercase source → lowercase result.
    assert_eq!(
        improve_formatting("hello world", "Hello World"),
        "hello world"
    );
    // All-uppercase source → uppercase result.
    assert_eq!(
        improve_formatting("HELLO WORLD", "Hello World"),
        "HELLO WORLD"
    );
    // Mixed-case source with a first-character case mismatch.
    assert_eq!(
        improve_formatting("Hello world", "hELLO wORLD"),
        "HELLO wORLD"
    );
    // Lowercase source against an uppercase-starting result: the whole
    // result is lowercased.
    assert_eq!(
        improve_formatting("hello world", "HELLO wORLD"),
        "hello world"
    );
    // First-character case already matches → untouched.
    assert_eq!(
        improve_formatting("Hello world", "Hello there"),
        "Hello there"
    );
    // CJK has no case → untouched.
    assert_eq!(improve_formatting("你好吗", "你好啊"), "你好啊");
    // Lowercase source + trailing punctuation: the mark is mirrored first,
    // then the whole result is lowercased.
    assert_eq!(improve_formatting("hello!", "Hello World"), "hello world!");
}

/// `is_content_free`: only whitespace + trailing-punctuation marks carry
/// no translatable content (a degenerate model reply that survived
/// improve_formatting's mirroring because the source ended in the same
/// mark).
#[test]
fn test_is_content_free() {
    use crate::postprocess::is_content_free;
    // Lone marks (any class from PUNCTUATION_CLASSES).
    assert!(is_content_free("。"));
    assert!(is_content_free("."));
    assert!(is_content_free("!"));
    assert!(is_content_free("？"));
    // Whitespace-only.
    assert!(is_content_free(""));
    assert!(is_content_free("   \n\t"));
    // Marks + whitespace.
    assert!(is_content_free(" 。 .\n"));
    // Any real content → false.
    assert!(!is_content_free("你好。"));
    assert!(!is_content_free("hello!"));
    assert!(!is_content_free("a"));
    assert!(!is_content_free("。a"));
}

// ---------------------------------------------------------------------------
// cleanup_output: the U+2066–U+206F range (P2-4: never exercised).
// The existing `cleanup_output` unit tests cover the U+202A–U+202E
// arm (via U+202A/U+202C) but never the U+2066–U+2069 "alternate
// directional-override block" (LRI/RLI/FSI/PDI) or the
// U+206A–U+206F "other Unicode controls" arm — per the documented
// semantics (cleanup module docs: both ranges are stripped), every
// code point U+2066..=U+206F must be removed from LLM output while
// the surrounding visible text survives.
// ---------------------------------------------------------------------------

/// P2-4: every code point U+2066..=U+206F embedded in text is stripped
/// by `cleanup_output` while the visible text survives — the 10 code
/// points are LRI/RLI/FSI/PDI (U+2066–U+2069, the "alternate
/// directional-override block") plus the U+206A–U+206F
/// "other Unicode controls" range.
#[test]
fn test_cleanup_output_strips_entire_u2066_to_u206f_range() {
    use crate::cleanup::cleanup_output;

    // The documented shape: one of each code point, embedded in text.
    let input = "Hello\u{2066}world\u{2067}\u{2068}\u{2069}\u{206A}\u{206B}\u{206C}\u{206D}\u{206E}\u{206F}!";
    let result = cleanup_output(input);
    assert_eq!(
        result.cleaned, "Helloworld!",
        "all 10 invisible code points must be removed while the visible text survives"
    );
    assert_eq!(
        result.removed, 10,
        "exactly the 10 code points U+2066..=U+206F are removed"
    );
    assert_eq!(result.replaced, 0, "stripping is removal, not replacement");

    // Individually: no single code point in the range may survive
    // cleanup — guards against a silently narrowed match arm (e.g. an
    // edit that keeps only U+2066..=U+2069 or only U+206A..=U+206F).
    for cp in 0x2066u32..=0x206F {
        let ch = char::from_u32(cp).expect("U+2066..=U+206F are valid scalar values");
        let result = cleanup_output(&format!("a{ch}b"));
        assert_eq!(result.cleaned, "ab", "U+{cp:04X} must be stripped");
        assert_eq!(
            result.removed, 1,
            "U+{cp:04X} counts as exactly one removal"
        );
    }
}
