//! Text chunking for long translations.
//!
//! Chunks a long text into pieces not exceeding a **character** limit (not byte limit),
//! preferring paragraph boundaries, then sentence boundaries, and finally word-boundary-aware
//! fixed-size fallback.

/// Split text on major sentence-ending punctuation marks followed by whitespace.
/// Returns the sentence fragments (punctuation is kept with the fragment).
///
/// Worst case: materializes the FULL text as a `Vec<(usize, char)>`
/// (`char_indices().collect()`) before scanning — O(L) transient memory
/// on top of the input itself. Acceptable because the input is bounded
/// by `--char-limit` (default 50000 chars → ~800 KiB of index pairs at
/// the bound), and the index vector gives O(1) separator lookahead
/// (`chars.get(i + 1)`) without a second pass.
fn split_sentences(text: &str) -> Vec<String> {
    // We look for ". ", "? ", "! ", "; ", ": " (or their line-break variants) as separators.
    let sentence_punct: &[char] = &['.', '?', '!', ';', ':'];
    let whitespace: &[char] = &[' ', '\n', '\r'];
    let mut sentences = Vec::new();
    let mut current = String::new();

    let chars: Vec<_> = text.char_indices().collect();
    let mut i = 0;

    while i < chars.len() {
        let (_idx, ch) = chars[i];
        current.push(ch);

        // Check for end of sentence: punctuation followed by space or newline
        if let Some(&(_, next_ch)) = chars.get(i + 1) {
            if sentence_punct.contains(&ch) && whitespace.contains(&next_ch) {
                // Consume the separator (punctuation + space)
                let mut sentence = current.trim().to_string();
                // Reattach the punctuation if we trimmed it off
                if !sentence.ends_with(ch) {
                    sentence.push(ch);
                }
                sentences.push(sentence);
                current.clear();
                // Advance past the separator
                i += 1; // skip the space/newline after punctuation
                if i < chars.len() && chars[i].1 == '\r' {
                    i += 1; // skip \r in \r\n
                }
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }
    }

    if !current.trim().is_empty() {
        sentences.push(current.trim().to_string());
    }

    sentences
}

/// Character count (grapheme-aware enough for our use: .chars().count()).
fn char_len(s: &str) -> usize {
    s.chars().count()
}

/// Chunk a long text into smaller pieces, preferring paragraph boundaries,
/// then sentence boundaries, and finally fixed-size fallback.
/// Each chunk will not exceed `max_chars` **characters** (not bytes).
/// Empty/whitespace-only input returns an empty vec (skipped in translate pipeline).
pub fn chunk_text(text: &str, max_chars: usize) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if char_len(trimmed) <= max_chars {
        return vec![trimmed.to_string()];
    }

    // --- Level 1: Paragraphs ---
    let paragraphs: Vec<&str> = trimmed
        .split("\n\n")
        .filter(|p| !p.trim().is_empty())
        .collect();

    if paragraphs.len() > 1 {
        return chunk_with_fallback(paragraphs, "\n\n", max_chars);
    }

    // --- Level 2: Sentences ---
    let sentences = split_sentences(trimmed);
    if sentences.len() > 1 {
        return chunk_with_fallback(
            sentences.iter().map(String::as_str).collect(),
            " ",
            max_chars,
        );
    }

    // --- Level 3: Fixed-size fallback ---
    fixed_size_chunk(trimmed, max_chars)
}

/// Iterative grouping of segments (paragraphs or sentences), with a separator and
/// fallback to recursive chunking. Avoids deep recursion.
///
/// Worst case: every merge attempt allocates + scans the combined string
/// (`format!` + a character count over it), so a segment stream that
/// never merges cleanly costs O(current_len) per attempt. Acceptable
/// because the whole input is bounded by `--char-limit` and each chunk
/// by `--chunk-size` (defaults 50000/5000): the pathological
/// maximally-unsplittable text tops out at ~(char-limit/chunk-size)²
/// character operations (~5·10⁵ at the defaults) — negligible next to
/// the backend LLM round-trip the chunks exist for.
fn chunk_with_fallback(segments: Vec<&str>, separator: &str, max_chars: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut current = String::new();

    for seg in &segments {
        let seg_trimmed = seg.trim();
        if current.is_empty() {
            current = seg_trimmed.to_string();
        } else {
            let combined = format!("{}{}{}", current, separator, seg_trimmed);
            if char_len(&combined) <= max_chars {
                current = combined;
            } else {
                chunks.push(current);
                current = seg_trimmed.to_string();
            }
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }

    // Iterative deepening: any chunk still too large gets re-chunked.
    let mut final_chunks = Vec::new();
    for chunk in chunks {
        if char_len(&chunk) > max_chars {
            // Re-chunk this segment. Since we already know there are no paragraph or sentence
            // boundaries (otherwise they'd have been split earlier), we fall back to
            // fixed-size chunking.
            let sub_chunks = fixed_size_chunk(&chunk, max_chars);
            final_chunks.extend(sub_chunks);
        } else {
            final_chunks.push(chunk);
        }
    }
    final_chunks
}

/// Fixed-size character chunks with word-boundary awareness.
/// Tries to break at the last sentence boundary (sentence punctuation
/// followed by whitespace) inside the window, otherwise at the last space,
/// and otherwise at exactly `max_chars` characters.
///
/// Invariants (both previously violated — see regression tests):
/// * Every cut is on a **character boundary** (the window is handled as a
///   char vector; no byte-index slicing), so multi-byte text such as CJK
///   never causes a mid-character slice panic.
/// * Every iteration consumes **at least one character**, so the loop
///   always terminates (a window whose only space sits at index 0 used to
///   consume 0 bytes and spin forever).
///
/// Runs in O(L): the remaining-character count is maintained
/// incrementally (rescanning it from scratch each iteration made the
/// loop O(L²/M)), and the byte advance reuses the consumed chunk's
/// `String::len()` instead of a second `len_utf8` pass.
///
/// Requires `max_chars >= 1` (enforced at startup for `--chunk-size`).
fn fixed_size_chunk(text: &str, max_chars: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut remaining = text;
    // Incremental remaining-character count: recomputing it from scratch
    // every iteration would make the loop O(L^2/M) on long text.
    let mut remaining_chars = text.chars().count();

    loop {
        if remaining_chars <= max_chars {
            chunks.push(remaining.trim().to_string());
            break;
        }

        // Take a window of max_chars as chars so every cut below is on a
        // char boundary. Here n == max_chars (the guard above holds only
        // for remaining_chars > max_chars, so the window is always full).
        let chars: Vec<char> = remaining.chars().take(max_chars).collect();
        let n = chars.len();

        // 1. Prefer the last sentence boundary inside the window: sentence
        //    punctuation immediately followed by whitespace.
        let sentence_punct: &[char] = &['.', '?', '!', ';', ':'];
        let cut = chars
            .iter()
            .rposition(|&c| c.is_whitespace())
            .and_then(|ws| (ws > 0 && sentence_punct.contains(&chars[ws - 1])).then_some(ws));

        // 2. Otherwise cut after the last space to avoid mid-word cuts.
        //    A space at index 0 does not count: cutting "after" it would
        //    consume nothing but the space.
        // 3. Otherwise cut at exactly max_chars.
        let cut = cut
            .or_else(|| {
                chars
                    .iter()
                    .rposition(|&c| c == ' ')
                    .filter(|&pos| pos > 0)
                    .map(|pos| pos + 1)
            })
            .unwrap_or(n);

        let consumed: String = chars[..cut].iter().collect();
        chunks.push(consumed.trim().to_string());

        // Advance past the cut on a char boundary: String::len() is the
        // byte length of the consumed window prefix.
        remaining = &remaining[consumed.len()..];
        remaining_chars -= cut;
    }

    chunks.retain(|c| !c.is_empty());
    chunks
}

#[cfg(test)]
mod chunk_tests {
    use super::{chunk_text, split_sentences};

    #[test]
    fn test_chunk_text_empty() {
        let chunks = chunk_text("", 100);
        assert!(chunks.is_empty());
    }

    #[test]
    fn test_chunk_text_whitespace() {
        let chunks = chunk_text("   \n\n  ", 100);
        assert!(chunks.is_empty());
    }

    #[test]
    fn test_chunk_text_small() {
        let chunks = chunk_text("Hello, world!", 100);
        assert_eq!(chunks, vec!["Hello, world!".to_string()]);
    }

    #[test]
    fn test_chunk_text_exact_size_chars() {
        let text = "ä".repeat(21); // each is 2 bytes, so 42 bytes but 21 chars
        assert_eq!(text.chars().count(), 21);
        let chunks = chunk_text(&text, 21);
        assert_eq!(chunks, vec![text]);
    }

    #[test]
    fn test_chunk_text_over_limit_fixed_fallback() {
        let text = "a".repeat(120);
        let chunks = chunk_text(&text, 50);
        assert_eq!(chunks.len(), 3); // 50 + 50 + 20
        assert_eq!(chunks[0].chars().count(), 50);
        assert_eq!(chunks[1].chars().count(), 50);
        assert_eq!(chunks[2].chars().count(), 20);
        assert_eq!(chunks.join(""), text);
    }

    #[test]
    fn test_chunk_text_by_paragraphs() {
        let text = "First paragraph line 1. Line 2.\n\nSecond paragraph. More text.";
        let chunks = chunk_text(text, 32); // first para is 30 chars, so 32 fits
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0], "First paragraph line 1. Line 2.");
        assert_eq!(chunks[1], "Second paragraph. More text.");
    }

    #[test]
    fn test_chunk_text_by_paragraphs_merging() {
        let text = "Short para.\n\nAnother short.";
        let chunks = chunk_text(text, 100);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0], "Short para.\n\nAnother short.");
    }

    #[test]
    fn test_chunk_text_by_paragraphs_over_limit_fallback() {
        let text = "Very long paragraph with lots of content that exceeds limit.\n\nAnother short.";
        let chunks = chunk_text(text, 60);
        // First para (55 chars) + separator + second (13 chars) = 69 > 60, so separate chunks
        assert_eq!(chunks.len(), 2);
        assert!(chunks[0].chars().count() <= 60);
        assert!(chunks[1].chars().count() <= 60);
    }

    #[test]
    fn test_chunk_text_by_sentences_period() {
        let text = "First sentence. Second sentence. Third sentence.";
        let chunks = chunk_text(text, 20);
        // Each sentence ~16 chars, so they fit individually
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0], "First sentence.");
        assert_eq!(chunks[1], "Second sentence.");
        assert_eq!(chunks[2], "Third sentence.");
    }

    #[test]
    fn test_chunk_text_by_sentences_exclamation() {
        // With limit 10, "Wow!" and "Amazing!" stay separate (combined 13 chars > 10),
        // and "Incredible!" (11 chars) gets split further by fixed-size fallback.
        let text = "Wow! Amazing! Incredible!";
        let chunks = chunk_text(text, 10);
        assert_eq!(chunks.len(), 4);
        assert_eq!(chunks[0], "Wow!");
        assert_eq!(chunks[1], "Amazing!");
        // "Incredible!" has no space, so fixed-size chunk takes "Incredible" then "!" separately
        assert_eq!(chunks[2], "Incredible");
        assert_eq!(chunks[3], "!");
    }

    #[test]
    fn test_chunk_text_by_sentences_no_merge() {
        // Use very small sentences with a limit that prevents merging
        let text = "Hi! Bye! Later!";
        let chunks = chunk_text(text, 6);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0], "Hi!");
        assert_eq!(chunks[1], "Bye!");
        assert_eq!(chunks[2], "Later!");
    }

    #[test]
    fn test_chunk_text_by_sentences_question() {
        let text = "How are you? I am fine. Thanks!";
        let chunks = chunk_text(text, 12);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0], "How are you?");
        assert_eq!(chunks[1], "I am fine.");
        assert_eq!(chunks[2], "Thanks!");
    }

    #[test]
    fn test_chunk_text_mixed() {
        let text = "Para 1. Short.\n\nPara 2 is a very long paragraph that will be split into sentences because it exceeds the chunk size when combined with other paragraphs, and then further split if needed.";
        let chunks = chunk_text(text, 50);
        assert!(chunks.len() >= 2);
        for chunk in &chunks {
            assert!(
                chunk.chars().count() <= 50,
                "Chunk exceeds limit: {} chars",
                chunk.chars().count()
            );
        }
        assert_eq!(chunks[0], "Para 1. Short.");
    }

    #[test]
    fn test_split_sentences_various() {
        let s = split_sentences("First. Second! Third? Fourth; Fifth: Sixth.");
        assert_eq!(s.len(), 6);
        assert_eq!(s[0], "First.");
        assert_eq!(s[1], "Second!");
        assert_eq!(s[2], "Third?");
        assert_eq!(s[3], "Fourth;");
        assert_eq!(s[4], "Fifth:");
        assert_eq!(s[5], "Sixth.");
    }

    #[test]
    fn test_split_sentences_no_trailing() {
        let s = split_sentences("First sentence without trailing period");
        assert_eq!(s.len(), 1);
        assert_eq!(s[0], "First sentence without trailing period");
    }

    /// Regression: space-free CJK text (3 bytes/char, no word spaces) used to
    /// panic in the fixed-size fallback, which used a character count as a
    /// byte index (slice mid-character). Must not panic and must reassemble.
    #[test]
    fn test_chunk_text_cjk_no_spaces_no_panic() {
        let text = "好".repeat(6000); // 6000 chars, 18000 bytes
        let chunks = chunk_text(&text, 5000);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].chars().count(), 5000);
        assert_eq!(chunks[1].chars().count(), 1000);
        assert_eq!(chunks.join(""), text);
    }

    /// Regression: when the window's only whitespace sits at its very start,
    /// the old code computed `consumed = 0` and looped forever (unbounded
    /// memory / hung worker). Must terminate and reassemble.
    #[test]
    fn test_chunk_text_leading_space_terminates() {
        let text = format!("x {}", "y".repeat(6000));
        let chunks = chunk_text(&text, 5000);
        assert_eq!(
            chunks,
            vec!["x".to_string(), "y".repeat(5000), "y".repeat(1000)]
        );
    }

    /// Multi-byte text with an internal space: every cut must land on a
    /// character boundary (the space here sits at byte 9001, char 3000).
    #[test]
    fn test_chunk_text_cjk_space_cut_on_char_boundary() {
        let text = format!("{} {}", "好".repeat(3000), "好".repeat(3000));
        let chunks = chunk_text(&text, 5000);
        assert_eq!(chunks, vec!["好".repeat(3000), "好".repeat(3000)]);
    }

    /// The preferred sentence boundary (ASCII punctuation + whitespace) must
    /// also be found on a char boundary in multi-byte text. Directly targets
    /// `fixed_size_chunk`: the old code computed a byte offset (`punct_pos + 2`)
    /// that landed mid-character here and panicked.
    #[test]
    fn test_fixed_size_chunk_multibyte_sentence_boundary() {
        use super::fixed_size_chunk;
        let text = format!("{}end. {}", "好".repeat(3000), "好".repeat(3000));
        let chunks = fixed_size_chunk(&text, 5000);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0], "好".repeat(3000) + "end.");
        // The boundary's whitespace stays in `remaining` and is trimmed off
        // the final piece.
        assert_eq!(chunks[1], "好".repeat(3000));
        for c in &chunks {
            assert!(c.chars().count() <= 5000);
        }
    }

    /// The degenerate `max_chars = 1` must terminate and reassemble (one
    /// character per chunk — the slowest possible path). The CLI rejects
    /// chunk sizes below 256, but the function still guarantees
    /// termination for any `max_chars >= 1`.
    #[test]
    fn test_fixed_size_chunk_max_chars_one() {
        use super::fixed_size_chunk;
        // ASCII: one character per chunk; the whitespace-only chunk trims
        // to empty and is dropped by the final `retain`.
        assert_eq!(
            fixed_size_chunk("abc de", 1),
            vec![
                "a".to_string(),
                "b".to_string(),
                "c".to_string(),
                "d".to_string(),
                "e".to_string()
            ]
        );
        // CJK: byte offsets must advance by 3 bytes per chunk (no
        // mid-character slice, no zero-progress loop).
        assert_eq!(
            fixed_size_chunk("好好好", 1),
            vec!["好".to_string(), "好".to_string(), "好".to_string()]
        );
    }

    /// Performance-regression guard: `chunk_text` is
    /// documented O(L). A wall-clock bound on a 500k-character input
    /// catches an accidental O(L²) regression cheaply — a linear pass
    /// takes single-digit milliseconds even in a debug build, while
    /// O(L²) at this size would take minutes (and hang the test binary).
    // Wall-clock perf guards are meaningless (and false-failing) under
    // the MIRI interpreter — 100–1000× slower than native execution.
    #[cfg(not(miri))]
    #[test]
    fn test_chunk_text_large_input_is_linear() {
        let text = "a".repeat(500_000);
        let start = std::time::Instant::now();
        let chunks = chunk_text(&text, 256);
        let elapsed = start.elapsed();
        // 1953 full 256-char chunks + one 32-char remainder.
        assert_eq!(chunks.len(), 500_000 / 256 + 1);
        assert_eq!(
            chunks.iter().map(|c| c.chars().count()).sum::<usize>(),
            500_000
        );
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "chunk_text(500k chars, size 256) took {elapsed:?}: expected O(L), suspected O(L²) regression"
        );
    }
}
