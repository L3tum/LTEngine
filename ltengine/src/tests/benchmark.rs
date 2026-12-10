//! Benchmark mode behavior: the ground-truth language lookup plus
//! end-to-end execution against an injected mock provider
//! (embedded-dataset parsing, per-item execution, empty-dataset
//! rejection, HTML report generation).
//!
//! `benchmark_prompt` prompt-assembly tests live in `tests/prompt.rs`
//! (domain: prompt/scaffold assembly).
//!
//! Coverage boundary: the printed summary statistics (BLEU average,
//! accuracy, Brier score) go to stdout, which tests do not capture —
//! the run tests pin execution, provider call counts, and the HTML
//! artifact's shape, not the printed numbers themselves. Exception:
//! `test_run_benchmark_bleu_verbatim_prediction_scores_full_marks`
//! asserts the BLEU VALUE in the report (the report embeds the same
//! number the stdout path prints), pinning the value the
//! reference-vs-prediction scoring pipeline renders for a perfect
//! match.

use super::support::{CallCountProvider, CountingDetectProvider, ThinkingOnlyProvider, test_args};
use crate::backend::{
    BackendError, ProviderConfig, ProviderFactory, ProviderManager, TranslateProvider,
    TranslationResult,
};
use crate::benchmark::{find_ground_truth_language, run_benchmark};
use crate::cli::BenchmarkMode;
use crate::prompt::Prompt;
use std::sync::{Arc, Mutex};

/// Serialize all Html-mode benchmark runs: `run_benchmark` writes
/// `benchmark_report.html` to the process CWD (the filename is
/// hardcoded), so concurrent Html-mode tests would clobber or delete
/// each other's report mid-run. Text-mode runs never touch the file.
///
/// A tokio (async-aware) `Mutex` so the guard may be held across the
/// `run_benchmark` await without tripping `clippy::await_holding_lock`
/// (`tokio::sync::Mutex::new` is not `const`, hence the `LazyLock`).
static HTML_REPORT_LOCK: std::sync::LazyLock<tokio::sync::Mutex<()>> =
    std::sync::LazyLock::new(|| tokio::sync::Mutex::new(()));

async fn lock_html_report() -> tokio::sync::MutexGuard<'static, ()> {
    HTML_REPORT_LOCK.lock().await
}

/// Factory handing out `CallCountProvider`s that share ONE counter, so a
/// test can count total `translate()` calls across provider
/// (re)creations.
///
/// (Deliberately named `BenchmarkCountingFactory`, not `CountingFactory`:
/// it differs from `support::CountingFactory`, which counts factory
/// `create()` calls and always re-uses one provider — this one counts
/// `translate()` calls on freshly-created providers.)
struct BenchmarkCountingFactory {
    counter: Arc<Mutex<u32>>,
}

impl ProviderFactory for BenchmarkCountingFactory {
    fn create(
        &self,
        _host: &str,
        _model: &str,
        _api_key: Option<&str>,
    ) -> Arc<dyn TranslateProvider> {
        Arc::new(CallCountProvider {
            call_count: self.counter.clone(),
        })
    }
}

fn manager_with_counter(counter: Arc<Mutex<u32>>) -> Arc<ProviderManager> {
    Arc::new(ProviderManager::with_factory(
        "localhost:11434",
        "test-model",
        None,
        ProviderConfig::default(),
        Arc::new(BenchmarkCountingFactory {
            counter: counter.clone(),
        }),
    ))
}

/// Item count of the embedded default benchmark dataset (the test's
/// expected value, read from the shipped file so a dataset edit updates
/// the assertion automatically).
fn embedded_dataset_len() -> usize {
    let raw = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/benchmark_dataset.json"
    ))
    .expect("benchmark_dataset.json ships with the crate");
    serde_json::from_str::<Vec<serde_json::Value>>(&raw)
        .expect("dataset JSON must parse as an array")
        .len()
}

#[test]
fn test_find_ground_truth_language_lookup_paths() {
    // Internal table key ("en").
    assert_eq!(find_ground_truth_language("en"), Some("English"));
    // Wire alias ("zh-Hans" is the wire code for internal "zh").
    assert_eq!(find_ground_truth_language("zh-Hans"), Some("Chinese"));
    // English name.
    assert_eq!(find_ground_truth_language("Spanish"), Some("Spanish"));
    // Unknown code.
    assert_eq!(find_ground_truth_language("xx"), None);
}

// Excluded under `cargo miri`: bleuscore's BLEU scoring runs on rayon,
// whose crossbeam-epoch interior trips MIRI's experimental Stacked
// Borrows model (a known third-party-unsafe false-positive class),
// aborting the run. Same treatment as the socket-binding wire tests.
#[cfg(not(miri))]
#[tokio::test]
async fn test_run_benchmark_text_mode_executes_every_dataset_item() {
    let counter = Arc::new(Mutex::new(0));
    let manager = manager_with_counter(counter.clone());
    let args = test_args(); // dataset: None → embedded default dataset

    // Text mode: no file side effects; exactly one provider round-trip
    // per embedded dataset item.
    run_benchmark(&args, &BenchmarkMode::Text, &manager).await;

    let expected = embedded_dataset_len();
    assert!(expected > 0, "the embedded dataset must not be empty");
    assert_eq!(
        *counter.lock().unwrap() as usize,
        expected,
        "one provider round-trip per dataset item"
    );
}

// The report write hits the real filesystem; MIRI's isolation mode
// blocks `open` for creating files, so the test is excluded under
// `cargo miri` (same treatment as the socket-binding wire tests).
#[cfg(not(miri))]
#[tokio::test]
async fn test_run_benchmark_html_mode_writes_substituted_report() {
    let _report_guard = lock_html_report().await;
    let counter = Arc::new(Mutex::new(0));
    let manager = manager_with_counter(counter);
    let args = test_args();

    // The report is written to the process CWD (package root under
    // `cargo test`). Back up a pre-existing user report so the test
    // never destroys one.
    const REPORT: &str = "benchmark_report.html";
    let pre_existing = std::fs::read(REPORT).ok();

    run_benchmark(&args, &BenchmarkMode::Html, &manager).await;

    let html = std::fs::read_to_string(REPORT).expect("Html mode must write benchmark_report.html");
    // Every template placeholder is substituted.
    assert!(
        !html.contains("{{") && !html.contains("{__"),
        "an unsubstituted template placeholder left in the report"
    );
    // One clickable summary row per dataset item.
    let rows = html.matches("class=\"clickable\"").count();
    assert_eq!(rows, embedded_dataset_len(), "one row per item");

    // Restore or clean up.
    match pre_existing {
        Some(orig) => std::fs::write(REPORT, orig).expect("restore user report"),
        None => {
            let _ = std::fs::remove_file(REPORT);
        }
    }
}

// The temp dataset file write hits the real filesystem; MIRI's
// isolation mode blocks `open` for creating files, so the test is
// excluded under `cargo miri` (same treatment as the socket-binding
// wire tests).
#[cfg(not(miri))]
#[tokio::test]
async fn test_run_benchmark_empty_dataset_rejected_before_any_backend_call() {
    let counter = Arc::new(Mutex::new(0));
    let manager = manager_with_counter(counter.clone());

    let path = std::env::temp_dir().join(format!(
        "ltengine_benchmark_empty_{}.json",
        std::process::id()
    ));
    std::fs::write(&path, "[]").expect("write empty dataset file");

    let mut args = test_args();
    args.dataset = Some(path.to_string_lossy().into());

    // An empty dataset is rejected up front (it would divide by zero in
    // the summary statistics) without touching the provider.
    run_benchmark(&args, &BenchmarkMode::Text, &manager).await;

    assert_eq!(
        *counter.lock().unwrap(),
        0,
        "empty dataset must be rejected before any provider call"
    );
    let _ = std::fs::remove_file(&path);
}

/// An unreadable dataset file (a nonexistent path —
/// `std::fs::read_to_string` fails before anything else) must END THE
/// RUN CLEANLY at the dataset-load step: no provider call is made (the
/// run never reaches item processing) and — in Html mode — no report
/// file is written (the report write happens only AFTER a successful
/// dataset load + scoring, so this pins the error branch's position in
/// the run).
// Gated out of MIRI: `run_benchmark`'s dataset read (and this test's
// report backup/restore) perform `open` syscalls, and MIRI's isolation
// mode aborts on ANY `open` — even one targeting a nonexistent path
// (it is a hard abort, not a graceful Err), so the "unreadable
// file" branch cannot be exercised under `cargo miri` at all (same
// treatment as the other filesystem-touching benchmark tests in this
// module).
#[cfg(not(miri))]
#[tokio::test]
async fn test_run_benchmark_unreadable_dataset_file_ends_run_before_backend_and_report() {
    let _report_guard = lock_html_report().await;
    let counter = Arc::new(Mutex::new(0));
    let manager = manager_with_counter(counter.clone());

    // A path that does not exist (never created in this test).
    let mut args = test_args();
    args.dataset = Some(
        std::env::temp_dir()
            .join("ltengine_test_dataset_never_created.json")
            .to_string_lossy()
            .into(),
    );

    // Back up a pre-existing user report so the "no report written"
    // assertion below is meaningful (same discipline as the
    // Html-mode run tests).
    const REPORT: &str = "benchmark_report.html";
    let pre_existing = std::fs::read(REPORT).ok();
    let _ = std::fs::remove_file(REPORT);

    run_benchmark(&args, &BenchmarkMode::Html, &manager).await;

    assert_eq!(
        *counter.lock().unwrap(),
        0,
        "an unreadable dataset must be rejected before any provider call"
    );
    assert!(
        !std::path::Path::new(REPORT).exists(),
        "the unreadable-dataset error branch must fire before the report write"
    );

    if let Some(orig) = pre_existing {
        std::fs::write(REPORT, orig).expect("restore user report");
    }
}

/// A dataset file that is NOT valid JSON must be rejected at the parse
/// step (the second dataset-load error branch): the run ends cleanly
/// without any provider call — content that fails
/// `serde_json::from_str::<Vec<BenchmarkItem>>` never reaches item
/// processing. (The sibling test above covers the unreadable-file
/// branch; this one covers the parse-error branch.)
// The temp dataset file write hits the real filesystem; MIRI's
// isolation mode blocks `open` for creating files, so the test is
// excluded under `cargo miri` (same treatment as
// `test_run_benchmark_empty_dataset_rejected_before_any_backend_call`
// above).
#[cfg(not(miri))]
#[tokio::test]
async fn test_run_benchmark_malformed_dataset_json_rejected_before_any_backend_call() {
    let counter = Arc::new(Mutex::new(0));
    let manager = manager_with_counter(counter.clone());

    let path = std::env::temp_dir().join(format!(
        "ltengine_benchmark_malformed_{}.json",
        std::process::id()
    ));
    std::fs::write(&path, "this is not valid json").expect("write malformed dataset file");

    let mut args = test_args();
    args.dataset = Some(path.to_string_lossy().into());

    // The parse-error branch rejects the run up front without
    // touching the provider.
    run_benchmark(&args, &BenchmarkMode::Text, &manager).await;

    assert_eq!(
        *counter.lock().unwrap(),
        0,
        "a malformed dataset must be rejected before any provider call"
    );
    let _ = std::fs::remove_file(&path);
}

// =====================================================================
// BLEU value-correctness: the run tests above use providers whose fixed
// answers differ from the references, so their BLEU is ~0 regardless of
// wiring — a swapped references-vs-predictions argument order (or a
// reference/candidate mix-up at the `compute_score` call) would pass
// them all while corrupting the benchmark's core output. The
// verbatim-prediction test below is the only one that pins the VALUE.
// =====================================================================

/// A mock provider that returns a fixed string verbatim, ignoring the
/// prompt (for the BLEU value-correctness test: the fixed string IS the
/// dataset item's reference, so the prediction is a perfect match).
struct VerbatimReferenceProvider {
    text: String,
}

#[async_trait::async_trait]
impl TranslateProvider for VerbatimReferenceProvider {
    async fn translate(&self, _prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        Ok(TranslationResult {
            text: self.text.clone(),
        })
    }
    async fn ping(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

// Same MIRI exclusion rationale as the run tests above (the report
// write hits the real filesystem, and bleuscore runs on rayon).
#[cfg(not(miri))]
#[tokio::test]
async fn test_run_benchmark_bleu_verbatim_prediction_scores_full_marks() {
    let _report_guard = lock_html_report().await;
    const REFERENCE: &str = "The quick brown fox jumps over the lazy dog.";
    let provider = Arc::new(VerbatimReferenceProvider {
        text: REFERENCE.to_string(),
    });
    let manager = Arc::new(ProviderManager::from_provider(
        provider,
        ProviderConfig::default(),
    ));

    // ONE item whose reference is a multi-word sentence; the mock
    // provider answers with that exact sentence verbatim (it ignores the
    // prompt, so the language labels are immaterial to the score).
    let path = std::env::temp_dir().join(format!(
        "ltengine_benchmark_bleu_{}.json",
        std::process::id()
    ));
    std::fs::write(
        &path,
        r#"[{"source": "The quick brown fox jumps over the lazy dog.", "source_language": "en", "target_language": "en", "reference": "The quick brown fox jumps over the lazy dog."}]"#,
    )
    .expect("write dataset file");

    let mut args = test_args();
    args.dataset = Some(path.to_string_lossy().into());

    let pre_existing = std::fs::read("benchmark_report.html").ok();
    run_benchmark(&args, &BenchmarkMode::Html, &manager).await;
    let html =
        std::fs::read_to_string("benchmark_report.html").expect("Html mode must write the report");

    // A prediction identical to its reference must score exactly 1.0
    // (every n-gram order matches fully and the sentence lengths are
    // equal, so smoothed precision is 1.0 in every order and the
    // brevity penalty is 1.0). A wiring that scored a different string
    // against the reference — or corrupted the score computation
    // itself — would render a different value and fail these
    // assertions (the sibling run tests cannot catch that: their
    // fixed mock answers differ from the references, so their BLEU
    // is ~0 regardless of wiring).
    assert!(
        html.contains("Translation: BLEU = 1.0000"),
        "the summary line must render the verbatim BLEU as 1.0000, got:\n{}",
        html
    );
    // The per-item BLEU cell renders the same value
    // (`<span class="{green|red}">{:.4}</span>` — green because
    // 1.0 >= 0.8).
    assert!(
        html.contains(r#"<span class="green">1.0000</span>"#),
        "the per-item BLEU cell must render 1.0000 (green), got:\n{}",
        html
    );

    cleanup_report(pre_existing);
    let _ = std::fs::remove_file(&path);
}

// =====================================================================
// --llm-detect benchmark runs: the LLM detection column (accuracy +
// Brier in the report's data) and the thinking-block-only answer
// fallback (the detector degrades to whatlang, the run does not crash).
// The report is the observation point: stdout statistics are not
// captured by tests, but the HTML report embeds the same numbers.
// =====================================================================

/// Dataset file with ONE Spanish item (Spanish source, English target).
fn write_single_spanish_item_dataset() -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!(
        "ltengine_benchmark_llm_{}.json",
        std::process::id()
    ));
    std::fs::write(
        &path,
        r#"[{"source": "Hola, mundo. Esto es una prueba de detección del idioma en español.", "source_language": "es", "target_language": "en", "reference": "Hello, world. This is a language detection test in Spanish."}]"#,
    )
    .expect("write dataset file");
    path
}

/// Restore-or-remove the CWD report file (same discipline as
/// `test_run_benchmark_html_mode_writes_substituted_report`).
fn cleanup_report(pre_existing: Option<Vec<u8>>) {
    match pre_existing {
        Some(orig) => std::fs::write("benchmark_report.html", orig).expect("restore user report"),
        None => {
            let _ = std::fs::remove_file("benchmark_report.html");
        }
    }
}

// The report write hits the real filesystem; MIRI's isolation mode
// blocks `open` for creating files (and bleuscore runs on rayon), so
// the llm-detect run tests are excluded under `cargo miri`.
#[cfg(not(miri))]
#[tokio::test]
async fn test_run_benchmark_llm_detect_reports_llm_accuracy_and_brier() {
    let _report_guard = lock_html_report().await;
    // The shared support mock (the `tests/support.rs` twin of the old
    // local duplicate): answers every prompt with "English 95" and
    // counts ALL round-trips (detection + translation) on one atomic
    // counter.
    let provider = Arc::new(CountingDetectProvider::new());
    let manager = Arc::new(ProviderManager::from_provider(
        provider.clone(),
        ProviderConfig::default(),
    ));

    let mut args = test_args();
    args.llm_detect = true;
    let path = write_single_spanish_item_dataset();
    args.dataset = Some(path.to_string_lossy().into());

    let pre_existing = std::fs::read("benchmark_report.html").ok();
    run_benchmark(&args, &BenchmarkMode::Html, &manager).await;
    let html =
        std::fs::read_to_string("benchmark_report.html").expect("Html mode must write the report");

    // The LLM's answer ("English 95") is WRONG for the Spanish source:
    // the LLM cell shows the parsed answer with the red ✗ indicator.
    assert!(
        html.contains(r#"English<span class="red"> ✗</span>"#),
        "the LLM cell must show 'English' with the red ✗ indicator (the LLM misdetected Spanish as English)"
    );

    // Whatlang detects the source correctly: green ✓ cell.
    assert!(
        html.contains(r#"Spanish<span class="green"> ✓</span>"#),
        "the whatlang cell must show 'Spanish' with the green ✓ indicator"
    );

    // The LLM statistics line in the report's data: accuracy 0/1 and
    // Brier = (0.95 - 0)^2 = 0.9025 — proves the LLM detection result
    // (not just whatlang's) is fed into the reported statistics.
    assert!(
        html.contains("LLM Detection: accuracy = 0.0% (0 / 1), Brier score = 0.9025"),
        "the report must carry the LLM-detection accuracy + Brier line, got:\n{}",
        html
    );

    // Chart data: exactly ONE item → a single-element array (no commas).
    let data_line = html
        .lines()
        .find(|l| l.trim_start().starts_with("const data = ["))
        .expect("the report must carry the chart data line");
    assert!(
        data_line.trim_end().ends_with("];") && !data_line.contains(','),
        "one dataset item must yield a single-element data array: {}",
        data_line
    );

    // Chart labels come from the language table (not the raw dataset
    // codes): "Spanish→English".
    assert!(
        html.contains(r#"const labels = ["Spanish→English"];"#),
        "the chart labels must be table-derived language names, got:\n{}",
        html
    );

    // Provider round-trips: exactly 1 detection + 1 translation.
    assert_eq!(
        provider
            .call_count
            .load(std::sync::atomic::Ordering::SeqCst),
        2,
        "one detection + one translation round-trip"
    );

    cleanup_report(pre_existing);
    let _ = std::fs::remove_file(&path);
}

// Same MIRI exclusion rationale as above.
#[cfg(not(miri))]
#[tokio::test]
async fn test_run_benchmark_llm_detect_thinking_only_answer_falls_back_to_whatlang() {
    let _report_guard = lock_html_report().await;
    // ThinkingOnlyProvider answers EVERY round-trip with a thinking
    // block only — on the detection round-trip the stripped payload is
    // empty → unparseable → the LlmDetector falls back to whatlang
    // (tagged "llm-fallback"); on the translation round-trip the raw
    // thinking text is what gets scored (default syntax does not strip
    // in the benchmark's translation path).
    let manager = Arc::new(ProviderManager::from_provider(
        Arc::new(ThinkingOnlyProvider),
        ProviderConfig::default(),
    ));

    let mut args = test_args();
    args.llm_detect = true;
    let path = write_single_spanish_item_dataset();
    args.dataset = Some(path.to_string_lossy().into());

    let pre_existing = std::fs::read("benchmark_report.html").ok();
    // The run must complete without crashing on the thinking-only answer.
    run_benchmark(&args, &BenchmarkMode::Html, &manager).await;
    let html =
        std::fs::read_to_string("benchmark_report.html").expect("Html mode must write the report");

    // The LLM cell must carry the WHATLANG-fallback result (Spanish ✓),
    // not a bogus parse of the raw thinking text.
    assert!(
        html.contains(r#"Spanish<span class="green"> ✓</span>"#),
        "the LLM cell must show the whatlang-fallback result (Spanish ✓), got:\n{}",
        html
    );
    assert!(
        !html.contains(r#"<span class="red"> ✗</span>"#),
        "a thinking-block-only LLM answer must not produce a red ✗ LLM cell, got:\n{}",
        html
    );

    // The LLM statistics line is present with 100% accuracy (the
    // fallback detected Spanish correctly) — the Brier value itself
    // depends on whatlang's confidence and is not pinned.
    let stats_line = html
        .lines()
        .find(|l| l.starts_with("LLM Detection: accuracy ="))
        .expect("the report must carry the LLM-detection statistics line");
    assert!(
        stats_line.starts_with("LLM Detection: accuracy = 100.0% (1 / 1), Brier score = "),
        "unexpected LLM stats line: {}",
        stats_line
    );

    cleanup_report(pre_existing);
    let _ = std::fs::remove_file(&path);
}

// =====================================================================
// Chart-label JS-literal safety: a dataset language value containing a
// double quote must not terminate the `const labels = [...]` string
// literal in the report's <script> block (user-supplied datasets are
// user-controllable input).
// =====================================================================

// Same MIRI exclusion rationale as above.
#[cfg(not(miri))]
#[tokio::test]
async fn test_run_benchmark_chart_labels_are_js_literal_safe() {
    let _report_guard = lock_html_report().await;
    let counter = Arc::new(Mutex::new(0u32));
    let manager = manager_with_counter(counter);
    let mut args = test_args();
    // llm_detect stays false: the label shape is independent of it.

    // `source_language` carries a JS-hostile value (double quote plus
    // angle brackets). It is unknown to the language table, so the
    // raw value is what lands in the label.
    let path = std::env::temp_dir().join(format!(
        "ltengine_benchmark_jslabel_{}.json",
        std::process::id()
    ));
    std::fs::write(
        &path,
        r#"[{"source": "hola mundo", "source_language": "x\"&<y>", "target_language": "en", "reference": "hello world"}]"#,
    )
    .expect("write dataset file");
    args.dataset = Some(path.to_string_lossy().into());

    let pre_existing = std::fs::read("benchmark_report.html").ok();
    run_benchmark(&args, &BenchmarkMode::Html, &manager).await;
    let html =
        std::fs::read_to_string("benchmark_report.html").expect("Html mode must write the report");

    // The `&` is HTML-escaped FIRST (escape_html runs before the
    // JS-specific passes), the quote is JS-escaped (\") and the angle
    // brackets HTML-escaped (&lt;/&gt;): the labels line is a
    // syntactically valid JS array literal containing exactly one
    // element.
    assert!(
        html.contains(r#"const labels = ["x\"&amp;&lt;y&gt;→English"];"#),
        "the labels line must JS-escape the quote and HTML-escape the ampersand and angle brackets, got:\n{}",
        html
    );

    // The pre-fix breakout shape (a raw quote terminating the literal
    // after the `x`) must be gone.
    assert!(
        !html.contains("labels = [\"x\""),
        "the raw-quote breakout shape must not survive escaping, got:\n{}",
        html
    );

    cleanup_report(pre_existing);
    let _ = std::fs::remove_file(&path);
}

// =====================================================================
// escape_js_string unit-level escape pins: the chart-label test above
// covers the end-to-end path (dataset value -> report artifact); these
// pin the escaper's own contract directly, including the escape classes
// the pre-fix replace-chain missed entirely (newline, carriage return,
// C0 controls, U+2028/U+2029).
// =====================================================================

use crate::benchmark::escape_js_string;

#[test]
fn test_escape_js_string_escapes_newline_and_cr() {
    // A literal LF/CR inside a single-line JS string literal is a
    // syntax error that breaks the report's entire <script> block -- the
    // pre-fix bug shape (a dataset language name containing a newline
    // landed raw in the labels array).
    assert_eq!(escape_js_string("a\nb\rc"), r"a\nb\rc");
    assert_eq!(escape_js_string("English\n"), r"English\n");
}

#[test]
fn test_escape_js_string_escapes_c0_controls_as_unicode_escapes() {
    // The remaining C0 controls (0x00-0x1F, minus the named escapes
    // above) serialize as \u00XX -- raw control bytes in JS string
    // literals are rejected by some toolchains.
    assert_eq!(escape_js_string("a\x01b\x1fb"), r"a\u0001b\u001fb");
    assert_eq!(escape_js_string("\x00"), r"\u0000");
}

#[test]
fn test_escape_js_string_escapes_unicode_line_separators() {
    // U+2028/U+2029 are JavaScript line terminators even though they
    // are not C0 controls -- unescaped they break the literal the same
    // way a newline does.
    assert_eq!(escape_js_string("a\u{2028}b\u{2029}c"), r"a\u2028b\u2029c");
}

#[test]
fn test_escape_js_string_escapes_quote_and_backslash_without_double_escaping() {
    // Quote -> \" and backslash -> \\ (the pre-fix coverage, kept).
    assert_eq!(escape_js_string(r#"a"b\c"#), r#"a\"b\\c"#);
    // An input that already LOOKS escaped is still escaped -- the
    // input is treated as DATA, never as escape sequences.
    assert_eq!(escape_js_string(r"\n"), r"\\n");
}

#[test]
fn test_escape_js_string_html_escaping_survives_the_js_pass() {
    // & < > are HTML-escaped first (&lt;/script&gt; hides the script
    // terminator from the HTML parser), and the entity tokens contain
    // no character the JS pass re-escapes -- no double-escaping.
    assert_eq!(escape_js_string("a</script>b"), r"a&lt;/script&gt;b");
    assert_eq!(escape_js_string("a&b"), "a&amp;b");
    // The pre-fix end-to-end shape (kept byte-identical): quote
    // JS-escaped, ampersand + angle brackets HTML-escaped.
    assert_eq!(escape_js_string("x\"&<y>"), r#"x\"&amp;&lt;y&gt;"#);
}

// =====================================================================
// escape_html unit-level pins (the HTML pass that escape_js_string runs
// first): escape_html is private to benchmark.rs, so these pin its
// behavior through the pub(crate) escape_js_string entry point — for
// inputs carrying no JS-special characters the JS pass is the identity
// map, so escape_js_string(x) == escape_html(x) byte-for-byte.
// =====================================================================

/// Passthrough + each HTML special character alone (& first in the
/// documented replacement order). No-special text must come out
/// unchanged (pins escape_html's unchanged-text path through the
/// identity JS pass).
#[test]
fn test_escape_html_passthrough_and_single_special_chars() {
    assert_eq!(escape_js_string("Hello, world 123"), "Hello, world 123");
    assert_eq!(escape_js_string("&"), "&amp;");
    assert_eq!(escape_js_string("<"), "&lt;");
    assert_eq!(escape_js_string(">"), "&gt;");
}

/// A string carrying ALL THREE special characters at once, the
/// &-first ordering guarantee, and the data-not-markup semantics
/// (text that already looks entity-escaped is still treated as data).
#[test]
fn test_escape_html_mixed_string_and_ampersand_first_ordering() {
    // All three special chars in one string.
    assert_eq!(escape_js_string("a < b & c > d"), "a &lt; b &amp; c &gt; d");
    // Ordering guarantee (& replaced FIRST): a literal `<` must come
    // out as `&lt;` — not `&amp;lt;` (the double-escape shape you'd
    // get if `<` were replaced before `&`).
    assert_eq!(escape_js_string("a < b"), "a &lt; b");
    // Pre-existing-looking entity text is DATA: the `&` in `&lt;` is
    // still escaped (the input is never interpreted as markup).
    assert_eq!(escape_js_string("&lt;"), "&amp;lt;");
}

/// escape_html replaces only `&` `<` `>` — a double quote passes the
/// HTML pass untouched (the `\"` in the output below is the JS pass's
/// own escaping, not an HTML entity): pins that escape_html adds no
/// quote handling today.
#[test]
fn test_escape_html_does_not_escape_quotes() {
    assert_eq!(escape_js_string(r#"""#), r#"\""#);
    assert_eq!(escape_js_string("a\"b"), r#"a\"b"#);
}
