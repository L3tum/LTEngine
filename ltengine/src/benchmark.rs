//! Benchmark module for evaluating translation accuracy and detection confidence calibration.
//!
//! Uses the `bleuscore` crate for proper sentence-level BLEU with Moses-style tokenization.
//!
//! The run itself is [`run_benchmark_core`] — dataset parse, per-item
//! detection + translation + scoring, summary aggregation — which
//! prints nothing and takes its output channels as parameters. The CLI
//! mode ([`run_benchmark`], `--benchmark`) feeds it the CLI-resolved
//! dataset with the [`ItemErrorPolicy::Continue`] item-error policy and
//! a stdout progress closure, then prints the ANSI-coloured text
//! report and (Html mode) writes `benchmark_report.html`. The web
//! endpoint (`crate::benchmark_endpoint`) feeds it the embedded
//! dataset with [`ItemErrorPolicy::Abort`] and a `tracing` progress
//! closure, then serves [`render_html_report`]'s output as its 200
//! response body.

use crate::backend::{BackendError, ProviderManager};
use crate::cli::{Args, BenchmarkMode};
use crate::detection::LanguageDetector;
use crate::prompt::{Prompt, PromptBuilder, TranslationSyntax};
use bleuscore::{RefLenMethod, compute_score};
use std::io::{IsTerminal, Write};
use std::sync::Arc;

#[derive(serde::Deserialize, Debug)]
struct BenchmarkItem {
    source: String,
    source_language: String,
    target_language: String,
    reference: String,
}

struct DetectionResult {
    detected: String,
    confidence: i32,
    correct: bool,
}

struct BenchmarkTranslation {
    bleu: f64,
    exact_match: bool,
}

struct ItemResult {
    idx: usize,
    source_lang: String,
    target_lang: String,
    llm_detection: Option<DetectionResult>,
    whatlang_detection: DetectionResult,
    translation: BenchmarkTranslation,
    // Stored for HTML report
    source: String,
    reference: String,
    translated: String,
}

pub(crate) fn find_ground_truth_language(code: &str) -> Option<&str> {
    crate::languages::find_language_by_identifier(code).map(|l| l.name)
}

/// Build the translation prompt for one benchmark item.
///
/// The item's source language is known ground truth, so it is set on the
/// builder explicitly — English name and Chinese name — rather than left
/// at the builder's "auto" default: with `--translation-syntax
/// index-translate` the auto default would emit the degraded
/// "请将以下文本翻译为…" instruction with no source language name, and the
/// default syntax would drop the "from <source>" clause. Setting it
/// mirrors what /translate sends for an explicit source, which keeps
/// benchmark runs comparable across syntax settings.
///
/// Unknown source/target codes fall back to the builder defaults
/// (auto source / "English" target) instead of failing the run.
pub(crate) fn benchmark_prompt(
    syntax: TranslationSyntax,
    source_language: &str,
    target_language: &str,
    text: &str,
) -> Prompt {
    let src_lang = crate::languages::find_language_by_identifier(source_language);
    let tgt_lang = crate::languages::find_language_by_identifier(target_language);

    let mut pb = PromptBuilder::new();
    if let Some(l) = src_lang {
        pb.set_source_language(l.name);
        pb.set_source_language_zh(l.zh_name);
    }
    pb.set_target_language(tgt_lang.map(|l| l.name).unwrap_or("English"));
    if let Some(l) = tgt_lang {
        pb.set_target_language_zh(l.zh_name);
    }
    // Honor the server-level --translation-syntax setting.
    pb.set_syntax(syntax);
    pb.build(text)
}

/// The embedded default benchmark dataset (shipped inside the binary)
/// — the web endpoint's ONLY dataset source
/// (`crate::benchmark_endpoint` feeds [`run_benchmark_core`] this).
/// It is a 32-item FLORES-200 `devtest` subset; its upstream lines,
/// attribution, and CC BY-SA 4.0 license are documented in
/// `benchmark_dataset.md`. The CLI's `--dataset` file path is never
/// reachable from HTTP, which would otherwise be an arbitrary-file-read
/// primitive.
pub(crate) const DEFAULT_DATASET: &str = include_str!("../benchmark_dataset.json");

/// Embedded HTML report template (shipped inside the binary).
const HTML_TEMPLATE: &str = include_str!("benchmark_report_template.html");

/// How an item-level backend failure is handled during a
/// [`run_benchmark_core`] run.
#[derive(Debug, Clone, Copy)]
pub(crate) enum ItemErrorPolicy {
    /// CLI behavior: record `[Error: <message>]` in the item's row (and
    /// score it at the near-zero BLEU that implies) and keep running
    /// the rest of the dataset.
    Continue,
    /// Web path: abort the whole run on the FIRST item's backend
    /// failure, returning [`BenchmarkRunError::ItemFailed`] with the
    /// typed error so the endpoint can map it to its own wire error
    /// (a partial HTML report for a run that failed mid-way would be
    /// misleading).
    Abort,
}

/// Failure of [`run_benchmark_core`] (as opposed to an item-level
/// failure, which [`ItemErrorPolicy`] decides how to treat).
#[derive(Debug)]
pub(crate) enum BenchmarkRunError {
    /// The dataset JSON failed to parse (carries serde's message).
    DatasetParse(String),
    /// The dataset parsed but contains zero items.
    EmptyDataset,
    /// An item's backend round-trip failed under
    /// [`ItemErrorPolicy::Abort`].
    ItemFailed {
        /// Zero-based index of the failing item in the dataset.
        index: usize,
        /// The typed backend error — carried verbatim so the caller
        /// maps it to its own wire status/message via
        /// `crate::translate::map_translation_error` (the CLI wrapper
        /// never sees this variant: its Continue policy records the
        /// failure in the row instead).
        error: BackendError,
    },
}

/// The outcome of a completed benchmark run: per-item results plus the
/// summary aggregates the text report and the HTML renderer consume.
///
/// Fields are module-private: the only consumers outside
/// [`run_benchmark_core`] are [`run_benchmark`] and [`render_html_report`],
/// both in this module.
pub(crate) struct BenchmarkRun {
    /// Per-item results, in dataset order. In every successful run
    /// this is the whole dataset — the Abort policy ends the run in
    /// `Err` on the first item failure (no `BenchmarkRun` exists), and
    /// the Continue policy gives every item a result row — so
    /// `results.len()` is the item count.
    results: Vec<ItemResult>,
    /// Whether LLM detection was enabled for this run.
    use_llm_detect: bool,
    /// Mean BLEU across all items.
    bleu_avg: f64,
    /// Items whose translation is an exact match of the reference.
    exact_count: usize,
    /// `exact_count / results.len()`.
    exact_rate: f64,
    /// Items whose whatlang detection was correct.
    whatlang_correct: usize,
    /// `whatlang_correct / results.len()`.
    whatlang_acc: f64,
    /// Mean squared confidence error (Brier score) across all
    /// items' whatlang detections.
    whatlang_brier: f64,
    /// Pre-formatted LLM-detection stats line (empty when LLM
    /// detection is disabled).
    llm_stats: String,
}

/// The progress-callback signature of [`run_benchmark_core`] (named
/// instead of spelled out inline because the closure type trips
/// clippy's `type_complexity` check). Called once per completed item —
/// `(done, total, source_lang, target_lang, llm_detection,
/// whatlang_detection)` — after that item's backend round-trips and
/// scoring have finished.
pub(crate) type ProgressCallback<'a> =
    dyn Fn(usize, usize, &str, &str, Option<(&str, i32)>, (&str, i32)) + 'a;

/// Run the benchmark core: parse the dataset, run each item through
/// detection + translation + scoring, and aggregate the summary
/// statistics. Prints NOTHING — output channels are injected:
/// `progress` is called once per completed item (after that item's
/// backend round-trips and scoring have finished), so the CLI wrapper
/// keeps its live stdout progress line while the web endpoint emits a
/// `tracing::info!` per item instead.
///
/// Item-level backend failures are handled per the `item_error_policy`
/// argument (see [`ItemErrorPolicy`]).
pub(crate) async fn run_benchmark_core(
    dataset: &str,
    llm_detect: bool,
    syntax: TranslationSyntax,
    provider_manager: &Arc<ProviderManager>,
    item_error_policy: ItemErrorPolicy,
    progress: &ProgressCallback<'_>,
) -> Result<BenchmarkRun, BenchmarkRunError> {
    let items: Vec<BenchmarkItem> = serde_json::from_str(dataset)
        .map_err(|e| BenchmarkRunError::DatasetParse(e.to_string()))?;

    // An empty dataset would divide by zero in the summary statistics
    // (BLEU/exact/accuracy averages) and print a full report of NaNs —
    // reject it up front instead.
    if items.is_empty() {
        return Err(BenchmarkRunError::EmptyDataset);
    }

    let total = items.len();
    let mut results = Vec::new();

    for (i, item) in items.iter().enumerate() {
        let gt_lang =
            find_ground_truth_language(&item.source_language).unwrap_or(&item.source_language);

        // LLM-based detection (if enabled) — reuses the exact same detector
        // (including think-block stripping and the whatlang fallbacks) as
        // the /translate auto-detect path, so benchmark and endpoint
        // detection can never drift apart. Each item's detector gets its
        // OWN fresh stop flag: the benchmark loop is serial per-item
        // (no siblings to coordinate with), so the flag is never raised
        // or observed — behavior is identical to passing no signal.
        let llm_det = if llm_detect {
            let detector = crate::detection::LlmDetector::new(
                provider_manager.clone(),
                syntax,
                Arc::new(std::sync::atomic::AtomicBool::new(false)),
            );
            let det = detector.detect(&item.source).await;
            Some(DetectionResult {
                detected: det.language.name.to_string(),
                confidence: det.confidence,
                correct: det.language.internal_code == item.source_language
                    || det.language.name == gt_lang
                    || det.language.code == item.source_language,
            })
        } else {
            None
        };

        // Whatlang detection (always)
        let whatlang_result = crate::detection::WhatlangDetector
            .detect(&item.source)
            .await;
        let whatlang_det = DetectionResult {
            detected: whatlang_result.language.name.to_string(),
            confidence: whatlang_result.confidence,
            correct: whatlang_result.language.internal_code == item.source_language,
        };

        // Translation prompt: the item's source language is known ground
        // truth and is set explicitly (see benchmark_prompt).
        let translation_prompt = benchmark_prompt(
            syntax,
            &item.source_language,
            &item.target_language,
            &item.source,
        );
        let translated = match provider_manager
            // No pipeline stop signal at this site: benchmark
            // round-trips are serial per-item (no siblings to
            // coordinate with), so the manager's stop-signal re-checks
            // would never fire here.
            .translate(&translation_prompt, None)
            .await
            .and_then(|result| {
                if syntax.strips_thinking_block() {
                    // Thinking-strip choke point (StrippedResponse::payload):
                    // an opening tag without a closing tag means a truncated
                    // response — count it as an error for scoring.
                    crate::postprocess::strip_thinking_block(&result.text)
                        .payload()
                        .map(str::to_string)
                        .ok_or_else(|| {
                            BackendError::Other(
                                "truncated response (unclosed thinking block)".to_string(),
                            )
                        })
                } else {
                    Ok(result.text)
                }
            }) {
            Ok(text) => text,
            Err(e) => match item_error_policy {
                ItemErrorPolicy::Continue => format!("[Error: {}]", e),
                ItemErrorPolicy::Abort => {
                    return Err(BenchmarkRunError::ItemFailed { index: i, error: e });
                }
            },
        };

        // Compute sentence-level BLEU with proper tokenization via bleuscore
        let references: Vec<Vec<String>> = vec![vec![item.reference.clone()]];
        let predictions: Vec<String> = vec![translated.clone()];
        let res = compute_score(
            &references,
            &predictions,
            4,    // max_order (n-grams up to 4)
            true, // smoothing
            RefLenMethod::Shortest,
        );
        let bleu = res.bleu;
        let exact_match = translated.trim() == item.reference.trim();

        progress(
            i + 1,
            total,
            &item.source_language,
            &item.target_language,
            llm_det
                .as_ref()
                .map(|d| (d.detected.as_str(), d.confidence)),
            (whatlang_det.detected.as_str(), whatlang_det.confidence),
        );

        results.push(ItemResult {
            idx: i + 1,
            source_lang: item.source_language.clone(),
            target_lang: item.target_language.clone(),
            llm_detection: llm_det,
            whatlang_detection: whatlang_det,
            translation: BenchmarkTranslation { bleu, exact_match },
            source: item.source.clone(),
            reference: item.reference.clone(),
            translated: translated.clone(),
        });
    }

    // Compute summary statistics once (used for both text output and HTML report).
    // `scored` (not `total`) — this is the count of items that produced a
    // result row; distinct from the dataset's `total` above.
    let scored = results.len();
    let bleu_avg: f64 = results.iter().map(|r| r.translation.bleu).sum::<f64>() / scored as f64;
    let exact_count = results.iter().filter(|r| r.translation.exact_match).count();
    let exact_rate = exact_count as f64 / scored as f64;
    let whatlang_correct = results
        .iter()
        .filter(|r| r.whatlang_detection.correct)
        .count();
    let whatlang_acc = whatlang_correct as f64 / scored as f64;
    let whatlang_brier: f64 = results
        .iter()
        .map(|r| {
            let conf = r.whatlang_detection.confidence as f64 / 100.0;
            let correct = if r.whatlang_detection.correct {
                1.0
            } else {
                0.0
            };
            (conf - correct).powi(2)
        })
        .sum::<f64>()
        / scored as f64;

    let llm_stats = if llm_detect {
        let llm_correct = results
            .iter()
            .filter(|r| r.llm_detection.as_ref().is_some_and(|d| d.correct))
            .count();
        let llm_acc = llm_correct as f64 / scored as f64;
        let llm_brier: f64 = results
            .iter()
            .filter_map(|r| r.llm_detection.as_ref())
            .map(|d| {
                let conf = d.confidence as f64 / 100.0;
                let correct = if d.correct { 1.0 } else { 0.0 };
                (conf - correct).powi(2)
            })
            .sum::<f64>()
            / scored as f64;
        format!(
            "\nLLM Detection: accuracy = {:.1}% ({} / {}), Brier score = {:.4}",
            llm_acc * 100.0,
            llm_correct,
            scored,
            llm_brier,
        )
    } else {
        String::new()
    };

    Ok(BenchmarkRun {
        results,
        use_llm_detect: llm_detect,
        bleu_avg,
        exact_count,
        exact_rate,
        whatlang_correct,
        whatlang_acc,
        whatlang_brier,
        llm_stats,
    })
}

/// Run the CLI benchmark (the `--benchmark` mode): resolve the dataset
/// (the CLI `--dataset` file or the embedded default), run
/// [`run_benchmark_core`] with the [`ItemErrorPolicy::Continue`]
/// item-error policy and a stdout progress closure, print the
/// ANSI-coloured text report, and (in Html mode) write
/// `benchmark_report.html` to the current working directory.
pub(crate) async fn run_benchmark(
    args: &Args,
    benchmark_mode: &BenchmarkMode,
    provider_manager: &Arc<ProviderManager>,
) {
    // User-supplied dataset I/O errors are reported to stderr and end the run cleanly — user input is not an invariant.
    let dataset = match &args.dataset {
        Some(path) => match std::fs::read_to_string(path) {
            Ok(dataset) => dataset,
            Err(e) => {
                eprintln!("Failed to read dataset file '{}': {}", path, e);
                return;
            }
        },
        None => DEFAULT_DATASET.to_string(),
    };

    // The live progress line overwrites itself on a TTY
    // (`\r\033[K`); captured output (pipes, the CLI's own test harness)
    // gets one line per item. `is_terminal` is computed once, before
    // the loop.
    let is_terminal = std::io::stdout().is_terminal();

    let run = match run_benchmark_core(
        &dataset,
        args.llm_detect,
        args.translation_syntax,
        provider_manager,
        ItemErrorPolicy::Continue,
        &|done, total, source_language, target_language, llm, whatlang| {
            let progress = if llm.is_some() {
                let llm_det_str = llm.map_or_else(String::new, |(detected, confidence)| {
                    format!(" ({detected} {confidence}%)")
                });
                format!(
                    "Processing {done}/{total}: {source_language} → {target_language} [LLM: {llm_det_str} | Whatlang: {} {}%]  ",
                    whatlang.0, whatlang.1
                )
            } else {
                format!(
                    "Processing {done}/{total}: {source_language} → {target_language} [Detected: {} {}%]  ",
                    whatlang.0, whatlang.1
                )
            };
            if is_terminal {
                print!("\r\033[K");
                print!("{progress}");
                std::io::stdout().flush().ok();
            } else {
                println!("{progress}");
            }
        },
    )
    .await
    {
        Ok(run) => run,
        Err(BenchmarkRunError::DatasetParse(e)) => {
            eprintln!("Failed to parse dataset JSON: {e}");
            return;
        }
        Err(BenchmarkRunError::EmptyDataset) => {
            println!("Benchmark dataset contains no items — nothing to score.");
            return;
        }
        // Unreachable under the Continue policy (item failures become
        // "[Error: ...]" rows, never an Err).
        Err(BenchmarkRunError::ItemFailed { .. }) => return,
    };

    // Move past the progress line
    if is_terminal {
        println!(); // newline after the progress line
    }

    // Always print text output to CLI (progress + results table + summary + explanation)
    let results = &run.results;
    let use_llm_detect = run.use_llm_detect;
    let total = run.results.len();
    let bleu_avg = run.bleu_avg;
    let exact_count = run.exact_count;
    let exact_rate = run.exact_rate;
    let whatlang_correct = run.whatlang_correct;
    let whatlang_acc = run.whatlang_acc;
    let whatlang_brier = run.whatlang_brier;
    let llm_stats = &run.llm_stats;

    println!("=== Benchmark Results ===");
    let llm_header = if use_llm_detect {
        "Detected (LLM)"
    } else {
        "—"
    };
    println!(
        "\n{:<6} {:<16} {:<16} {:<16} {:<10} {:<10} {:<12}",
        "#", "Source Lang (GT)", llm_header, "Detected (Whatlang)", "Target", "BLEU", "Exact"
    );

    for r in results {
        let source_name = find_ground_truth_language(&r.source_lang).unwrap_or(&r.source_lang);
        let target_name = find_ground_truth_language(&r.target_lang).unwrap_or(&r.target_lang);

        // LLM detection: padded raw text + colored indicator
        let llm_raw = r
            .llm_detection
            .as_ref()
            .map_or_else(String::new, |d| d.detected.clone());
        let llm_indicator = if r.llm_detection.as_ref().is_some_and(|d| d.correct) {
            "✓"
        } else {
            "✗"
        };
        let llm_str = format!("{:<16}{}", llm_raw, coloured(llm_indicator, "32"));

        // Whatlang detection: same
        let whatlang_raw = r.whatlang_detection.detected.clone();
        let whatlang_indicator = if r.whatlang_detection.correct {
            "✓"
        } else {
            "✗"
        };
        let whatlang_str = format!("{:<16}{}", whatlang_raw, coloured(whatlang_indicator, "32"));

        // BLEU: pad raw value to 10, then color the whole cell
        let bleu_val = r.translation.bleu;
        let bleu_raw = format!("{:.4}", bleu_val);
        let bleu_str = if bleu_val >= 0.8 {
            coloured(&bleu_raw, "32")
        } else {
            coloured(&bleu_raw, "31")
        };

        // Exact: padded raw, then colored
        let exact_raw = if r.translation.exact_match {
            "Yes"
        } else {
            "No"
        };
        let exact_str = if r.translation.exact_match {
            coloured(exact_raw, "32")
        } else {
            coloured(exact_raw, "31")
        };

        println!(
            "{:<6} {:<16} {} {:<16} {:<10} {} {}",
            r.idx, source_name, llm_str, whatlang_str, target_name, bleu_str, exact_str,
        );
    }

    println!("\n=== Summary ===");
    println!(
        "Translation: BLEU = {bleu_avg:.4}, Exact match rate = {:.1}% ({exact_count} / {total})",
        exact_rate * 100.0
    );
    println!(
        "\nWhatlang Detection: accuracy = {:.1}% ({whatlang_correct} / {total}), Brier score = {whatlang_brier:.4}",
        whatlang_acc * 100.0
    );
    println!("{llm_stats}");
    // BLEU explanation
    println!(
        "\nBLEU score: 0 = no overlap with reference, 1 = perfect match. Score is based on n-gram precision (up to 4-grams) with shortest reference length and smoothing."
    );

    // If HTML mode, also generate the HTML report file
    if matches!(benchmark_mode, BenchmarkMode::Html) {
        let html = render_html_report(&run);
        let filename = "benchmark_report.html";
        if let Err(e) = std::fs::write(filename, &html) {
            eprintln!("Failed to write HTML report: {e}");
            return;
        }
        println!("HTML report generated: {}", filename);
    }
}

/// Escape the three HTML special characters (`&`, `<`, `>`) so dynamic
/// text can be interpolated into the HTML report without terminating an
/// element (or an attribute / `<script>` block). The report embeds
/// benchmark-dataset text and LLM output verbatim — user-controllable
/// inputs when the dataset is user-supplied — so every dynamic text
/// value interpolated into the template passes through this (table
/// language names are static but go through it too, uniformly).
///
/// `&` is replaced FIRST — replacing it afterwards would double-escape
/// the entities introduced by the `<`/`>` replacements.
fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Wrap `raw` in an ANSI SGR colour escape (`code` is the SGR colour code).
///
/// Helper: pad raw text then wrap with colour, so ANSI codes don't distort
/// column width in the CLI report table. Every call site passes a string
/// (raw or already-escaped cell text), so the parameter is `&str` rather
/// than a `Display` generic.
fn coloured(raw: &str, code: &str) -> String {
    format!("\x1b[{}m{}\x1b[0m", code, raw)
}

/// Escape a value for interpolation into a JS string literal inside
/// the report's `<script>` block (the chart's `labels` array):
///
/// 1. [`escape_html`] runs first (`&` / `<` / `>` → entities). Besides
///    the HTML-level hygiene, this is what keeps a user-supplied
///    dataset value containing `</script>` from terminating the report
///    script block mid-literal (the HTML parser recognizes `</script`
///    in script data; entity-escaping the angle brackets hides it).
///    The produced entity tokens (`&amp;`, `&lt;`, `&gt;`) contain no
///    character the JS pass below escapes, so they survive the second
///    pass unchanged — no double-escaping.
/// 2. The JS-literal pass is SINGLE-PASS over the HTML-escaped text:
///    double quote (`\"`) and backslash (`\\`) — without these a
///    dataset language value containing `"` would terminate the literal
///    and the remainder of the value (user-controllable through a
///    user-supplied dataset) would be interpreted as JavaScript — plus
///    newline (\\n) and carriage return (\\r): a literal LF/CR inside
///    a single-line JS string literal is a syntax error that breaks the
///    entire report script — plus U+2028/U+2029 (JavaScript line
///    terminators even though they are not C0 controls) and every
///    remaining C0 control (`\\u00XX`; raw control bytes in string
///    literals are rejected by some JS toolchains).
///
/// Single-pass means each input character is visited exactly once, so
/// the backslashes introduced by escaping can never be re-escaped by a
/// later pass (the old replace-chain had that danger in principle and
/// missed `\\n` / `\\r` / controls entirely).
///
/// `pub(crate)`: the crate's test modules pin its escape behavior
/// directly (unit level) in addition to the end-to-end report tests.
pub(crate) fn escape_js_string(s: &str) -> String {
    let html = escape_html(s);
    let mut out = String::with_capacity(html.len() + 8);
    for c in html.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            _ => out.push(c),
        }
    }
    out
}

/// Render the self-contained HTML report for a completed benchmark
/// run.
///
/// Pure string rendering over [`BenchmarkRun`] — no file I/O, no
/// stdout: the CLI wrapper writes the returned string to
/// `benchmark_report.html` in the current working directory, and the
/// web endpoint (`crate::benchmark_endpoint`) serves it as its 200
/// response body. Dynamic cells pass through [`escape_html`] /
/// [`escape_js_string`] exactly as in the CLI-generated report, so a
/// dataset value cannot terminate an element, an attribute, or the
/// report's `<script>` block.
pub(crate) fn render_html_report(run: &BenchmarkRun) -> String {
    let llm_acc = if run.use_llm_detect {
        run.llm_stats.trim_start_matches('\n').trim().to_string()
    } else {
        String::new()
    };

    // Build the table rows and data/labels for the chart
    let rows = run
        .results
        .iter()
        .map(|r| {
            let source_name =
                escape_html(find_ground_truth_language(&r.source_lang).unwrap_or(&r.source_lang));
            let target_name =
                escape_html(find_ground_truth_language(&r.target_lang).unwrap_or(&r.target_lang));

            let llm_str = r.llm_detection.as_ref().map_or_else(String::new, |d| {
                let indicator_class = if d.correct { "green" } else { "red" };
                let indicator = if d.correct { " ✓" } else { " ✗" };
                format!(
                    "{}<span class=\"{}\">{}</span>",
                    d.detected, indicator_class, indicator
                )
            });
            let whatlang_indicator_class = if r.whatlang_detection.correct {
                "green"
            } else {
                "red"
            };
            let whatlang_indicator = if r.whatlang_detection.correct {
                " ✓"
            } else {
                " ✗"
            };
            let whatlang_str = format!(
                "{}<span class=\"{}\">{}</span>",
                r.whatlang_detection.detected, whatlang_indicator_class, whatlang_indicator
            );

            let bleu_val = r.translation.bleu;
            let bleu_class = if bleu_val >= 0.8 { "green" } else { "red" };
            let bleu_str = format!("<span class=\"{}\">{:.4}</span>", bleu_class, bleu_val);

            let exact_class = if r.translation.exact_match {
                "green"
            } else {
                "red"
            };
            let exact_str = if r.translation.exact_match {
                format!("<span class=\"{}\">Yes</span>", exact_class)
            } else {
                format!("<span class=\"{}\">No</span>", exact_class)
            };

            // Escape HTML entities for source, reference, and translation
            let source_escaped = escape_html(&r.source);
            let reference_escaped = escape_html(&r.reference);
            let translated_escaped = escape_html(&r.translated);

            format!(
                r#"<tr>
<td class="clickable">{}</td>
<td>{}</td>
<td>{}</td>
<td>{}</td>
<td>{}</td>
<td>{}</td>
<td>{}</td>
</tr>
<tr>
<td colspan="7" class="detail">
<div class="detail-grid">
<div class="detail-item">
<span class="detail-label">Source:</span><span class="detail-text">{}</span>
</div>
<div class="detail-item">
<span class="detail-label">Reference:</span><span class="detail-text">{}</span>
</div>
<div class="detail-item">
<span class="detail-label">LLM Translation:</span><span class="detail-text">{}</span>
</div>
</div>
</td>
</tr>"#,
                r.idx,
                source_name,
                llm_str,
                whatlang_str,
                target_name,
                bleu_str,
                exact_str,
                source_escaped,
                reference_escaped,
                translated_escaped,
            )
        })
        .collect::<String>();
    let data = run
        .results
        .iter()
        .map(|r| format!("{:.4}", r.translation.bleu))
        .collect::<Vec<_>>()
        .join(",");
    let labels = run
        .results
        .iter()
        .map(|r| {
            let s = find_ground_truth_language(&r.source_lang).unwrap_or(&r.source_lang);
            let t = find_ground_truth_language(&r.target_lang).unwrap_or(&r.target_lang);
            // JS string-literal context (`const labels = [...]` inside the
            // report's <script> block) — the value needs quote/backslash
            // escaping in addition to the HTML escapes.
            format!("\"{}→{}\"", escape_js_string(s), escape_js_string(t))
        })
        .collect::<Vec<_>>()
        .join(",");

    // Use manual string replacement with named placeholders.
    // `{{total}}` is the scored-row count (== `results.len()`),
    // matching the CLI-generated report.
    //
    // The template mixes two placeholder conventions, both plain
    // `.replace()` targets (never passed through `format!`):
    // `{{name}}` (mustache-style) marks scalar summary values, and
    // `{__name__}` (format!-style) marks the larger blocks (rows, JS
    // array contents, LLM-stats paragraph).
    HTML_TEMPLATE
        .replace("{{bleu_avg}}", &format!("{:.4}", run.bleu_avg))
        .replace("{{exact_rate}}", &format!("{:.1}%", run.exact_rate * 100.0))
        .replace("{{exact_count}}", &run.exact_count.to_string())
        .replace("{{total}}", &run.results.len().to_string())
        .replace(
            "{{whatlang_acc}}",
            &format!("{:.1}%", run.whatlang_acc * 100.0),
        )
        .replace("{{whatlang_correct}}", &run.whatlang_correct.to_string())
        .replace("{{whatlang_brier}}", &format!("{:.4}", run.whatlang_brier))
        .replace("{__llm_stats__}", &llm_acc)
        .replace("{__data__}", &data)
        .replace("{__labels__}", &labels)
        .replace("{__rows__}", &rows)
}
