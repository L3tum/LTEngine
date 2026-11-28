//! Test suite, split by domain from the former monolithic `src/tests.rs`
//! (Maintainability review item — the single file interleaved unrelated
//! domains; ~670 lines / 15 tests, now grown ~8× as the server-side
//! instTrans work added per-domain regression suites):
//!
//! * [`support`] — shared mock providers and helpers (no tests of its own)
//! * [`prompt`] — prompt/scaffold assembly and translation-syntax wire semantics
//! * [`backend`] — provider-manager behavior (retry, provider drop, /health sanitization)
//! * [`request`] — request wire shapes, validation, and CLI argument checks
//! * [`translate`] — /translate pipeline behavior (chunking, instTrans, thinking blocks, error mapping)
//! * [`detection`] — LLM language-detector fallback behavior
//! * [`postprocess`] — thinking-block stripping and formatting/punctuation post-processing
//! * [`frontend`] — frontend asset shape (index.html order, settings, languages.json, CSP)

mod backend;
mod detection;
mod frontend;
mod postprocess;
mod prompt;
mod request;
mod support;
mod translate;
