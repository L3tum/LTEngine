//! Split by domain (the former monolithic `src/tests.rs` interleaved
//! unrelated domains):
//!
//! * [`support`] — shared mock providers and helpers (no tests of its own)
//! * [`app`] — server-setup behavior (nosniff response header, shutdown
//!   drain window, CLI-args → provider-config mapping)
//! * [`benchmark`] — benchmark mode (ground-truth lookup, prompt construction, mock-provider runs)
//! * [`prompt`] — prompt/scaffold assembly and translation-syntax wire semantics
//! * [`backend`] — provider-manager behavior (retry, provider drop, /health sanitization)
//! * [`backend_http`] — `OpenAiProvider` wire behavior against an in-process mock backend
//! * [`request`] — request wire shapes, validation, and CLI argument checks
//! * [`translate`] — /translate pipeline behavior (chunking, instTrans, thinking blocks, error mapping)
//! * [`detection`] — LLM language-detector fallback behavior
//! * [`postprocess`] — thinking-block stripping and formatting/punctuation post-processing
//! * [`frontend`] — frontend asset shape (index.html order, settings, languages.json, CSP)
//! * [`languages`] — language-table invariants (unique codes, lookup round-trips)

mod app;
mod backend;
// The wire-layer tests bind loopback sockets; MIRI does not support
// network syscalls, so the module is excluded under `cargo miri`.
#[cfg(not(miri))]
mod backend_http;
mod benchmark;
mod detection;
mod frontend;
mod languages;
mod postprocess;
mod prompt;
mod request;
mod support;
mod translate;
