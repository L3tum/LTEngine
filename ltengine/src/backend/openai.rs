//! OpenAI-compatible chat completions provider.

use reqwest::Client;
use serde::Deserialize;

use super::{BackendError, TranslateProvider};
use crate::prompt::Prompt;

/// Combined translation result.
#[derive(Debug)]
pub struct TranslationResult {
    /// The model's response text (the translation — or the detection
    /// answer when the provider is used for `--llm-detect`).
    pub text: String,
}

/// Response structure for OpenAI-compatible chat completions API.
#[derive(Deserialize, Debug)]
struct CompletionResponse {
    choices: Vec<Choice>,
}

#[derive(Deserialize, Debug)]
struct Choice {
    message: ChatMessage,
}

#[derive(Deserialize, Debug)]
struct ChatMessage {
    content: Option<String>,
}

/// The outcome of enumerating the backend's models (or probing reachability).
///
/// Part of the [`TranslateProvider`] contract: provider creation and
/// periodic rechecks ask every provider it creates to verify the
/// requested model before committing it to the provider slot.
#[derive(Debug, Clone)]
pub enum ModelListing {
    /// An enumeration endpoint (`GET /v1/models` or `GET /api/tags`) answered
    /// with a recognizable list — possibly EMPTY. A fresh backend with no
    /// models pulled announces itself with an empty list; treating that as
    /// "enumeration failed" would let the manager assume the model is
    /// available and only discover the mismatch at chat time (generic 404 +
    /// provider drop/recreate churn).
    Models(Vec<String>),
    /// The backend is reachable (`/health` OK) but no enumeration endpoint
    /// responded in a recognizable shape; availability is unknown.
    Reachable,
    /// Every probe failed at the transport level.
    Unreachable,
    /// An enumeration endpoint rejected OUR credentials (HTTP 401).
    ///
    /// This is a permanent AUTH failure, not a reachability problem: the
    /// server answered, it just said our `--backend-api-key` is wrong —
    /// no retry can ever succeed, and classifying this as "unreachable"
    /// would burn the whole creation retry chain (~15s of backoff with
    /// defaults) per request and per recheck interval behind a
    /// permanently misleading 503 "Backend temporarily unavailable".
    ///
    /// Note: the configured `--backend-api-key` is now attached to every
    /// enumeration stage and the `/health` probe (regression fix:
    /// previously only the chat-completions call carried the header), so
    /// a 401 here means the key itself was rejected — not that it was
    /// never sent.
    Unauthenticated,
}

/// Cap on the success-path (2xx) response body.
///
/// Translation output is bounded by `--char-limit` semantics, so a 2xx
/// body larger than this can never be a usable translation — a
/// hostile/misbehaving backend streaming an arbitrarily large (chunked)
/// body would otherwise be allocated into memory without bound (the
/// non-2xx path already reads a bounded 4 KiB preview).
const MAX_SUCCESS_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

/// Cap on model-enumeration response bodies (`/v1/models`, `/api/tags`).
///
/// Enumeration bodies are model-name lists — a few KB even for
/// thousands of entries — so the cap sits well below the success-path
/// cap: anything larger can never be a legitimate model list, and
/// reading it unbounded (the pre-fix behavior of `resp.json()`) let a
/// hostile/misbehaving backend allocate memory at will during provider
/// creation, which RETRIES with backoff — amplifying the allocation
/// attempt on every retry.
const MAX_ENUM_RESPONSE_BYTES: usize = 1024 * 1024;

/// Truncate a response body to a 512-character log preview. Backend
/// error bodies can echo the full request back (megabytes of prompt
/// content) and may contain user text that should not land in the log
/// verbatim; the log needs just enough to identify the failure.
fn body_preview(body: &str) -> String {
    body.chars().take(512).collect()
}

/// Read up to `cap` bytes of a response body, chunk by chunk.
///
/// Stops once the buffer holds AT LEAST `cap` bytes — a chunk that
/// pushes the buffer past `cap` is included whole, so overflow is
/// detectable from the returned length (`buf.len() > cap`). Returns
/// the bytes read plus the transport error that stopped an early read
/// (`None` = clean end of stream). Each call site applies its own
/// failure policy to that error (stage-failure / silent-truncate /
/// typed Retryable error) — the helper only unifies the read itself.
///
/// Bound semantics: the loop condition is `buf.len() < cap`, which
/// unifies the previously diverging bounds of the three call sites —
/// the enumeration read looped `buf.len() <= cap` (one extra chunk
/// past `cap`), while the non-2xx preview and the success-path read
/// looped `buf.len() < cap`. One behavior nuance for the enumeration
/// read: when the buffer lands EXACTLY on `cap` with more stream data
/// remaining, the old `<= cap` loop read one more chunk to prove
/// overflow (then warned + failed the stage), whereas the unified
/// loop stops at `cap` — the observable outcome of
/// [`read_capped_json`] is unchanged, because a truncated JSON parse
/// failure already yields `None` there, just without the overflow
/// warn line.
async fn read_body_capped(
    response: &mut reqwest::Response,
    cap: usize,
) -> (Vec<u8>, Option<reqwest::Error>) {
    let mut buf: Vec<u8> = Vec::new();
    while buf.len() < cap {
        match response.chunk().await {
            Ok(Some(chunk)) => buf.extend_from_slice(&chunk),
            Ok(None) => break, // end of stream
            Err(e) => return (buf, Some(e)),
        }
    }
    (buf, None)
}

/// Read a 2xx enumeration response body with a byte cap and parse it as
/// JSON.
///
/// Mirrors the success-path bounded read: the declared Content-Length
/// is pre-checked against the cap (fail fast before reading anything),
/// then the body is chunked into a buffer via [`read_body_capped`] until
/// the stream ends or the buffer holds `cap` bytes — a chunk that
/// pushes the buffer past `cap` is included whole, which is what PROVES
/// overflow (the read stops there, so memory never grows unbounded).
///
/// Returns `None` — "this stage failed", the caller falls through to
/// the next stage exactly as it does today on a parse failure — when
/// the body exceeds the cap (logged via `tracing::warn!`, so an
/// oversized enumeration body is distinguishable in the log from a
/// plain parse failure, which stays silent) or is not valid JSON;
/// transport read errors are also treated as stage failures.
async fn read_capped_json(
    response: &mut reqwest::Response,
    cap: usize,
    what: &str,
) -> Option<serde_json::Value> {
    if let Some(content_length) = response.content_length()
        && content_length > cap as u64
    {
        tracing::warn!(
            content_length,
            max = cap,
            "{what} response declared more bytes than the enumeration cap",
        );
        return None;
    }

    let (buf, read_err) = read_body_capped(response, cap).await;
    if read_err.is_some() {
        // Unreadable body -> stage failed (same policy as before the
        // read was unified into `read_body_capped`).
        return None;
    }
    if buf.len() > cap {
        tracing::warn!(
            max = cap,
            "{what} response exceeded the enumeration byte cap",
        );
        return None;
    }

    serde_json::from_slice(&buf).ok()
}

/// Build the JSON request payload for the OpenAI-compatible
/// `/v1/chat/completions` endpoint.
///
/// The system message is included only when `prompt.system` is `Some`, and
/// the `temperature` key is included only when `prompt.temperature` is `Some`.
///
/// Documented trade-off (Performance #8): the payload is assembled as a
/// `serde_json::Value` intermediate — one extra allocation plus a second
/// serialization pass inside reqwest's `.json()` — instead of a
/// `#[derive(Serialize)]` struct. The struct form would serialize keys in
/// DECLARATION order, changing the wire bytes relative to today's
/// `Value` form (whose `BTreeMap` backend emits keys alphabetically:
/// `messages`, `model`, `temperature`). JSON object key order is
/// semantically meaningless to any backend, so the cost (bounded by
/// `--char-limit` prompt size, paid once per backend call) is accepted
/// to keep the wire bytes pinned byte-identical.
pub(crate) fn build_payload(model: &str, prompt: &Prompt) -> serde_json::Value {
    let mut messages = Vec::with_capacity(2);
    if let Some(system) = &prompt.system {
        messages.push(serde_json::json!({
            "role": "system",
            "content": system,
        }));
    }
    messages.push(serde_json::json!({
        "role": "user",
        "content": prompt.user,
    }));

    let mut payload = serde_json::json!({
        "model": model,
        "messages": messages,
    });
    if let Some(temperature) = prompt.temperature {
        payload["temperature"] = serde_json::json!(temperature);
    }
    payload
}

/// A provider that sends requests to an OpenAI-compatible chat completions API.
pub struct OpenAiProvider {
    client: Client,
    base_url: String,
    /// The chat-completions URL, pre-built ONCE at construction: the hot
    /// path used to `format!` it on every `translate()` call.
    chat_url: String,
    model: String,
    api_key: Option<String>,
}

impl std::fmt::Debug for OpenAiProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The secret is REDACTED: `ProviderManager` deliberately carries
        // no Debug for the same reason (it holds the `api_key`), and this
        // provider holds long-lived provider state — a `derive(Debug)`
        // here would print the bearer token verbatim into any `{:?}`.
        // Only presence is reported.
        f.debug_struct("OpenAiProvider")
            .field("base_url", &self.base_url)
            .field("chat_url", &self.chat_url)
            .field("model", &self.model)
            .field("api_key_present", &self.api_key.is_some())
            .finish()
    }
}

impl OpenAiProvider {
    /// Create a new provider that talks to `host` (e.g. `localhost:11434`),
    /// using `model`.
    ///
    /// The host should be e.g. `"localhost:11434"` or `"http://ollama:11434"` (HTTPS also supported).
    /// If the host doesn't include a scheme, `http://` is prepended.
    ///
    /// `client` is the shared process-wide HTTP client built by
    /// [`OpenAiProviderFactory`] at manager startup: the per-call timeout
    /// (`--backend-timeout`) is a property of that client, not of an
    /// individual provider, so every provider in the process obeys the
    /// same value.
    pub fn new(host: &str, model: &str, api_key: Option<&str>, client: Client) -> Self {
        let base_url = if host.starts_with("http://") || host.starts_with("https://") {
            host.to_string()
        } else {
            format!("http://{}", host)
        };

        OpenAiProvider {
            chat_url: format!("{base_url}/v1/chat/completions"),
            client,
            base_url,
            model: model.to_string(),
            api_key: api_key.map(String::from),
        }
    }

    /// Attach the backend's Bearer credential to an outbound request
    /// builder when `--backend-api-key` is configured:
    /// `Authorization: Bearer <key>`. With no key the builder is
    /// returned unchanged — no header is added, so the request stays
    /// byte-identical to the no-key wire shape.
    ///
    /// Applied at EVERY outbound site — the chat-completions call, the
    /// `/health` probe, and all three model-enumeration stages.
    /// Regression fix: previously only the chat-completions call carried
    /// the header, so a key-enforcing backend (vLLM `--api-key`, llama.cpp
    /// `--api-key`) answered 401 to the headerless enumeration probes
    /// and provider creation failed permanently with a misleading auth
    /// error even though the operator had configured the key correctly.
    fn apply_auth(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.api_key {
            Some(key) => request.header("Authorization", format!("Bearer {key}")),
            None => request,
        }
    }

    /// Quick connectivity check: hit the /health endpoint.
    ///
    /// This is a REACHABILITY probe, not a health report: engines that
    /// do not implement /health (Ollama answers 404 for it) are treated
    /// as REACHABLE when they answer 404 — the server is up and simply
    /// does not support the probe, which is exactly the shape Ollama
    /// has. Every other failure mode is `Retryable`: a transport-level
    /// refusal is the "backend not up yet" state that provider creation
    /// is meant to wait out, and an explicit non-2xx answer other than
    /// 404 (e.g. 503) is the backend saying it is unhealthy.
    pub async fn ping_backend(&self) -> Result<(), BackendError> {
        let health_url = format!("{}/health", self.base_url);
        match self.apply_auth(self.client.get(&health_url)).send().await {
            Ok(resp) if resp.status().is_success() => Ok(()),
            // 404: the server responded but does not implement /health
            // (the Ollama shape) — reachable, probe unsupported.
            Ok(resp) if resp.status() == reqwest::StatusCode::NOT_FOUND => Ok(()),
            Ok(resp) => Err(BackendError::Retryable(format!(
                "Backend at {} responded with status {}",
                self.base_url,
                resp.status()
            ))),
            Err(e) => Err(BackendError::Retryable(format!(
                "Backend at {} is not reachable: {}",
                self.base_url, e
            ))),
        }
    }
}

#[async_trait::async_trait]
impl TranslateProvider for OpenAiProvider {
    async fn ping(&self) -> Result<(), BackendError> {
        self.ping_backend().await
    }

    /// Send a single translation request to the backend. No retry — retry is handled by ProviderManager.
    /// Returns the translated text or a typed `BackendError`
    /// (the retry decision is made on the variant: 5xx/408/429 and transport failures retry, other 4xx do not).
    async fn translate(&self, prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        let request = self.apply_auth(
            self.client
                .post(&self.chat_url)
                .json(&build_payload(&self.model, prompt)),
        );

        let mut response = match request.send().await {
            Ok(response) => response,
            // Transport-level failure (connection refused, DNS, timeout
            // bounded by --backend-timeout): transient by definition.
            Err(e) => {
                return Err(BackendError::Retryable(format!(
                    "Failed to reach backend at {}: {}",
                    self.base_url, e
                )));
            }
        };

        let status = response.status();

        if !status.is_success() {
            // Typed status: the retry decision comes from
            // BackendError::is_retryable (5xx/408/429 are transient, other
            // 4xx are permanent). The body stays in the server log (as a
            // 512-char preview — see [`body_preview`]); only the status
            // code reaches the client ("Backend HTTP error 500").
            //
            // The error-body read is BOUNDED: a misbehaving or hostile
            // backend can answer a non-2xx with an arbitrarily large
            // (chunked) body, and we only ever need a short log preview —
            // read at most 4 KiB total and discard the rest (dropping
            // the `Response` releases the connection). A transport read
            // error mid-preview stays SILENT here (the partial buffer
            // is used for the preview exactly as it was before the
            // read was unified into `read_body_capped`).
            let (buf, _read_err) = read_body_capped(&mut response, 4096).await;
            let body = String::from_utf8_lossy(&buf).into_owned();
            tracing::warn!(
                base_url = %self.base_url,
                status = status.as_u16(),
                body_preview = %body_preview(&body),
                "Backend responded with non-2xx status"
            );
            return Err(BackendError::Http(status.as_u16()));
        }

        // BOUNDED success-path read (mirrors the non-2xx bounded-read
        // loop): a misbehaving or hostile backend can stream an
        // arbitrarily large 2xx body, so read at most
        // MAX_SUCCESS_RESPONSE_BYTES total and fail with a permanent
        // `Other` error (-> 502) on overflow.
        if let Some(content_length) = response.content_length()
            && content_length > MAX_SUCCESS_RESPONSE_BYTES as u64
        {
            // Declared size already exceeds the cap — fail fast before
            // reading anything.
            tracing::warn!(
                base_url = %self.base_url,
                content_length,
                max = MAX_SUCCESS_RESPONSE_BYTES,
                "Backend 2xx response declared more bytes than the success-path cap"
            );
            return Err(BackendError::Other(format!(
                "Backend response exceeded {MAX_SUCCESS_RESPONSE_BYTES} bytes (content-length: {content_length})"
            )));
        }

        let (buf, read_err) = read_body_capped(&mut response, MAX_SUCCESS_RESPONSE_BYTES).await;
        if let Some(e) = read_err {
            // A transport read error mid-body is retryable — the
            // backend started the response, then the connection
            // failed (same typed error as before the read was unified
            // into `read_body_capped`).
            return Err(BackendError::Retryable(format!(
                "Failed to read response body from {}: {}",
                self.base_url, e
            )));
        }
        if buf.len() > MAX_SUCCESS_RESPONSE_BYTES {
            // A chunk pushed the buffer past the cap — the body is
            // oversized (dropping the `Response` releases the
            // connection).
            tracing::warn!(
                base_url = %self.base_url,
                max = MAX_SUCCESS_RESPONSE_BYTES,
                "Backend 2xx response exceeded the success-path byte cap"
            );
            return Err(BackendError::Other(format!(
                "Backend response exceeded {MAX_SUCCESS_RESPONSE_BYTES} bytes"
            )));
        }
        let parsed: CompletionResponse = match serde_json::from_slice(&buf) {
            Ok(p) => p,
            Err(e) => {
                // Lossy string only for the log preview on the failure
                // path (the success path parses the bytes directly).
                let body = String::from_utf8_lossy(&buf).into_owned();
                tracing::warn!(
                    error = %e,
                    body_preview = %body_preview(&body),
                    "Failed to parse backend response as JSON"
                );
                return Err(BackendError::Other(
                    "Failed to parse backend response as JSON".to_string(),
                ));
            }
        };

        let text = parsed
            .choices
            .first()
            .and_then(|c| c.message.content.clone())
            .ok_or_else(|| BackendError::Other("Empty response from backend".to_string()))?;

        Ok(TranslationResult { text })
    }

    /// List the models the backend exposes, or probe reachability.
    ///
    /// Tries the standard OpenAI `/v1/models` first, then Ollama's `/api/tags`;
    /// a *successful* response with a recognizable list is authoritative even
    /// when that list is empty (see [`ModelListing::Models`]). Falls back to a
    /// generic `/health` reachability probe only when both enumeration
    /// endpoints failed.
    ///
    /// The HTTP status of each enumeration request is inspected FIRST
    /// (previously only successes were inspected, so a 401 fell through
    /// the whole chain and was misclassified as "backend down"): a 401
    /// from either enumeration endpoint means the server is UP and
    /// rejected our credentials (a wrong `--backend-api-key`) — a
    /// permanent auth failure — so [`ModelListing::Unauthenticated`]
    /// is returned immediately without falling through. Transport
    /// failures and any other status fall through to the next stage.
    async fn check_model_availability(&self) -> ModelListing {
        // Stage 1: standard OpenAI /v1/models (vLLM, llama.cpp server, modern Ollama, any OpenAI-compatible backend).
        // Status checked first: transport failure -> fall through to
        // stage 2; 401 -> permanent auth failure; success -> parse the
        // model list (model-found / NotFound semantics unchanged);
        // any other status -> fall through to stage 2.
        let models_url = format!("{}/v1/models", self.base_url);
        if let Ok(mut resp) = self.apply_auth(self.client.get(&models_url)).send().await {
            let status = resp.status();
            if status == reqwest::StatusCode::UNAUTHORIZED {
                return ModelListing::Unauthenticated;
            }
            if status.is_success()
                && let Some(json) =
                    read_capped_json(&mut resp, MAX_ENUM_RESPONSE_BYTES, "model enumeration").await
                && let Some(data) = json.get("data").and_then(|d| d.as_array())
            {
                let list = data
                    .iter()
                    .filter_map(|m| m.get("id").and_then(|n| n.as_str()))
                    .map(str::to_string)
                    .collect::<Vec<_>>();
                return ModelListing::Models(list);
            }
        }
        // Transport failure (connection refused, etc.) -> stage 2.

        // Stage 2: Ollama's /api/tags (older versions, or Ollama-specific).
        // Ollama behind an auth proxy may answer 401 on /api/tags too ->
        // same permanent auth-failure classification.
        let ollama_url = format!("{}/api/tags", self.base_url);
        if let Ok(mut resp) = self.apply_auth(self.client.get(&ollama_url)).send().await {
            let status = resp.status();
            if status == reqwest::StatusCode::UNAUTHORIZED {
                return ModelListing::Unauthenticated;
            }
            if status.is_success()
                && let Some(json) = read_capped_json(
                    &mut resp,
                    MAX_ENUM_RESPONSE_BYTES,
                    "Ollama model enumeration",
                )
                .await
                && let Some(models) = json.get("models").and_then(|m| m.as_array())
            {
                let list = models
                    .iter()
                    .filter_map(|m| m.get("name").and_then(|n| n.as_str()))
                    .map(str::to_string)
                    .collect::<Vec<_>>();
                return ModelListing::Models(list);
            }
        }
        // Transport failure -> stage 3.

        // Stage 3: /health reachability probe.
        // This is purely a reachability check (no model-availability or
        // auth information here). Caveat: Ollama does not implement
        // /health and answers 404 for it — that is fine for THIS stage,
        // because plain Ollama is already classified at stage 2 via
        // /api/tags, so stage 3 is only reached for backends where both
        // enumeration endpoints are absent.
        let health_url = format!("{}/health", self.base_url);
        if let Ok(resp) = self.apply_auth(self.client.get(&health_url)).send().await
            && resp.status().is_success()
        {
            // The rechecker re-probes model availability every
            // `--model-recheck-interval` (default 30s), so this warn
            // fires at most at that cadence per backend — no separate
            // rate limiting needed.
            tracing::warn!(
                base_url = %self.base_url,
                model = %self.model,
                "Backend reachable but model enumeration failed, assuming model is available"
            );
            return ModelListing::Reachable;
        }

        ModelListing::Unreachable
    }
}
