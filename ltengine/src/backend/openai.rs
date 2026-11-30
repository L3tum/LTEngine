//! OpenAI-compatible chat completions provider.

use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::{BackendError, TranslateProvider};
use crate::prompt::Prompt;

/// Flexible backend timing data (e.g., from llama.cpp).
/// Captures arbitrary timing keys like prompt_n, predicted_ms, etc.
#[derive(Deserialize, Debug, Serialize, Default, Clone)]
pub struct BackendTimings {
    #[serde(flatten)]
    additional: HashMap<String, serde_json::Value>,
}

/// Combined translation result with optional backend timing information.
#[derive(Debug)]
pub struct TranslationResult {
    pub text: String,
    pub backend_timings: Option<BackendTimings>,
}

/// Response structure for OpenAI-compatible chat completions API.
#[derive(Deserialize, Debug)]
struct CompletionResponse {
    choices: Vec<Choice>,
    #[serde(default, rename = "timings")]
    timing: Option<BackendTimings>,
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
}

/// Truncate a response body to a 512-character log preview. Backend
/// error bodies can echo the full request back (megabytes of prompt
/// content) and may contain user text that should not land in the log
/// verbatim; the log needs just enough to identify the failure.
fn body_preview(body: &str) -> String {
    body.chars().take(512).collect()
}

/// Build the JSON request payload for the OpenAI-compatible
/// `/v1/chat/completions` endpoint.
///
/// The system message is included only when `prompt.system` is `Some`, and
/// the `temperature` key is included only when `prompt.temperature` is `Some`.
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
    model: String,
    api_key: Option<String>,
}

impl OpenAiProvider {
    /// Create a new provider that talks to `host` on port `port`, using `model`.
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
            client,
            base_url,
            model: model.to_string(),
            api_key: api_key.map(String::from),
        }
    }

    /// Quick connectivity check: hit the /health endpoint.
    /// All supported inference engines (Ollama, vLLM, llama.cpp server) expose this.
    ///
    /// Every failure mode is `Retryable`: a missing /health endpoint or a
    /// transport-level refusal is exactly the "backend not up yet" state
    /// that provider creation is meant to wait out.
    pub async fn ping_backend(&self) -> Result<(), BackendError> {
        let health_url = format!("{}/health", self.base_url);
        match self.client.get(&health_url).send().await {
            Ok(resp) if resp.status().is_success() => Ok(()),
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

/// Helper to rate-limit the model enumeration warning.
/// Logs at most once every 10 seconds per (backend URL, model) pair.
///
/// Returns `true` when the warning SHOULD be printed now (first sighting,
/// or at least 10s since the last print) — the caller prints it, which is
/// what makes the suppression take effect.
fn should_log_model_enum_warning(key: &str) -> bool {
    static LAST_MODEL_ENUM_WARN: OnceLock<Mutex<HashMap<String, Instant>>> = OnceLock::new();
    let map = LAST_MODEL_ENUM_WARN.get_or_init(|| Mutex::new(HashMap::new()));
    let now = Instant::now();
    let mut map = map.lock().unwrap();
    if let Some(&last) = map.get(key)
        && now.duration_since(last) < Duration::from_secs(10)
    {
        // Too soon, skip
        return false;
    }
    map.insert(key.to_owned(), now);
    true
}

#[async_trait::async_trait]
impl TranslateProvider for OpenAiProvider {
    async fn ping(&self) -> Result<(), BackendError> {
        self.ping_backend().await
    }

    /// Send a single translation request to the backend. No retry — retry is handled by ProviderManager.
    /// Returns the translated text with optional backend timing information, or a typed `BackendError`
    /// (the retry decision is made on the variant: 5xx/408/429 and transport failures retry, other 4xx do not).
    async fn translate(&self, prompt: &Prompt) -> Result<TranslationResult, BackendError> {
        let url = format!("{}/v1/chat/completions", self.base_url);

        let mut request = self
            .client
            .post(&url)
            .json(&build_payload(&self.model, prompt));

        if let Some(key) = &self.api_key {
            request = request.header("Authorization", format!("Bearer {}", key));
        }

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
            // the `Response` releases the connection).
            let mut buf: Vec<u8> = Vec::new();
            while buf.len() < 4096 {
                match response.chunk().await {
                    Ok(Some(chunk)) => buf.extend_from_slice(&chunk),
                    Ok(None) | Err(_) => break, // end of stream (or read error)
                }
            }
            let body = String::from_utf8_lossy(&buf).into_owned();
            tracing::warn!(
                base_url = %self.base_url,
                status = status.as_u16(),
                body_preview = %body_preview(&body),
                "Backend responded with non-2xx status"
            );
            return Err(BackendError::Http(status.as_u16()));
        }

        let body = match response.text().await {
            Ok(b) => b,
            Err(e) => {
                return Err(BackendError::Retryable(format!(
                    "Failed to read response body from {}: {}",
                    self.base_url, e
                )));
            }
        };

        let parsed: CompletionResponse = match serde_json::from_str(&body) {
            Ok(p) => p,
            Err(e) => {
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

        Ok(TranslationResult {
            text,
            backend_timings: parsed.timing,
        })
    }

    /// List the models the backend exposes, or probe reachability.
    ///
    /// Tries the standard OpenAI `/v1/models` first, then Ollama's `/api/tags`;
    /// a *successful* response with a recognizable list is authoritative even
    /// when that list is empty (see [`ModelListing::Models`]). Falls back to a
    /// generic `/health` reachability probe only when both enumeration
    /// endpoints failed.
    async fn check_model_availability(&self) -> ModelListing {
        // Stage 1: standard OpenAI /v1/models (vLLM, llama.cpp server, modern Ollama, any OpenAI-compatible backend)
        let models_url = format!("{}/v1/models", self.base_url);
        if let Ok(resp) = self.client.get(&models_url).send().await
            && resp.status().is_success()
            && let Ok(json) = resp.json::<serde_json::Value>().await
            && let Some(data) = json.get("data").and_then(|d| d.as_array())
        {
            let list = data
                .iter()
                .filter_map(|m| m.get("id").and_then(|n| n.as_str()))
                .map(str::to_string)
                .collect::<Vec<_>>();
            return ModelListing::Models(list);
        }

        // Stage 2: Ollama's /api/tags (older versions, or Ollama-specific)
        let ollama_url = format!("{}/api/tags", self.base_url);
        if let Ok(resp) = self.client.get(&ollama_url).send().await
            && resp.status().is_success()
            && let Ok(json) = resp.json::<serde_json::Value>().await
            && let Some(models) = json.get("models").and_then(|m| m.as_array())
        {
            let list = models
                .iter()
                .filter_map(|m| m.get("name").and_then(|n| n.as_str()))
                .map(str::to_string)
                .collect::<Vec<_>>();
            return ModelListing::Models(list);
        }

        // Stage 3: /health reachability probe.
        let health_url = format!("{}/health", self.base_url);
        if let Ok(resp) = self.client.get(&health_url).send().await
            && resp.status().is_success()
        {
            // Rate-limit this warning: only log once per 10 seconds per
            // (backend, model) pair.
            let key = format!("{}:{}", self.base_url, self.model);
            if should_log_model_enum_warning(&key) {
                tracing::warn!(
                    base_url = %self.base_url,
                    model = %self.model,
                    "Backend reachable but model enumeration failed, assuming model is available"
                );
            }
            return ModelListing::Reachable;
        }

        ModelListing::Unreachable
    }
}
