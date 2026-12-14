//! Embedded static file handler — serves the LTEngine frontend.
//!
//! Replaces `actix-web-static-files` to avoid duplicate dependencies
//! (`derive_more` 0.99 vs 2.x, `static-files` 0.2 vs 0.3).
//!
//! Cache policy (see [`cache_control_for`]): **project-edited files**
//! (`index.html`, `benchmark.html`, `static/app.js`, `static/inst-trans.js`,
//! `static/css/main.css`, `static/prism-config.js`) are served
//! `no-cache` — revalidated on every load so a server upgrade is picked
//! up without a cache purge. **Vendor assets** (third-party files this
//! project does not edit: minified JS libraries, fonts, vendored CSS) are
//! served `public, max-age=31536000, immutable` because they never change
//! under a given binary — except `static/js/prism.min.js`, which was
//! replaced in this release and is served `no-cache` for one release
//! cycle so cached clients revalidate (see [`cache_control_for`]). When
//! you edit or add a project-edited file, extend the `no-cache` arm of
//! `cache_control_for` (and the matching list in `tests/frontend.rs`).

use actix_web::{HttpRequest, HttpResponse, Result as ActixResult};
use bytes::Bytes;
use std::collections::HashMap;
use std::sync::LazyLock;

include!(concat!(env!("OUT_DIR"), "/generated.rs"));

/// The embedded-file lookup map (path → bytes + metadata), built ONCE at
/// first use.
///
/// Why: `generate()` (the build-time-included generated code) allocates a
/// FRESH `HashMap` and re-inserts every embedded file on every call, so
/// calling it per request paid that allocation + insert pass on every
/// static request for data that is immutable for the process lifetime —
/// the bytes are `&'static` slices embedded at build time, so building
/// the map once is safe. Behavior is identical (same paths, same bytes,
/// same mime types).
pub(crate) static EMBEDDED_FILES: LazyLock<HashMap<&'static str, static_files::Resource>> =
    LazyLock::new(generate);

/// Content-Security-Policy applied to every frontend response (including
/// 404s — every path in `serve_static` attaches it).
///
/// This constant is the single source of truth for the policy. It is
/// pinned in three places, which must be updated together when the
/// policy changes:
/// * this constant (the authority — what the server sends);
/// * the exact-string `EXPECTED_CSP` in `smoke/frontend.smoke.js` (fails
///   loudly on divergence at smoke time);
/// * the directive-level assertions in `src/tests/frontend.rs`
///   (`test_static_responses_carry_csp_header`), which pin the
///   *semantics* without duplicating the whole string.
///
/// * `script-src 'self'` blocks loading of remote/external scripts (the
///   primary XSS exfiltration vector for this same-origin app).
///   `'unsafe-eval'` is required by the Vue 2 runtime template compiler
///   (this page uses in-DOM templates and has no build step); removing it
///   would require pre-compiled templates. Note that `'unsafe-eval'` does
///   NOT imply `'unsafe-inline'`: inline scripts and `javascript:` URL
///   anchors are still blocked.
/// * `style-src 'self'` (no `'unsafe-inline'`): index.html carries no
///   `<style>` blocks or `style=` attributes, and the app's JS sets styles
///   via CSSOM property assignment, which CSP style directives do not
///   govern.
/// * `connect-src 'self'` restricts XHR/fetch/WebSocket to same-origin.
/// * `frame-ancestors 'none'` blocks clickjacking via iframe embedding
///   (the page is never meant to be framed).
/// * All scripts/styles/fonts are self-hosted (embedded in this binary),
///   so SRI hashes add nothing; the CSP covers the threat model.
const CSP_HEADER: &str = "default-src 'self'; script-src 'self' 'unsafe-eval'; style-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none';";

/// Cache policy for served frontend assets:
///
/// * **Project-edited files are `no-cache`** — revalidated on every load
///   so a server upgrade is picked up without a cache purge. This is the
///   list of files under `resources/` that this project edits; **extend
///   it whenever you edit (or add) one of them.**
/// * **Vendor assets are `public, max-age=31536000, immutable`** —
///   third-party, version-stable files this project does not edit
///   (minified JS libraries, fonts, vendored CSS). They never change
///   under a given binary, so browsers may cache them forever.
///   ONE-RELEASE-CYCLE exception: `static/js/prism.min.js` is served
///   `no-cache` because the vendored file was replaced in this release
///   — clients that cached the old bytes under `immutable` would keep
///   them for a year without revalidating, so caches must revalidate
///   once; move it back to the immutable class in the next release.
fn cache_control_for(path: &str) -> &'static str {
    match path {
        "index.html"
        | "benchmark.html"
        | "static/app.js"
        | "static/inst-trans.js"
        | "static/css/main.css"
        | "static/prism-config.js"
        // ONE-RELEASE-CYCLE exception: the vendored prism.min.js was
        // replaced in this release, so cached clients must revalidate
        // once — move it back to the immutable class in the next
        // release.
        | "static/js/prism.min.js" => "no-cache",
        _ => "public, max-age=31536000, immutable",
    }
}

/// Handle any request not matched by API routes: serves the embedded frontend.
///
/// For `/` or directory-like paths (ending in `/`), serves `index.html`.
/// For other paths, looks up the file directly in the embedded resources.
/// Returns 404 if the file is not found.
/// Every response carries the [`CSP_HEADER`] Content-Security-Policy and a
/// [`cache_control_for`] Cache-Control header (project-edited files are
/// revalidated on every load; vendor assets are immutable).
pub async fn serve_static(req: HttpRequest) -> ActixResult<HttpResponse> {
    let path = req.path();

    // For `/`, an empty path, or a directory-like path (ending in `/`),
    // serve index.html.
    if path == "/" || path.is_empty() || path.ends_with('/') {
        if let Some(file) = EMBEDDED_FILES.get("index.html") {
            // `file.data` is `&'static [u8]` (embedded at build time), so
            // the body is a zero-copy static slice — the old `.to_vec()`
            // memcpy'd the whole asset into a fresh allocation per request.
            let body = Bytes::from_static(file.data);
            return Ok(HttpResponse::Ok()
                .append_header(("Content-Type", "text/html"))
                .append_header(("Content-Security-Policy", CSP_HEADER))
                .append_header(("Cache-Control", cache_control_for("index.html")))
                .body(body));
        }
        // Carries the CSP header like every other response.
        return Ok(HttpResponse::NotFound()
            .append_header(("Content-Security-Policy", CSP_HEADER))
            .finish());
    }

    // For normal file paths, remove leading `/`
    let lookup_path = path.strip_prefix('/').unwrap_or(path);

    if let Some(file) = EMBEDDED_FILES.get(lookup_path) {
        // The MIME type was assigned at BUILD time by static-files
        // (via `mime_guess`) and embedded in the `Resource` entry —
        // no per-request extension table needed.
        let mime = file.mime_type;
        // Zero-copy: the embedded data is `&'static [u8]`.
        let body = Bytes::from_static(file.data);
        return Ok(HttpResponse::Ok()
            .append_header(("Content-Type", mime))
            .append_header(("Content-Security-Policy", CSP_HEADER))
            .append_header(("Cache-Control", cache_control_for(lookup_path)))
            .body(body));
    }

    // 404 for unknown files — carries the CSP header like every other
    // response ("every response carries the CSP header" is the invariant
    // documented above).
    Ok(HttpResponse::NotFound()
        .append_header(("Content-Security-Policy", CSP_HEADER))
        .finish())
}
