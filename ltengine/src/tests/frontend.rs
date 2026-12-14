//! Frontend asset shape: index.html script order, /frontend/settings and
//! /languages shapes, CSP + Cache-Control on static responses.

use super::support::*;
use crate::prompt::TranslationSyntax;
use actix_web::test as actix_test;
use actix_web::{App, web};

/// GET /frontend/settings exposes the server-level translation syntax.
#[actix_web::test]
async fn test_frontend_settings_translation_syntax() {
    let mut args = test_args();
    args.translation_syntax = TranslationSyntax::IndexTranslate;
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(test_server_config(&args)))
            .service(crate::endpoints::get_frontend_settings),
    )
    .await;

    let req = actix_test::TestRequest::get()
        .uri("/frontend/settings")
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
    assert_eq!(resp["translationSyntax"], "index-translate");

    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(test_server_config(&test_args())))
            .service(crate::endpoints::get_frontend_settings),
    )
    .await;
    let req = actix_test::TestRequest::get()
        .uri("/frontend/settings")
        .to_request();
    let resp: serde_json::Value =
        actix_test::read_body_json(actix_test::call_service(&app, req).await).await;
    assert_eq!(resp["translationSyntax"], "default");
    // Without --api-key the server does not require one from clients and
    // reports that API-key authentication is not configured.
    assert_eq!(resp["keyRequired"], false);
    assert_eq!(resp["apiKeys"], false);

    // With --api-key configured, keyRequired reflects the server-side
    // auth mode (previously hardcoded to `false` regardless).
    let mut args = test_args();
    args.api_key = "secret".to_string();
    let app = actix_test::init_service(
        App::new()
            .app_data(web::Data::new(test_server_config(&args)))
            .service(crate::endpoints::get_frontend_settings),
    )
    .await;
    let req = actix_test::TestRequest::get()
        .uri("/frontend/settings")
        .to_request();
    let resp: serde_json::Value =
        actix_test::read_body_json(actix_test::call_service(&app, req).await).await;
    assert_eq!(resp["keyRequired"], true);
    // With --api-key configured the server reports API-key authentication
    // as active (a LibreTranslate-derived frontend shows its key input
    // based on this field).
    assert_eq!(resp["apiKeys"], true);
}

/// GET /languages must keep its exact JSON shape (code/name/targets only).
#[actix_web::test]
async fn test_languages_json_shape_unchanged() {
    let app = actix_test::init_service(App::new().service(crate::endpoints::get_languages)).await;
    let req = actix_test::TestRequest::get()
        .uri("/languages")
        .to_request();
    let resp: serde_json::Value = actix_test::call_and_read_body_json(&app, req).await;
    let langs = resp.as_array().unwrap();
    assert!(!langs.is_empty());
    let mut keys: Vec<&str> = langs[0]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort();
    assert_eq!(keys, vec!["code", "name", "targets"]);
}

/// The instTrans scaffold is assembled server-side (prompt.rs), so the
/// frontend must not carry language-name or punctuation tables. This test
/// guards against client-side scaffold assembly creeping back in (which
/// would mirror punctuation against the scaffold instead of the raw text
/// and duplicate language names the server already owns).
///
/// `include_str!` (not a runtime `std::fs` read): Miri runs the tests in
/// isolation mode, where file-open syscalls are forbidden. CI builds from
/// a fresh checkout, so the embedded copy is always current.
#[test]
fn test_frontend_inst_trans_no_client_side_assembly() {
    let js: &str = include_str!("../../resources/static/inst-trans.js");

    // Declaration patterns (not bare names): prose mentions of these
    // symbol names would not count as re-declarations.
    for declaration in [
        "var INST_TRANS_ZH_NAMES",
        "var PUNCTUATION_CLASS",
        "function buildInstTransPrompt",
        "function mirrorPunctuation",
        "function instTransLangName",
        "function punctuationClassOf",
    ] {
        assert!(
            !js.contains(declaration),
            "inst-trans.js declares client-side assembly symbol {declaration:?} — scaffold assembly lives server-side (prompt.rs::build_inst_trans_scaffold)"
        );
    }

    // The surviving helper must still be defined and exported for the
    // Node test runner (inst-trans.test.js).
    assert!(
        js.contains("function instTransConstraintLines"),
        "inst-trans.js must still define instTransConstraintLines"
    );
    assert!(
        js.contains("instTransConstraintLines: instTransConstraintLines"),
        "inst-trans.js must still export instTransConstraintLines to Node"
    );
}

/// index.html load order + deferral — pin only the two dependencies that
/// actually exist (the old test ordered three scripts because inst-trans.js
/// mixed the Prism config with the instTrans helpers; the Prism config now
/// lives in prism-config.js, so each dependency maps to exactly one pair
/// of files):
///
/// * prism-config.js before prism.min.js — the vendored Prism reads
///   `window.Prism.manual` once at load time, so the config must execute
///   first (the page's CSP forbids the inline-script alternative).
/// * inst-trans.js before app.js — app.js calls instTransConstraintLines
///   declared in inst-trans.js (it would throw at runtime if reversed).
///
/// All six scripts on the page are `defer`red (they must not block first
/// paint): vue2.js in <head> plus the five trailing scripts. `defer`
/// preserves document execution order (after parsing, in order, before
/// DOMContentLoaded), so vue2.js still runs before app.js (Vue defined by
/// then) and the dependencies above hold unchanged; the pins below fail
/// if either the deferral or the order regresses. Deferring only the two
/// small new scripts would break the Prism dependency (prism.min.js would
/// execute during parsing and auto-highlight on DOMContentLoaded).
#[test]
fn test_index_html_script_order() {
    let html = include_str!("../../resources/index.html");
    let vue = html
        .find("<script src=\"/static/js/vue2.js\" defer></script>")
        .expect("deferred vue2.js script tag missing from index.html");
    let prism_config = html
        .find("<script src=\"/static/prism-config.js\" defer></script>")
        .expect("deferred prism-config.js script tag missing from index.html");
    let prism = html
        .find("<script src=\"/static/js/prism.min.js\" defer></script>")
        .expect("deferred prism.min.js script tag missing from index.html");
    let inst = html
        .find("<script src=\"/static/inst-trans.js\" defer></script>")
        .expect("deferred inst-trans.js script tag missing from index.html");
    let app = html
        .find("<script src=\"/static/app.js\" defer></script>")
        .expect("deferred app.js script tag missing from index.html");
    let materialize = html
        .find("<script src=\"/static/js/materialize.min.js\" defer></script>")
        .expect("deferred materialize.min.js script tag missing from index.html");
    assert!(
        vue < app,
        "vue2.js must load before app.js in document order so Vue is defined when app.js runs (positions {vue} vs {app})"
    );
    assert!(
        prism_config < prism,
        "prism-config.js must be loaded before prism.min.js so Prism.manual is set first (positions {prism_config} vs {prism})"
    );
    assert!(
        inst < app,
        "inst-trans.js must be loaded before app.js (positions {inst} vs {app})"
    );
    assert!(
        materialize < prism_config && prism_config < inst && inst < prism && prism < app,
        "trailing scripts must keep document order: materialize < prism-config < inst-trans < prism < app (positions {materialize}, {prism_config}, {inst}, {prism}, {app})"
    );

    // main.css is referenced without the ?v=... cache-buster query string
    // (both the preload and the stylesheet reference): static_handler
    // serves project-edited files no-cache, so the version query string
    // was a redundant second cache strategy doing the same job.
    assert!(
        !html.contains("main.css?v="),
        "main.css must be referenced without a ?v= query string (served no-cache)"
    );
    assert!(
        html.contains("<link rel=\"preload\" href=\"/static/css/main.css\" as=\"style\"/>"),
        "main.css preload link (query-string-free) missing from index.html"
    );
    assert!(
        html.contains("<link rel=\"stylesheet\" href=\"/static/css/main.css\" />"),
        "main.css stylesheet link (query-string-free) missing from index.html"
    );
}

/// The `'unsafe-eval'` justification is pinned here (not just documented):
/// of the three vendored scripts, only `vue2.js` generates code at runtime
/// (its in-DOM template compiler transpiles via `new Function`). Prism's
/// `util.encode` is a plain regex/char-level HTML-entity encode with no
/// dynamic code generation, and Materialize carries no `eval(`/
/// `new Function` either — so `script-src 'unsafe-eval'` is justified
/// *only* by Vue 2. If a vendored update ever reintroduces
/// `eval`/`new Function` into prism.min.js or materialize.min.js, this
/// fails and forces the human decision that the README's CSP note
/// requires (the CSP would still allow the call, but the documentation
/// claim would be false). Conversely, if vue2.js drops `new Function`,
/// the directive can be removed and this test says so.
#[test]
fn test_unsafe_eval_justified_only_by_vue2() {
    // `include_str!` only accepts string literals, so no loop over paths.
    let prism: &str = include_str!("../../resources/static/js/prism.min.js");
    let materialize: &str = include_str!("../../resources/static/js/materialize.min.js");
    for (name, js) in [("prism.min.js", prism), ("materialize.min.js", materialize)] {
        for pattern in ["eval(", "new Function"] {
            assert!(
                !js.contains(pattern),
                "{name} contains `{pattern}` — 'unsafe-eval' must be justified only by vue2.js; review the vendored update before merging"
            );
        }
    }

    let vue: &str = include_str!("../../resources/static/js/vue2.js");
    assert!(
        vue.contains("new Function"),
        "vue2.js no longer calls new Function — 'unsafe-eval' may be removable from script-src (README CSP note)"
    );
}

/// Every frontend response must carry the strict Content-Security-Policy:
/// `script-src 'self'` (plus `'unsafe-eval'`, which Vue 2's in-DOM template
/// compiler requires) with no `'unsafe-inline'` — blocking remote/inline
/// scripts is the primary XSS exfiltration defense for this same-origin
/// app, so a regression that drops or loosens the header must fail here.
#[actix_web::test]
async fn test_static_responses_carry_csp_header() {
    let app = actix_test::init_service(
        App::new().default_service(web::to(crate::static_handler::serve_static)),
    )
    .await;

    // The index page.
    let req = actix_test::TestRequest::get().uri("/").to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 200);
    let csp = resp
        .headers()
        .get("Content-Security-Policy")
        .and_then(|v| v.to_str().ok())
        .expect("static response must carry a Content-Security-Policy header");

    assert!(
        csp.contains("default-src 'self'"),
        "CSP must pin default-src to 'self': {csp}"
    );
    let script_src = csp
        .split(';')
        .find(|d| d.trim_start().starts_with("script-src"))
        .unwrap_or("");
    assert!(
        script_src.contains("'self'"),
        "script-src must pin 'self': {csp}"
    );
    assert!(
        !script_src.contains("'unsafe-inline'"),
        "script-src must not allow inline scripts or javascript: URLs: {csp}"
    );
    // style-src has no 'unsafe-inline': index.html carries no <style> blocks
    // or style= attributes, and the app's JS sets styles via CSSOM property
    // assignment (which style-src does not govern).
    let style_src = csp
        .split(';')
        .find(|d| d.trim_start().starts_with("style-src"))
        .unwrap_or("");
    assert!(
        style_src.contains("'self'"),
        "style-src must pin 'self': {csp}"
    );
    assert!(
        !style_src.contains("'unsafe-inline'"),
        "style-src must not allow inline styles: {csp}"
    );
    assert!(
        csp.contains("connect-src 'self'"),
        "CSP must restrict XHR/fetch to same-origin: {csp}"
    );
    assert!(
        csp.contains("object-src 'none'"),
        "CSP must ban object embedding: {csp}"
    );
    assert!(
        csp.contains("base-uri 'none'"),
        "CSP must pin base-uri: {csp}"
    );
    assert!(
        csp.contains("frame-ancestors 'none'"),
        "CSP must block iframe embedding (clickjacking): {csp}"
    );

    // A direct asset path carries the same header.
    let req = actix_test::TestRequest::get()
        .uri("/static/app.js")
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 200);
    assert!(
        resp.headers().contains_key("Content-Security-Policy"),
        "asset responses must carry the CSP header too"
    );

    // A directory-like path serves index.html through serve_static's other
    // branch — it must carry the header too.
    let req = actix_test::TestRequest::get()
        .uri("/some/dir/")
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 200);
    assert!(
        resp.headers().contains_key("Content-Security-Policy"),
        "directory-slash responses must carry the CSP header too"
    );

    // The unknown-file 404 carries the header too: "every response
    // carries the CSP header" is the invariant (every path in
    // static_handler.rs's serve_static attaches it).
    let req = actix_test::TestRequest::get()
        .uri("/static/does-not-exist.js")
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 404);
    assert!(
        resp.headers().contains_key("Content-Security-Policy"),
        "404 responses must carry the CSP header too"
    );

    // The Node test file is excluded from the embedded resources (it is
    // test infrastructure, not a browser asset — see the filter in
    // build.rs) and must not be served.
    let req = actix_test::TestRequest::get()
        .uri("/static/inst-trans.test.js")
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 404);
}

/// Cache-Control values per asset class (pins
/// `static_handler::cache_control_for`): project-edited files are
/// `no-cache` so a server upgrade is picked up without a cache purge;
/// vendor assets are `public, max-age=31536000, immutable` because they
/// never change under a given binary. Extending the project-edited list
/// requires updating both `cache_control_for` and this test.
#[actix_web::test]
async fn test_static_responses_cache_control() {
    let app = actix_test::init_service(
        App::new().default_service(web::to(crate::static_handler::serve_static)),
    )
    .await;

    // Project-edited files — revalidated on every load (`no-cache`).
    // `/` serves `index.html` through serve_static's root branch.
    for uri in [
        "/",
        "/benchmark.html",
        "/static/app.js",
        "/static/inst-trans.js",
        "/static/css/main.css",
        "/static/prism-config.js",
        // ONE-RELEASE-CYCLE exception (see cache_control_for in
        // static_handler.rs): the vendored prism.min.js was replaced in
        // this release, so it revalidates once before returning to the
        // immutable class in the next release.
        "/static/js/prism.min.js",
    ] {
        let req = actix_test::TestRequest::get().uri(uri).to_request();
        let resp = actix_test::call_service(&app, req).await;
        assert_eq!(resp.status(), 200, "{uri} should be served");
        let cache_control = resp
            .headers()
            .get("Cache-Control")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("<no Cache-Control header>");
        assert_eq!(
            cache_control, "no-cache",
            "{uri} is a project-edited file and must be served no-cache (got {cache_control:?})"
        );
    }

    // Vendor assets — immutable, cacheable for a year.
    for uri in [
        "/static/js/materialize.min.js",
        "/static/js/vue2.js",
        "/static/css/materialize.min.css",
        "/static/css/prism.min.css",
        "/static/fonts/MaterialIcons-Regular.woff2",
    ] {
        let req = actix_test::TestRequest::get().uri(uri).to_request();
        let resp = actix_test::call_service(&app, req).await;
        assert_eq!(resp.status(), 200, "{uri} should be served");
        let cache_control = resp
            .headers()
            .get("Cache-Control")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("<no Cache-Control header>");
        assert_eq!(
            cache_control, "public, max-age=31536000, immutable",
            "{uri} is a vendor asset and must be served immutable (got {cache_control:?})"
        );
    }

    // A missing file is 404 (unknown paths are not served at all).
    let req = actix_test::TestRequest::get()
        .uri("/static/does-not-exist.js")
        .to_request();
    let resp = actix_test::call_service(&app, req).await;
    assert_eq!(resp.status(), 404);
}

/// The hidden benchmark page (`/benchmark.html`) is a PURE STATIC form
/// POST — no scripts at all (the report navigation is classic form
/// submission, so nothing on the page ever needs `eval()`/inline JS):
/// the form posts `application/x-www-form-urlencoded` to `/run_benchmark`
/// with a single `password` field, and a back-link returns to the
/// translator. `include_str!` (not a runtime `std::fs` read): Miri runs
/// the tests in isolation mode, where file-open syscalls are forbidden.
#[test]
fn test_benchmark_page_shape() {
    let html: &str = include_str!("../../resources/benchmark.html");

    assert!(
        html.contains("<form action=\"/run_benchmark\" method=\"post\""),
        "benchmark.html must POST to /run_benchmark with method=post"
    );
    assert!(
        html.contains("name=\"password\"") && html.contains("type=\"password\""),
        "benchmark.html must carry a password-type input named `password`"
    );
    assert!(
        !html.contains("<script"),
        "benchmark.html must be a pure static page with NO <script> tags (the rejected JS-driven design would need the static handler's CSP to host its scripts)"
    );
    assert!(
        html.contains("href=\"/\""),
        "benchmark.html must keep a back-link to the translator at /"
    );
}

/// The homepage footer links the hidden benchmark page — the entry
/// point for operators (the page itself is not discoverable from the
/// API surface). `include_str!`: Miri-safe (see above).
#[test]
fn test_index_html_footer_links_benchmark_page() {
    let html = include_str!("../../resources/index.html");
    assert!(
        html.contains("href=\"/benchmark.html\""),
        "index.html's footer must link the hidden benchmark page (/benchmark.html)"
    );
}

/// The embedded-file map (`static_handler::EMBEDDED_FILES`, built once
/// via `LazyLock` instead of per request) must contain the frontend
/// entry points `serve_static` resolves against, with non-empty
/// `&'static` bodies — pins the lookup keys without an HTTP round-trip.
#[test]
fn test_embedded_file_map_shape() {
    let files = &crate::static_handler::EMBEDDED_FILES;
    for key in [
        "index.html",
        "benchmark.html",
        "static/app.js",
        "static/inst-trans.js",
        "static/js/vue2.js",
    ] {
        let entry = files
            .get(key)
            .unwrap_or_else(|| panic!("{key:?} missing from the embedded file map"));
        assert!(!entry.data.is_empty(), "{key:?} has an empty embedded body");
        assert!(!entry.mime_type.is_empty(), "{key:?} has no mime type");
    }
    // Test infrastructure must not be embedded (build.rs filters
    // `*.test.js` out of the production web root).
    assert!(
        files.keys().all(|k| !k.ends_with(".test.js")),
        "a *.test.js file leaked into the embedded frontend"
    );
}
