// @license magnet:?xt=urn:btih:0b31508aeb0634b347b8270c7bee4d411b5d4109&dn=agpl-3.0.txt AGPL-3.0
// Prism configuration — must be loaded BEFORE /static/js/prism.min.js:
// the vendored Prism reads window.Prism.manual once at load time and,
// otherwise, auto-highlights on DOMContentLoaded. The app highlights
// through Vue filters instead, so auto-highlighting is disabled here.
// This lives in its own file because the page's Content-Security-Policy
// forbids inline scripts (Architecture review: it used to be mixed into
// inst-trans.js, which forced a three-way script-order dependency in
// index.html).
if (typeof window !== "undefined") {
    window.Prism = window.Prism || {};
    window.Prism.manual = true;
}
// @license-end
