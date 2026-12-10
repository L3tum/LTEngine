#!/usr/bin/env node
// Browser-level smoke check for the LTEngine frontend.
//
// Fetches the EXACT page and scripts served by a running ltengine binary
// (SMOKE_BASE_URL, set by run.sh — its default port is 5052; the 5050
// fallback below applies only when running this script directly against
// a server on ltengine's default port), executes them in jsdom with
// Materialize/Prism stubbed, and verifies:
//
//   1. the served page carries the strict Content-Security-Policy header
//      (jsdom does not enforce CSP in the browser sense; the header shape
//      is additionally pinned by the Rust static-handler tests);
//   2. clicking the nav API-key anchor runs setApiKey() — the action used
//      to be a `href="javascript:..."` anchor, which the CSP
//      (script-src without 'unsafe-inline') silently blocks;
//   3. clicking the theme anchor flips the color scheme to dark;
//   4. the /translate FormData carries the inst_trans_* constraint fields
//      as first-class fields (server-side scaffold assembly) plus the
//      persisted API key;
//   5. the request-code pane lists the inst_trans_* fields and redacts
//      the API key;
//   6. a stale /translate cycle's callback cannot display a ghost
//      translation (the transGeneration guard).
//
// This is the regression guard for CSP-blocked no-op nav actions and for
// the request lifecycle the server-side instTrans work depends on.
// Requires Node.js >= 18 (global fetch) and jsdom installed in this dir
// (`npm install` in smoke/).

const { JSDOM } = require('jsdom');

const BASE = (process.env.SMOKE_BASE_URL || 'http://127.0.0.1:5050').replace(/\/$/, '');

const EXPECTED_CSP =
    "default-src 'self'; script-src 'self' 'unsafe-eval'; style-src 'self'; " +
    "connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none';";

const failures = [];
function check(name, ok, detail) {
    if (ok) {
        console.log(`  ok  ${name}`);
    } else {
        failures.push(name);
        console.error(`FAIL  ${name}${detail ? ` — ${detail}` : ''}`);
    }
}

async function fetchText(path) {
    const resp = await fetch(BASE + path, { redirect: 'follow' });
    return {
        status: resp.status,
        csp: resp.headers.get('content-security-policy'),
        text: await resp.text()
    };
}

(async () => {
    // --- 1. Fetch the served page and assert the CSP header ---
    const page = await fetchText('/');
    check('GET / returns 200', page.status === 200, `got ${page.status}`);
    check('CSP header is the strict policy', page.csp === EXPECTED_CSP, `got: ${page.csp}`);

    // --- 2. Fetch the exact scripts the page executes (minus the ones we stub) ---
    const vue2 = (await fetchText('/static/js/vue2.js')).text;
    const instTrans = (await fetchText('/static/inst-trans.js')).text;
    const appJs = (await fetchText('/static/app.js')).text;
    const prismConfig = (await fetchText('/static/prism-config.js')).text;
    // prism.min.js is not fetched here: the page's Prism is stubbed in
    // beforeParse (window.Prism below), so only the *config* file — the
    // asset our load-order change introduced — is verified as served.
    check(
        'served scripts are non-empty',
        vue2.length > 1000 &&
            instTrans.length > 100 &&
            appJs.length > 1000 &&
            prismConfig.length > 0
    );

    // --- 3. Build the DOM from the served HTML (script tags stripped — we eval them ourselves) ---
    // The [^>]* tolerates attributes (the trailing scripts carry `defer`).
    const html = page.text.replace(/<script src="[^"]+"[^>]*><\/script>/g, '');

    const dom = new JSDOM(html, {
        url: BASE + '/',
        runScripts: 'dangerously',
        pretendToBeVisual: true,
        beforeParse(window) {
            // Materialize is stubbed: the app only calls M.Sidenav.init,
            // M.FormSelect.init, M.toast — none of which matter for nav wiring.
            window.M = {
                Sidenav: { init: () => [] },
                FormSelect: { init: () => {} },
                toast: () => {}
            };
            window.Prism = { highlight: (v) => v, languages: {} };
            // Deterministic API-key dialog answer.
            window.prompt = () => 'smoke-test-key';
            // jsdom has no matchMedia; report "light" so the scheme logic is deterministic.
            window.matchMedia = (q) => ({
                matches: false,
                media: q,
                addEventListener() {},
                removeEventListener() {}
            });
            // jsdom has no canvas; Materialize's dropdown width measurement calls
            // canvas.getContext('2d') inside async Vue ticks — give it a no-op
            // context so those ticks don't throw.
            window.HTMLCanvasElement.prototype.getContext = () => ({
                measureText: () => ({ width: 0 })
            });
        }
    });
    const { window } = dom;

    // --- 4. Execute the served scripts in page order (head → end of body) ---
    // (prism.min.js is the stubbed one; the config file runs exactly where
    // index.html places it — before the Prism load.)
    window.eval(vue2);
    window.eval(prismConfig);
    check(
        'prism-config.js sets window.Prism.manual before Prism loads',
        window.Prism && window.Prism.manual === true
    );
    window.eval(instTrans);
    window.eval(appJs);

    // jsdom fired DOMContentLoaded during construction, BEFORE app.js
    // registered its listener — re-dispatch so the app's init handler runs.
    window.document.dispatchEvent(new window.Event('DOMContentLoaded'));

    // --- 5. Assert the nav actions now do something (previously silent no-ops) ---
    const apiKeyAnchor = window.document.querySelector('a[data-action="set-api-key"]');
    check(
        'API-key anchor exists and is not a javascript: href',
        !!apiKeyAnchor && (apiKeyAnchor.getAttribute('href') || '') !== 'javascript:void(0)',
        `href=${apiKeyAnchor && apiKeyAnchor.getAttribute('href')}`
    );

    apiKeyAnchor.dispatchEvent(new window.Event('click', { bubbles: true }));
    check(
        'clicking API-key anchor writes the key to localStorage',
        window.localStorage.getItem('api_key') === 'smoke-test-key',
        `api_key=${window.localStorage.getItem('api_key')}`
    );
    check(
        'Vue app received the API key',
        window._vueApp && window._vueApp.apiKey === 'smoke-test-key',
        `apiKey=${window._vueApp && window._vueApp.apiKey}`
    );

    const schemeAnchor = window.document.querySelector('a[data-action="toggle-scheme"]');
    check(
        'theme anchor exists and is not a javascript: href',
        !!schemeAnchor && (schemeAnchor.getAttribute('href') || '') !== 'javascript:void(0)',
        `href=${schemeAnchor && schemeAnchor.getAttribute('href')}`
    );

    schemeAnchor.dispatchEvent(new window.Event('click', { bubbles: true }));
    check(
        'clicking theme anchor switches scheme to dark',
        window.localStorage.getItem('scheme') === 'dark',
        `scheme=${window.localStorage.getItem('scheme')}`
    );

    // --- 6. /translate FormData assembly (instTrans mode) + API-key redaction ---
    const app = window._vueApp;
    check('Vue app is mounted', !!app);

    // Wait for the mount-time /frontend/settings round-trip to settle: its
    // callback pre-selects instTransMode from the server-level default
    // syntax (settings.translationSyntax === "index-translate"), so app
    // state set before it lands would be squashed by it (the smoke server
    // runs the default syntax — a locally set instTransMode=true would be
    // reset to false). `settings` is data-initialized to `{}`, so wait for
    // a field only the server response provides.
    for (let i = 0; i < 100 && app.settings.translationSyntax === undefined; i++) {
        await new Promise((r) => setTimeout(r, 10));
    }
    check('/frontend/settings response has landed', app.settings.translationSyntax !== undefined);

    // Capture the XHR the app issues for /translate. Installed after the
    // mount-time /frontend/settings and /languages XHRs, so only app-driven
    // request cycles are captured.
    const capturedRequests = [];
    window.XMLHttpRequest = function () {
        return {
            url: null,
            method: null,
            sentData: null,
            open(m, u) {
                this.method = m;
                this.url = u;
            },
            setRequestHeader() {},
            send(data) {
                this.sentData = data;
                capturedRequests.push(this);
            },
            abort() {},
            onload: null,
            onerror: null
        };
    };

    app.apiKey = 'smoke-test-key';
    app.instTransMode = true;
    app.instTransHard = '保持简短\n使用敬语';
    app.instTransSoft = '正式语气';
    app.instTransGenre = '小说';
    app.inputText = 'hello world';
    app.frontendTimeout = 1; // fast debounce

    app.handleInput();
    await new Promise((r) => setTimeout(r, 50)); // wait out the debounce
    const translateReq = capturedRequests.find((r) => r && r.url === BASE + '/translate');
    check('a /translate request was issued', !!translateReq);
    const fd = translateReq && translateReq.sentData;
    if (fd) {
        check(
            '/translate FormData carries the raw text (unwrapped)',
            fd.get('q') === 'hello world',
            `q=${fd.get('q')}`
        );
        check(
            '/translate FormData requests index-translate syntax',
            fd.get('syntax') === 'index-translate',
            `syntax=${fd.get('syntax')}`
        );
        check(
            '/translate FormData carries inst_trans_hard as a first-class field',
            fd.get('inst_trans_hard') === '保持简短\n使用敬语',
            `hard=${fd.get('inst_trans_hard')}`
        );
        check(
            '/translate FormData carries inst_trans_soft as a first-class field',
            fd.get('inst_trans_soft') === '正式语气',
            `soft=${fd.get('inst_trans_soft')}`
        );
        check(
            '/translate FormData carries inst_trans_genre as a first-class field',
            fd.get('inst_trans_genre') === '小说',
            `genre=${fd.get('inst_trans_genre')}`
        );
        check(
            '/translate FormData carries the persisted API key',
            fd.get('api_key') === 'smoke-test-key',
            `api_key=${fd.get('api_key')}`
        );

        // The request-code pane is a copy-paste template: the inst_trans_*
        // fields must appear in it, and the API key must be redacted. (Vue 2
        // computed properties resolve to values on the instance —
        // `requestCode` is already the string.)
        const code = app.requestCode;
        check(
            'request-code pane lists the inst_trans_* fields',
            code.includes('inst_trans_hard') &&
                code.includes('inst_trans_soft') &&
                code.includes('inst_trans_genre'),
            `instTransMode=${app.instTransMode}\n` + code
        );
        check(
            'request-code pane redacts the API key',
            code.includes('api_key: "***"') && !code.includes('smoke-test-key'),
            code
        );

        // --- 7. Ghost-translation guard (transGeneration) ---
        // Advance the generation counter (as deleteText() / emptying the
        // input does) and fire the captured cycle's onload with a result:
        // the stale callback must NOT display it.
        app.transGeneration += 1;
        const before = app.translatedText;
        translateReq.onload.call({
            status: 200,
            response: JSON.stringify({ translatedText: 'GHOST' })
        });
        await new Promise((r) => setTimeout(r, 10));
        check(
            'stale /translate callback does not display a ghost translation',
            app.translatedText === before && app.translatedText !== 'GHOST',
            `translatedText=${JSON.stringify(app.translatedText)}`
        );
    }

    // --- 8. Language swap resets the instTrans constraint fields ---
    // The constraints were written for the previous TARGET language, so
    // swapLangs() starts them fresh (app.js): hard/soft cleared, genre back
    // to the neutral default. Wait for the mount-time /languages XHR to
    // land (the swap validity check consults the target language's
    // targets list).
    for (let i = 0; i < 100 && !(app.langs && app.langs.length > 0); i++) {
        await new Promise((r) => setTimeout(r, 10));
    }
    check('/languages response has landed', !!(app.langs && app.langs.length > 0));
    if (app.langs && app.langs.length > 0) {
        app.sourceLang = 'en';
        app.targetLang = 'zh-Hans';
        app.instTransHard = '保持简短';
        app.instTransSoft = '正式语气';
        app.instTransGenre = '小说';
        app.translatedText = '';
        app.swapLangs();
        check(
            'swapLangs swaps source and target',
            app.sourceLang === 'zh-Hans' && app.targetLang === 'en',
            `source=${app.sourceLang} target=${app.targetLang}`
        );
        check(
            'swapLangs clears the instTrans constraints (written for the old target)',
            app.instTransHard === '' && app.instTransSoft === '' && app.instTransGenre === '文本',
            `hard=${JSON.stringify(app.instTransHard)} soft=${JSON.stringify(app.instTransSoft)} genre=${JSON.stringify(app.instTransGenre)}`
        );
    }

    // --- Report ---
    if (failures.length > 0) {
        console.error(`\nSMOKE FAILED (${failures.length} check(s)): ${failures.join('; ')}`);
        process.exit(1);
    }
    console.log('\nSMOKE PASSED — all frontend checks green.');
})().catch((err) => {
    console.error(`\nSMOKE FAILED (exception): ${(err && err.stack) || err}`);
    process.exit(1);
});
