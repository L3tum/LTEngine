// @license magnet:?xt=urn:btih:0b31508aeb0634b347b8270c7bee4d411b5d4109&dn=agpl-3.0.txt AGPL-3.0
// API host/endpoint
var BaseUrl = window.location.protocol + '//' + window.location.host + '';
var htmlRegex = /<(.*)>.*?|<(.*)\/>/;

// =====================================================================
// instTrans mode (bilibili Index-Translate constrained translation)
// The pure helper (instTransConstraintLines) lives in /static/inst-trans.js,
// loaded before this file, so it can be sanity-tested with node
// (see inst-trans.test.js, run with `node --test inst-trans.test.js`).
//
// Constraints are sent as first-class request fields (inst_trans_hard /
// inst_trans_soft / inst_trans_genre); the SERVER assembles the
// instruction scaffold, validates it against the chunk/char limits, and
// mirrors the raw text's trailing punctuation onto the result.
// =====================================================================

document.addEventListener('DOMContentLoaded', function () {
    var sidenavElems = document.querySelectorAll('.sidenav');
    var sidenavInstances = M.Sidenav.init(sidenavElems);

    // The nav actions used to be `href="javascript:..."` anchors, which
    // the page's Content-Security-Policy (script-src without
    // 'unsafe-inline') blocks — wire them as real click handlers instead.
    document.querySelectorAll('a[data-action]').forEach(function (anchor) {
        anchor.addEventListener('click', function (event) {
            event.preventDefault();
            var action = anchor.getAttribute('data-action');
            if (action === 'set-api-key') {
                setApiKey();
            } else if (action === 'toggle-scheme') {
                toggleColorScheme();
            }
        });
    });

    var app = new Vue({
        el: '#app',
        delimiters: ['[[', ']]'],
        data: {
            BaseUrl: BaseUrl,
            loading: true,
            error: '',
            langs: [],
            settings: {},
            sourceLang: '',
            targetLang: '',
            apiKey: localStorage.getItem('api_key') || '',

            // URL query parameters, parsed ONCE at page load (not on
            // every keystroke): updateQueryParam() mutates this object
            // in place (no serialization), and commitUrlParams()
            // serializes it once per handleInput call and only calls
            // history.replaceState when the derived query string
            // actually changes.
            urlParams: new URLSearchParams(window.location.search),

            loadingTranslation: false,
            inputText: '',
            inputTextareaHeight: 250,
            translatedText: '',
            output: '',
            charactersLimit: -1,

            detectedLangText: '',

            copyTextLabel: 'Copy text',

            // Pre-settings fallback debounce delay (ms) — matches the
            // server's FRONTEND_DEBOUNCE_MS default; /frontend/settings
            // overrides this once it resolves (on its error path the fetch
            // fails without touching this field, so this value stays).
            frontendTimeout: 1000,
            tone: 'neutral',

            instTransMode: false,
            instTransHard: '',
            instTransSoft: '',
            instTransGenre: '文本',
            // Request-generation counter: a late callback from a previous
            // (aborted/replaced) /translate cycle must not overwrite the
            // newest request's abort handle, result, or detected-language
            // label.
            transGeneration: 0,

            // /translate debounce timer handle (set/cleared in
            // handleInput); declared here instead of surfacing as an
            // undeclared reactive property.
            timeout: null
        },
        watch: {
            // Textarea auto-height moved out of the generic `updated`
            // hook: `updated` ran on EVERY reactive change (loading
            // state, error, output, ...), and each scrollHeight read
            // forced a reflow on every keystroke. Watchers fire only
            // when the text actually changes — and they fire BEFORE
            // the DOM updates, so the scrollHeight reads are deferred
            // with $nextTick.
            inputText: function () {
                var self = this;
                this.$nextTick(function () {
                    self.updateTextareaHeights();
                });
            },
            translatedText: function () {
                var self = this;
                this.$nextTick(function () {
                    self.updateTextareaHeights();
                });
            }
        },
        mounted: function () {
            var self = this;
            // Expose the app instance so setApiKey() can update its live apiKey without re-instantiating the app.
            window._vueApp = self;
            self.$el.classList.add('loaded');

            var settingsRequest = new XMLHttpRequest();
            settingsRequest.open('GET', BaseUrl + '/frontend/settings', true);

            var langsRequest = new XMLHttpRequest();
            langsRequest.open('GET', BaseUrl + '/languages', true);

            settingsRequest.onload = function () {
                if (this.status >= 200 && this.status < 400) {
                    self.settings = JSON.parse(this.response);
                    self.sourceLang = self.settings.language.source.code;
                    self.targetLang = self.settings.language.target.code;
                    self.tone = self.settings.tone ? self.settings.tone[0] : 'neutral';
                    self.charactersLimit = self.settings.charLimit;
                    // Server-side request-debounce delay (ms); fall back
                    // to the server default (1000 ms) when absent.
                    self.frontendTimeout = self.settings.frontendTimeout || 1000;
                    // Pre-select the instTrans switch when the server-level
                    // default syntax is index-translate (the server is
                    // configured for the Index-Translate model family).
                    self.instTransMode = self.settings.translationSyntax === 'index-translate';

                    if (langsRequest.response) {
                        handleLangsResponse(self, langsRequest);
                    } else {
                        langsRequest.onload = function () {
                            handleLangsResponse(self, this);
                        };
                    }
                } else {
                    self.error = 'Cannot load /frontend/settings';
                    self.loading = false;
                }
            };

            settingsRequest.onerror = function () {
                self.error = 'Cannot load /frontend/settings';
                self.loading = false;
            };

            langsRequest.onerror = function () {
                self.error = 'Cannot load /languages';
                self.loading = false;
            };

            settingsRequest.send();
            langsRequest.send();
        },
        updated: function () {
            // NOTE: no M.FormSelect.init() here. The language selects are
            // native <select> elements (class="browser-default") — the
            // vendored Materialize 1.0.0 FormSelect constructor returns
            // early for them (no widget is built, el.M_FormSelect is
            // never set, getInstance() returns undefined), so
            // re-initializing on every reactive update was a no-op.
            // Vue's v-model keeps the native selects in sync with
            // sourceLang/targetLang, and updateSelectedAttribute() below
            // keeps their `selected` attribute and width aligned.

            if (this.$refs.inputTextarea) {
                // Don't steal focus while the user is typing in an instTrans field
                // or toggling the instTrans switch (panel + switch row).
                var activeEl = document.activeElement;
                var typingInInstTrans = !!(
                    activeEl &&
                    activeEl.closest &&
                    activeEl.closest('.inst-trans-panel, .inst-trans-row')
                );
                if (!typingInInstTrans) {
                    this.$refs.inputTextarea.focus();
                }
                // Textarea auto-height now lives in the
                // inputText/translatedText watchers (shared by
                // updateTextareaHeights) so scrollHeight reads no
                // longer run on every reactive update.
            }

            // Update "selected" attribute (to overcome a vue.js limitation)
            // but properly display checkmarks on supported browsers.
            // Also change the <select> width value depending on the <option> length
            if (this.$refs.sourceLangDropdown) {
                updateSelectedAttribute(this.$refs.sourceLangDropdown, this.sourceLang);
            }

            if (this.$refs.targetLangDropdown) {
                updateSelectedAttribute(this.$refs.targetLangDropdown, this.targetLang);
            }

            if (this.$refs.toneDropdown) {
                updateSelectedAttribute(this.$refs.toneDropdown, this.tone);
            }
        },
        computed: {
            timingDisplay: function () {
                if (!this.output) return '';
                try {
                    var res = JSON.parse(this.output);
                    if (!res.reports || !res.reports.performance) return '';
                    var perf = res.reports.performance;
                    var detectMs = perf.detect ? perf.detect.total_ms : null;
                    var translateMs = perf.translate.total_ms;
                    var s = '';
                    if (detectMs !== null) {
                        s += (detectMs / 1000).toFixed(1) + 's · ';
                    }
                    s += (translateMs / 1000).toFixed(1) + 's';
                    return s;
                } catch (e) {
                    return '';
                }
            },
            cleanupDisplay: function () {
                if (!this.output) return '';
                try {
                    var res = JSON.parse(this.output);
                    if (!res.reports || !res.reports.cleanup) return '';
                    var c = res.reports.cleanup;
                    if (c.removed > 0 || c.replaced > 0) {
                        return 'removed: ' + c.removed + ', replaced: ' + c.replaced;
                    }
                } catch (e) {
                    console.warn('Failed to parse cleanup display', e);
                }
                return '';
            },
            requestCode: function () {
                // The web UI sends the raw text plus first-class
                // inst_trans_* fields; the server assembles the scaffold.
                // (This pane is a JSON copy-paste template — the same
                // fields work in JSON, form, or multipart requests.)
                var lines = [
                    'const res = await fetch("' + this.BaseUrl + '/translate", {',
                    '\tmethod: "POST",',
                    '\tbody: JSON.stringify({',
                    '\t\tq: ' + this.$options.filters.escape(this.inputText) + ',',
                    '\t\tsource: ' + this.$options.filters.escape(this.sourceLang) + ',',
                    '\t\ttarget: ' + this.$options.filters.escape(this.targetLang) + ',',
                    '\t\ttone: ' + this.$options.filters.escape(this.tone) + ',',
                    '\t\tformat: "' + (this.isHtml ? 'html' : 'text') + '",'
                ];
                if (this.instTransMode) {
                    lines.push('\t\tsyntax: "index-translate",');
                    var instFields = instTransRequestFields(
                        this.instTransHard,
                        this.instTransSoft,
                        this.instTransGenre
                    );
                    if (instFields.hard !== undefined) {
                        lines.push(
                            '\t\tinst_trans_hard: ' +
                                this.$options.filters.escape(instFields.hard) +
                                ','
                        );
                    }
                    if (instFields.soft !== undefined) {
                        lines.push(
                            '\t\tinst_trans_soft: ' +
                                this.$options.filters.escape(instFields.soft) +
                                ','
                        );
                    }
                    if (instFields.genre !== undefined) {
                        lines.push(
                            '\t\tinst_trans_genre: ' +
                                this.$options.filters.escape(instFields.genre) +
                                ','
                        );
                    }
                }
                // Never display the API key in the request pane (it is
                // persisted in localStorage for convenience; the pane is a
                // copy-paste template, so redact it).
                if (this.apiKey) {
                    lines.push('\t\tapi_key: "***",');
                }
                lines.push('\t}),');
                lines.push('\theaders: { "Content-Type": "application/json" }');
                lines.push('});');
                lines.push('');
                lines.push('console.log(await res.json());');
                return lines.join('\n');
            },
            isHtml: function () {
                return htmlRegex.test(this.inputText);
            },
            targetLangs: function () {
                if (!this.sourceLang) return this.langs;
                else {
                    var lang = this.langs.find((l) => l.code === this.sourceLang);
                    if (!lang) return this.langs;
                    var tgtLangs = lang.targets.map((t) => this.langs.find((l) => l.code === t));
                    tgtLangs.sort(function (a, b) {
                        return a.name.localeCompare(b.name);
                    });
                    return tgtLangs;
                }
            }
        },
        filters: {
            escape: function (v) {
                return JSON.stringify(v);
            },
            // Prism.highlight re-parses the whole string on every call, and
            // `requestCode` re-evaluates on every keystroke (it depends on
            // inputText) — at the 50k-char limit that is O(n²) syntax
            // highlighting on a growing string. Above the threshold the
            // pane skips highlighting (a cosmetic loss in a copy-paste
            // template) and HTML-escapes instead — required because the
            // pane is injected via v-html.
            // The 5000 threshold is deliberately ≈ the server's default --chunk-size (5000), so text up to one chunk still gets highlighted.
            highlight: function (v) {
                if (typeof v === 'string' && v.length > 5000) {
                    return v.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
                }
                return Prism.highlight(v, Prism.languages.javascript, 'javascript');
            }
        },
        methods: {
            updateTextareaHeights: function () {
                if (!this.$refs.inputTextarea) {
                    return;
                }

                if (this.inputText === '') {
                    this.$refs.inputTextarea.style.height = this.inputTextareaHeight + 'px';
                    this.$refs.translatedTextarea.style.height = this.inputTextareaHeight + 'px';
                } else {
                    this.$refs.inputTextarea.style.height =
                        this.$refs.translatedTextarea.style.height = '1px';
                    this.$refs.inputTextarea.style.height =
                        Math.max(
                            this.inputTextareaHeight,
                            this.$refs.inputTextarea.scrollHeight + 32
                        ) + 'px';
                    this.$refs.translatedTextarea.style.height =
                        Math.max(
                            this.inputTextareaHeight,
                            this.$refs.translatedTextarea.scrollHeight + 32
                        ) + 'px';
                }
            },
            abortPreviousTransRequest: function () {
                if (this.transRequest) {
                    this.transRequest.abort();
                    this.transRequest = null;
                }
            },
            swapLangs: function (e) {
                // Make sure that we can swap
                // by checking that the current target language
                // has source language as target
                var tgtLang = this.langs.find((l) => l.code === this.targetLang);
                if (tgtLang.targets.indexOf(this.sourceLang) === -1) return; // Not supported

                var t = this.sourceLang;
                this.sourceLang = this.targetLang;
                this.targetLang = t;
                this.inputText = this.translatedText;
                this.translatedText = '';
                // Constraints were written for the previous target language; start fresh.
                this.instTransHard = '';
                this.instTransSoft = '';
                this.instTransGenre = '文本';
                this.handleInput(e);
            },
            dismissError: function () {
                this.error = '';
            },
            getQueryParam: function (key) {
                // Read from the params parsed once at page load (data)
                // instead of re-parsing window.location.search.
                return this.urlParams.get(key);
            },
            updateQueryParam: function (key, value) {
                // Set-only step: handleInput sets all four params and
                // commits them with ONE serialization pass (see
                // commitUrlParams), so the query string is no longer
                // re-serialized after every individual set (that was
                // four O(n) serializations per keystroke over the
                // input text).
                this.urlParams.set(key, value);
            },
            commitUrlParams: function () {
                var newSearch = '?' + this.urlParams.toString();
                // replaceState (not pushState): handleInput commits the
                // params once per keystroke, so pushState would flood
                // the history stack (and eventually hit browser
                // limits).
                // Only write to history when the query string actually
                // changed: while typing, only `q` differs from the
                // previous commit, so this issues one replaceState per
                // keystroke.
                if (newSearch !== window.location.search) {
                    history.replaceState(null, '', window.location.pathname + newSearch);
                }
            },
            handleInput: function (e) {
                this.updateQueryParam('source', this.sourceLang);
                this.updateQueryParam('target', this.targetLang);
                this.updateQueryParam('tone', this.tone);
                this.updateQueryParam('q', this.inputText);
                // One serialization + at most one history write per
                // keystroke (was one serialization per set: four).
                this.commitUrlParams();

                if (this.timeout) clearTimeout(this.timeout);
                this.timeout = null;

                this.detectedLangText = '';

                if (this.inputText === '') {
                    // Invalidate any in-flight /translate cycle: a late
                    // callback from the previous (now-deleted) text must
                    // not display a "ghost" translation.
                    this.transGeneration += 1;
                    this.translatedText = '';
                    this.output = '';
                    this.abortPreviousTransRequest();
                    this.loadingTranslation = false;
                    return;
                }

                var self = this;

                self.loadingTranslation = true;
                // Events from the instTrans constraint panel use a longer
                // debounce so a typing pause mid-constraint doesn't re-run
                // the whole translation on every pause.
                var delay = self.frontendTimeout;
                if (e && e.target && e.target.closest && e.target.closest('.inst-trans-panel')) {
                    delay = self.frontendTimeout * 3;
                }
                this.timeout = setTimeout(function () {
                    // Generation counter: a late callback from a previous
                    // (aborted) /translate cycle must not overwrite the
                    // newest request's abort handle, result, or the
                    // detected-language label.
                    self.transGeneration += 1;
                    var generation = self.transGeneration;

                    self.abortPreviousTransRequest();

                    // The raw text goes to the server unwrapped: language
                    // detection (source=auto) and trailing-punctuation
                    // mirroring both run against it server-side.
                    var rawText = self.inputText;

                    var instFields = instTransRequestFields(
                        self.instTransHard,
                        self.instTransSoft,
                        self.instTransGenre
                    );

                    var request = new XMLHttpRequest();
                    self.transRequest = request;

                    var data = new FormData();
                    data.append('q', rawText);
                    data.append('source', self.sourceLang);
                    data.append('target', self.targetLang);
                    data.append('format', self.isHtml ? 'html' : 'text');
                    data.append('tone', self.tone);
                    if (self.instTransMode) {
                        data.append('syntax', 'index-translate');
                        // Server-side assembly: constraints travel as
                        // first-class fields (one per line). The server
                        // builds the scaffold, validates it against the
                        // chunk/char limits (400 when it would exceed
                        // them), and mirrors the raw text's trailing
                        // punctuation onto the result.
                        if (instFields.hard !== undefined) {
                            data.append('inst_trans_hard', instFields.hard);
                        }
                        if (instFields.soft !== undefined) {
                            data.append('inst_trans_soft', instFields.soft);
                        }
                        if (instFields.genre !== undefined) {
                            data.append('inst_trans_genre', instFields.genre);
                        }
                    }
                    data.append('api_key', self.apiKey);
                    data.append('enable_cleanup_reporting', 'true');
                    data.append('enable_performance_reporting', 'true');

                    request.open('POST', BaseUrl + '/translate', true);

                    request.onload = function () {
                        if (generation !== self.transGeneration) return; // stale cycle
                        try {
                            if (this.status === 400) {
                                if (self.refreshOnce()) return;
                            }

                            var res = JSON.parse(this.response);
                            // Success!
                            if (res.translatedText !== undefined) {
                                self.translatedText = res.translatedText;
                                self.loadingTranslation = false;
                                self.output = JSON.stringify(res, null, 4);
                                if (
                                    self.sourceLang == 'auto' &&
                                    res.detectedLanguage !== undefined
                                ) {
                                    var lang = self.langs.find(
                                        (l) => l.code === res.detectedLanguage.language
                                    );
                                    self.detectedLangText =
                                        ': ' +
                                        (lang !== undefined
                                            ? lang.name
                                            : res.detectedLanguage.language) +
                                        ' (' +
                                        res.detectedLanguage.confidence +
                                        '%)';
                                }
                            } else {
                                throw new Error(res.error || 'Unknown error');
                            }
                        } catch (e) {
                            self.error = e.message;
                            self.output = '';
                            self.loadingTranslation = false;
                        }
                    };

                    request.onerror = function () {
                        if (generation !== self.transGeneration) return; // stale cycle
                        self.error = 'Cannot load /translate';
                        self.output = '';
                        self.loadingTranslation = false;
                    };

                    request.send(data);
                }, delay);
            },
            copyText: function (e) {
                e.preventDefault();
                this.$refs.translatedTextarea.select();
                this.$refs.translatedTextarea.setSelectionRange(
                    0,
                    9999999
                ); /* For mobile devices */
                document.execCommand('copy');

                if (this.copyTextLabel === 'Copy text') {
                    this.copyTextLabel = 'Copied';
                    var self = this;
                    setTimeout(function () {
                        self.copyTextLabel = 'Copy text';
                    }, 1500);
                }
            },
            deleteText: function (e) {
                e.preventDefault();
                // Same as the empty-input path in handleInput: invalidate
                // the current cycle so a late /translate callback cannot
                // display the just-deleted text (ghost translation), and
                // stop the progress bar (the aborted request will never
                // fire its onload).
                this.transGeneration += 1;
                this.abortPreviousTransRequest();
                this.inputText = this.translatedText = this.output = '';
                this.loadingTranslation = false;
                this.$refs.inputTextarea.focus();
            },
            refreshOnce: function () {
                var lastRefreshed = parseInt(localStorage.getItem('refreshed') || 0);
                var now = new Date().getTime();
                if (now - lastRefreshed > 1000 * 60 * 1) {
                    localStorage.setItem('refreshed', now);
                    window.location.reload();
                    return true;
                }
                return false;
            }
        }
    });
});

/**
 * @param {object} self
 * @param {XMLHttpRequest} response
 */
function handleLangsResponse(self, response) {
    if (response.status >= 200 && response.status < 400) {
        self.langs = JSON.parse(response.response);

        if (self.langs.length === 0) {
            self.loading = false;
            self.error = 'No languages available. Did you install the models correctly?';
            return;
        }

        // Make sure first letter is uppercase
        self.langs.forEach((l) => {
            if (!l.name) return;
            l.name = l.name[0].toUpperCase() + l.name.slice(1);
        });

        self.langs.push({
            name: 'Auto Detect',
            code: 'auto',
            targets: self.langs.map((l) => l.code)
        });

        var sourceLanguage = self.langs.find((l) => l.code === self.getQueryParam('source'));
        var targetLanguage = self.langs.find((l) => l.code === self.getQueryParam('target'));
        var toneQuery = self.getQueryParam('tone');

        if (sourceLanguage) {
            self.sourceLang = sourceLanguage.code;
        }

        if (targetLanguage) {
            self.targetLang = targetLanguage.code;
        }

        if (toneQuery && ['neutral', 'formal', 'informal'].includes(toneQuery)) {
            self.tone = toneQuery;
        }

        var defaultText = self.getQueryParam('q');

        if (defaultText) {
            self.inputText = defaultText;
            self.handleInput(new Event('none'));
        }
    } else {
        self.error = 'Cannot load /languages';
    }

    self.loading = false;
}

/**
 * @param {object} langDropdown
 * @param {string} lang
 */
function updateSelectedAttribute(langDropdown, lang) {
    for (var child of langDropdown.children) {
        if (child.value === lang) {
            child.setAttribute('selected', '');
            langDropdown.style.width = getTextWidth(child.text) + 24 + 'px';
        } else {
            child.removeAttribute('selected');
        }
    }
}

function getTextWidth(text) {
    var canvas = getTextWidth.canvas || (getTextWidth.canvas = document.createElement('canvas'));
    var ctx = canvas.getContext('2d');
    ctx.font = 'bold 16px sans-serif';
    var textWidth = Math.ceil(ctx.measureText(text).width);
    return textWidth;
}

function setApiKey() {
    var prevKey = localStorage.getItem('api_key') || '';
    var newKey = '';
    newKey = window.prompt(
        'Type in your API Key. If you need an API key, press the "Get API Key" link.',
        prevKey
    );
    if (newKey === null) newKey = '';

    localStorage.setItem('api_key', newKey);
    if (window._vueApp) {
        window._vueApp.apiKey = newKey;
    }
}

// Color scheme handling
function getPreferredColorScheme() {
    var systemScheme = 'light';
    if (window.matchMedia('(prefers-color-scheme: dark)').matches) {
        systemScheme = 'dark';
    }
    var chosenScheme = systemScheme;

    if (localStorage.getItem('scheme')) {
        chosenScheme = localStorage.getItem('scheme');
    }

    if (systemScheme === chosenScheme) {
        localStorage.removeItem('scheme');
    }

    return chosenScheme;
}

// Write chosen color scheme to local storage
// Unless the system scheme matches the stored scheme, in which case... remove from local storage
function savePreferredColorScheme(scheme) {
    var systemScheme = 'light';

    if (window.matchMedia('(prefers-color-scheme: dark)').matches) {
        systemScheme = 'dark';
    }

    if (systemScheme === scheme) {
        localStorage.removeItem('scheme');
    } else {
        localStorage.setItem('scheme', scheme);
    }
}

// Get the current scheme, and apply the opposite
function toggleColorScheme() {
    var newScheme = 'light';
    var scheme = getPreferredColorScheme();
    if (scheme === 'light') {
        newScheme = 'dark';
    }

    applyPreferredColorScheme(newScheme);
}

// Apply the chosen color scheme by traversing stylesheet rules, and applying a medium.
function applyPreferredColorScheme(scheme) {
    for (var s = 0; s < document.styleSheets.length; s++) {
        for (var i = 0; i < document.styleSheets[s].cssRules.length; i++) {
            var rule = document.styleSheets[s].cssRules[i];
            if (rule && rule.media && rule.media.mediaText.includes('prefers-color-scheme')) {
                switch (scheme) {
                    case 'light':
                        rule.media.appendMedium('original-prefers-color-scheme');
                        if (rule.media.mediaText.includes('light'))
                            rule.media.deleteMedium('(prefers-color-scheme: light)');
                        if (rule.media.mediaText.includes('dark'))
                            rule.media.deleteMedium('(prefers-color-scheme: dark)');
                        break;
                    case 'dark':
                        rule.media.appendMedium('(prefers-color-scheme: light)');
                        rule.media.appendMedium('(prefers-color-scheme: dark)');
                        if (rule.media.mediaText.includes('original'))
                            rule.media.deleteMedium('original-prefers-color-scheme');
                        break;
                    default:
                        rule.media.appendMedium('(prefers-color-scheme: dark)');
                        if (rule.media.mediaText.includes('light'))
                            rule.media.deleteMedium('(prefers-color-scheme: light)');
                        if (rule.media.mediaText.includes('original'))
                            rule.media.deleteMedium('original-prefers-color-scheme');
                        break;
                }
            }
        }
    }

    savePreferredColorScheme(scheme);
}

applyPreferredColorScheme(getPreferredColorScheme());

// @license-end
