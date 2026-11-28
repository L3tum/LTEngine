// @license magnet:?xt=urn:btih:0b31508aeb0634b347b8270c7bee4d411b5d4109&dn=agpl-3.0.txt AGPL-3.0
// API host/endpoint
var BaseUrl = window.location.protocol + "//" + window.location.host + "" ;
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

document.addEventListener('DOMContentLoaded', function(){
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
        delimiters: ['[[',']]'],
        data: {
            BaseUrl: BaseUrl,
            loading: true,
            error: "",
            langs: [],
            settings: {},
            sourceLang: "",
            targetLang: "",
            apiKey: localStorage.getItem("api_key") || "",

            loadingTranslation: false,
            inputText: "",
            inputTextareaHeight: 250,
            savedTanslatedText: "",
            translatedText: "",
            output: "",
            charactersLimit: -1,

            detectedLangText: "",

            copyTextLabel: "Copy text",

            suggestions: false,
            isSuggesting: false,

            supportedFilesFormat : [],
            translationType: "text",
            inputFile: false,
            loadingFileTranslation: false,
            translatedFileUrl: false,
            filesTranslation: true,
            frontendTimeout: 500,
            tone: "neutral",

            instTransMode: false,
            instTransHard: "",
            instTransSoft: "",
            instTransGenre: "文本",
            // Request-generation counter: a late callback from a previous
            // (aborted/replaced) /translate cycle must not overwrite the
            // newest request's abort handle, result, or detected-language
            // label.
            transGeneration: 0
        },
        mounted: function() {
            const self = this;
            window._vueApp = self;
            self.$el.classList.add("loaded");

            const settingsRequest = new XMLHttpRequest();
            settingsRequest.open("GET", BaseUrl + "/frontend/settings", true);

            const langsRequest = new XMLHttpRequest();
            langsRequest.open("GET", BaseUrl + "/languages", true);
            
            settingsRequest.onload = function() {
                if (this.status >= 200 && this.status < 400) {
                    self.settings = JSON.parse(this.response);
                    self.sourceLang = self.settings.language.source.code;
                    self.targetLang = self.settings.language.target.code;
                    self.tone = self.settings.tone ? self.settings.tone[0] : "neutral";
                    self.charactersLimit = self.settings.charLimit;
                    self.suggestions = self.settings.suggestions;
                    self.supportedFilesFormat = self.settings.supportedFilesFormat;
                    self.filesTranslation = self.settings.filesTranslation;
                    self.frontendTimeout = self.settings.frontendTimeout;
                    // Pre-select the instTrans switch when the server-level
                    // default syntax is index-translate (the server is
                    // configured for the Index-Translate model family).
                    self.instTransMode = self.settings.translationSyntax === "index-translate";

                    if (langsRequest.response) {
                        handleLangsResponse(self, langsRequest);
                    } else {
                        langsRequest.onload = function() {
                            handleLangsResponse(self, this);
                        }
                    }
                } else {
                    self.error = "Cannot load /frontend/settings";
                    self.loading = false;
                }
            };

            settingsRequest.onerror = function() {
                self.error = "Cannot load /frontend/settings";
                self.loading = false;
            };

            langsRequest.onerror = function() {
                self.error = "Cannot load /languages";
                self.loading = false;
            };

            settingsRequest.send();
            langsRequest.send();

        },
        updated: function(){
            if (this.isSuggesting) return;

            M.FormSelect.init(this.$refs.sourceLangDropdown);
            M.FormSelect.init(this.$refs.targetLangDropdown);

            if (this.$refs.inputTextarea){
                // Don't steal focus while the user is typing in an instTrans field
                // or toggling the instTrans switch (panel + switch row).
                var activeEl = document.activeElement;
                var typingInInstTrans = !!(activeEl && activeEl.closest && activeEl.closest(".inst-trans-panel, .inst-trans-row"));
                if (!typingInInstTrans) {
                    this.$refs.inputTextarea.focus()
                }

                if (this.inputText === ""){
                    this.$refs.inputTextarea.style.height = this.inputTextareaHeight + "px";
                    this.$refs.translatedTextarea.style.height = this.inputTextareaHeight + "px";
                } else{
                    this.$refs.inputTextarea.style.height = this.$refs.translatedTextarea.style.height = "1px";
                    this.$refs.inputTextarea.style.height = Math.max(this.inputTextareaHeight, this.$refs.inputTextarea.scrollHeight + 32) + "px";
                    this.$refs.translatedTextarea.style.height = Math.max(this.inputTextareaHeight, this.$refs.translatedTextarea.scrollHeight + 32) + "px";
                }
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
            timingDisplay: function(){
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
                } catch(e) {
                    return '';
                }
            },
            cleanupDisplay: function(){
                if (!this.output) return '';
                try {
                    var res = JSON.parse(this.output);
                    if (!res.reports || !res.reports.cleanup) return '';
                    var c = res.reports.cleanup;
                    if (c.removed > 0 || c.replaced > 0) {
                        return 'removed: ' + c.removed + ', replaced: ' + c.replaced;
                    }
                } catch(e) {
                    console.warn('Failed to parse cleanup display', e);
                }
                return '';
            },
            requestCode: function(){
                // The web UI sends the raw text plus first-class
                // inst_trans_* fields; the server assembles the scaffold.
                // (This pane is a JSON copy-paste template — the same
                // fields work in JSON, form, or multipart requests.)
                var lines = ['const res = await fetch("' + this.BaseUrl + '/translate", {',
                    '\tmethod: "POST",',
                    '\tbody: JSON.stringify({',
                    '\t\tq: ' + this.$options.filters.escape(this.inputText) + ',',
                    '\t\tsource: ' + this.$options.filters.escape(this.sourceLang) + ',',
                    '\t\ttarget: ' + this.$options.filters.escape(this.targetLang) + ',',
                    '\t\ttone: ' + this.$options.filters.escape(this.tone) + ',',
                    '\t\tformat: "' + (this.isHtml ? "html" : "text") + '",',
                ];
                if (this.instTransMode) {
                    lines.push('\t\tsyntax: "index-translate",');
                    var instFields = instTransRequestFields(this.instTransHard, this.instTransSoft, this.instTransGenre);
                    if (instFields.hard !== undefined) {
                        lines.push('\t\tinst_trans_hard: ' + this.$options.filters.escape(instFields.hard) + ',');
                    }
                    if (instFields.soft !== undefined) {
                        lines.push('\t\tinst_trans_soft: ' + this.$options.filters.escape(instFields.soft) + ',');
                    }
                    if (instFields.genre !== undefined) {
                        lines.push('\t\tinst_trans_genre: ' + this.$options.filters.escape(instFields.genre) + ',');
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
                return lines.join("\n");
            },
            supportedFilesFormatFormatted: function() {
                return this.supportedFilesFormat.join(', ');
            },
            isHtml: function(){
                return htmlRegex.test(this.inputText);
            },
            canSendSuggestion: function(){
                return this.translatedText.trim() !== "" && this.translatedText !== this.savedTanslatedText;
            },
            targetLangs: function(){
                if (!this.sourceLang) return this.langs;
                else{
                    var lang = this.langs.find(l => l.code === this.sourceLang);
                    if (!lang) return this.langs;
                    var tgtLangs = lang.targets.map(t => this.langs.find(l => l.code === t));
                    tgtLangs.sort(function(a, b){
                        return a.name.localeCompare(b.name);
                    });
                    return tgtLangs;
                }
            },
            disableInput: function(){
                return false && this.apiKey === "";
            }
        },
        filters: {
            escape: function(v){
                return JSON.stringify(v);
            },
            highlight: function(v){
                return Prism.highlight(v, Prism.languages.javascript, 'javascript');
            }
        },
        methods: {
            abortPreviousTransRequest: function(){
                if (this.transRequest){
                    this.transRequest.abort();
                    this.transRequest = null;
                }
            },
            swapLangs: function(e){
                this.closeSuggestTranslation(e);

                // Make sure that we can swap
                // by checking that the current target language
                // has source language as target
                var tgtLang = this.langs.find(l => l.code === this.targetLang);
                if (tgtLang.targets.indexOf(this.sourceLang) === -1) return; // Not supported

                var t = this.sourceLang;
                this.sourceLang = this.targetLang;
                this.targetLang = t;
                this.inputText = this.translatedText;
                this.translatedText = "";
                // Constraints were written for the previous target language; start fresh.
                this.instTransHard = "";
                this.instTransSoft = "";
                this.instTransGenre = "文本";
                this.handleInput(e);
            },
            dismissError: function(){
                this.error = '';
            },
            getQueryParam: function (key) {
                const params = new URLSearchParams(window.location.search);
                return params.get(key)
            },
            updateQueryParam: function (key, value) {
                let searchParams = new URLSearchParams(window.location.search)
                searchParams.set(key, value);
                let newRelativePathQuery = window.location.pathname + '?' + searchParams.toString();
                // replaceState (not pushState): handleInput calls this
                // four times per keystroke, so pushState would flood the
                // history stack (and eventually hit browser limits).
                history.replaceState(null, '', newRelativePathQuery);
            },
            handleInput: function(e){
                if (this.disableInput) return;
                this.closeSuggestTranslation(e)

                this.updateQueryParam('source', this.sourceLang)
                this.updateQueryParam('target', this.targetLang)
                this.updateQueryParam('tone', this.tone)
                this.updateQueryParam('q', this.inputText)

                if (this.timeout) clearTimeout(this.timeout);
                this.timeout = null;

                this.detectedLangText = "";

                if (this.inputText === ""){
                    // Invalidate any in-flight /translate cycle: a late
                    // callback from the previous (now-deleted) text must
                    // not display a "ghost" translation.
                    this.transGeneration += 1;
                    this.translatedText = "";
                    this.output = "";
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
                if (e && e.target && e.target.closest && e.target.closest(".inst-trans-panel")) {
                    delay = self.frontendTimeout * 3;
                }
                this.timeout = setTimeout(function(){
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

                    var instFields = instTransRequestFields(self.instTransHard, self.instTransSoft, self.instTransGenre);

                    var request = new XMLHttpRequest();
                    self.transRequest = request;

                    var data = new FormData();
                    data.append("q", rawText);
                    data.append("source", self.sourceLang);
                    data.append("target", self.targetLang);
                    data.append("format", self.isHtml ? "html" : "text");
                    data.append("tone", self.tone);
                    //data.append("alternatives", 3);
                    if (self.instTransMode) {
                        data.append("syntax", "index-translate");
                        // Server-side assembly: constraints travel as
                        // first-class fields (one per line). The server
                        // builds the scaffold, validates it against the
                        // chunk/char limits (400 when it would exceed
                        // them), and mirrors the raw text's trailing
                        // punctuation onto the result.
                        if (instFields.hard !== undefined) {
                            data.append("inst_trans_hard", instFields.hard);
                        }
                        if (instFields.soft !== undefined) {
                            data.append("inst_trans_soft", instFields.soft);
                        }
                        if (instFields.genre !== undefined) {
                            data.append("inst_trans_genre", instFields.genre);
                        }
                    }
                    data.append("api_key", self.apiKey);
                    data.append("enable_cleanup_reporting", "true");
                    data.append("enable_performance_reporting", "true");

                    request.open('POST', BaseUrl + '/translate', true);

                    request.onload = function() {
                        if (generation !== self.transGeneration) return; // stale cycle
                        try{

                            if (this.status === 400){
                                if (self.refreshOnce()) return;
                            }

                            var res = JSON.parse(this.response);
                            // Success!
                            if (res.translatedText !== undefined){
                                self.translatedText = res.translatedText;
                                self.loadingTranslation = false;
                                self.output = JSON.stringify(res, null, 4);
                                if(self.sourceLang == "auto" && res.detectedLanguage !== undefined){
                                    let lang = self.langs.find(l => l.code === res.detectedLanguage.language)
                                    self.detectedLangText = ": " + (lang !== undefined ? lang.name : res.detectedLanguage.language) + " (" + res.detectedLanguage.confidence + "%)";
                                }
                            } else{
                                throw new Error(res.error || "Unknown error");
                            }
                        } catch (e) {
                            self.error = e.message;
                            self.output = '';
                            self.loadingTranslation = false;
                        }
                    };

                    request.onerror = function() {
                        if (generation !== self.transGeneration) return; // stale cycle
                        self.error = "Cannot load /translate";
                        self.output = '';
                        self.loadingTranslation = false;
                    };

                    request.send(data);
                }, delay);
            },
            copyText: function(e){
                e.preventDefault();
                this.$refs.translatedTextarea.select();
                this.$refs.translatedTextarea.setSelectionRange(0, 9999999); /* For mobile devices */
                document.execCommand("copy");

                if (this.copyTextLabel === "Copy text"){
                    this.copyTextLabel = "Copied";
                    var self = this;
                    setTimeout(function(){
                        self.copyTextLabel = "Copy text";
                    }, 1500);
                }
            },
            suggestTranslation: function(e) {
                e.preventDefault();
                this.savedTanslatedText = this.translatedText

                this.isSuggesting = true;
                this.$nextTick(() => {
                    this.$refs.translatedTextarea.focus();
                });
            },
            closeSuggestTranslation: function(e) {
                if(this.isSuggesting) {
                    e.preventDefault();
                    // this.translatedText = this.savedTanslatedText
                }

                this.isSuggesting = false;
            },
            sendSuggestion: function(e) {
                e.preventDefault();

                var self = this;

                var request = new XMLHttpRequest();
                self.transRequest = request;

                var data = new FormData();
                data.append("q", self.inputText);
                data.append("s", self.translatedText);
                data.append("source", self.sourceLang);
                data.append("target", self.targetLang);
                data.append("api_key", self.apiKey);

                request.open('POST', BaseUrl + '/suggest', true);
                request.onload = function() {
                    try{
                        var res = JSON.parse(this.response);
                        if (res.success){
                            M.toast({html: "Thanks for your correction. Note the suggestion will not take effect right away." })
                            self.closeSuggestTranslation(e)
                        }else{
                            throw new Error(res.error || "Unknown error");
                        }
                    }catch(e){
                        self.error = e.message;
                        self.closeSuggestTranslation(e)
                    }
                };

                request.onerror = function() {
                    self.error = "Cannot load /suggest";
                    self.loadingTranslation = false;
                };

                request.send(data);
            },
            deleteText: function(e){
                e.preventDefault();
                // Same as the empty-input path in handleInput: invalidate
                // the current cycle so a late /translate callback cannot
                // display the just-deleted text (ghost translation), and
                // stop the progress bar (the aborted request will never
                // fire its onload).
                this.transGeneration += 1;
                this.abortPreviousTransRequest();
                this.inputText = this.translatedText = this.output = "";
                this.loadingTranslation = false;
                this.$refs.inputTextarea.focus();
            },
            switchType: function(type) {
                this.translationType = type;
            },
            handleInputFile: function(e) {
                this.inputFile = e.target.files[0];
            },
            removeFile: function(e) {
              e.preventDefault()
              this.inputFile = false;
              this.translatedFileUrl = false;
              this.loadingFileTranslation = false;
            },
            refreshOnce: function(){
                var lastRefreshed = parseInt(localStorage.getItem("refreshed") || 0);
                var now = new Date().getTime();
                if (now - lastRefreshed > 1000 * 60 * 1){
                    localStorage.setItem("refreshed", now);
                    window.location.reload();
                    return true;
                }
            },
            translateFile: function(e) {
                e.preventDefault();
                if (this.disableInput) return;

                let self = this;
                let translateFileRequest = new XMLHttpRequest();

                translateFileRequest.open("POST", BaseUrl + "/translate_file", true);

                let data = new FormData();
                data.append("file", this.inputFile);
                data.append("source", this.sourceLang);
                data.append("target", this.targetLang);
                data.append("api_key", this.apiKey);

                this.loadingFileTranslation = true

                translateFileRequest.onload = function()  {
                    if (translateFileRequest.readyState === 4 && translateFileRequest.status === 200) {
                        try{
                            
                            if (this.status === 400){
                                if (self.refreshOnce()) return;
                            }
                            
                            self.loadingFileTranslation = false;

                            let res = JSON.parse(this.response);
                            if (res.translatedFileUrl){
                                self.translatedFileUrl = res.translatedFileUrl;

                                let link = document.createElement("a");
                                link.href = self.translatedFileUrl;
                                link.download = "";
                                link.click();
                                handleNotification("Translation Complete", "Finished translating " + self.inputFile.name + ".");
                            }else{
                                throw new Error(res.error || "Unknown error");
                            }

                        }catch(e){
                            self.error = e.message;
                            self.loadingFileTranslation = false;
                            self.inputFile = false;
                            handleNotification("Translation Failed", e.message);
                        }
                    }else{
                        let res = JSON.parse(this.response);
                        self.error = res.error || "Unknown error";
                        self.loadingFileTranslation = false;
                        self.inputFile = false;
                        handleNotification("Translation Failed", self.error);
                    }
                }

                translateFileRequest.onerror = function() {
                    const message = "Cannot load /translate_file";
                    self.error = message;
                    self.loadingFileTranslation = false;
                    self.inputFile = false;
                    handleNotification("Translation Failed", message);
                };

                translateFileRequest.send(data);
                Notification.requestPermission();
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

        if (self.langs.length === 0){
            self.loading = false;
            self.error = "No languages available. Did you install the models correctly?";
            return;
        }

        // Make sure first letter is uppercase
        self.langs.forEach(l => {
            if (!l.name) return;
            l.name = l.name[0].toUpperCase() + l.name.slice(1);
        });

        self.langs.push({ name: "Auto Detect", code: "auto", targets: self.langs.map(l => l.code)})

        const sourceLanguage = self.langs.find(l => l.code === self.getQueryParam("source"))
        const targetLanguage = self.langs.find(l => l.code === self.getQueryParam("target"))
        const toneQuery = self.getQueryParam("tone")

        if (sourceLanguage) {
            self.sourceLang = sourceLanguage.code
        }

        if (targetLanguage) {
            self.targetLang = targetLanguage.code
        }

        if (toneQuery && ["neutral", "formal", "informal"].includes(toneQuery)) {
            self.tone = toneQuery
        }

        const defaultText = self.getQueryParam("q")

        if (defaultText) {
            self.inputText = defaultText
            self.handleInput(new Event('none'))
        }
    } else {
        self.error = "Cannot load /languages";
    }

    self.loading = false;
}

/**
 * @param {string} title
 * @param {string} body
 */
function handleNotification(title, body) {
  new Notification(title, {
      body,
      tag: 'ltengine'
  });
}

/**
 * @param {object} langDropdown
 * @param {string} lang
 */
function updateSelectedAttribute(langDropdown, lang) {
    for (const child of langDropdown.children) {
        if (child.value === lang){
            child.setAttribute('selected', '');
            langDropdown.style.width = getTextWidth(child.text) + 24 + 'px';
        } else{
            child.removeAttribute('selected');
        }
    }
}

function getTextWidth(text) {
    var canvas = getTextWidth.canvas || (getTextWidth.canvas = document.createElement("canvas"));
    var ctx = canvas.getContext("2d");
    ctx.font = 'bold 16px sans-serif';
    var textWidth = Math.ceil(ctx.measureText(text).width);
    return textWidth;
}

function setApiKey(){
    var prevKey = localStorage.getItem("api_key") || "";
    var newKey = "";
    newKey = window.prompt("Type in your API Key. If you need an API key, press the \"Get API Key\" link.", prevKey);
    if (newKey === null) newKey = "";

    localStorage.setItem("api_key", newKey);
    if (window._vueApp){
        window._vueApp.apiKey = newKey;
    }
}

// Color scheme handling
function getPreferredColorScheme(){
  var systemScheme = 'light';
  if(window.matchMedia('(prefers-color-scheme: dark)').matches){
    systemScheme = 'dark';
  }
  var chosenScheme = systemScheme;

  if(localStorage.getItem("scheme")){
    chosenScheme = localStorage.getItem("scheme");
  }

  if(systemScheme === chosenScheme){
    localStorage.removeItem("scheme");
  }

  return chosenScheme;
}

// Write chosen color scheme to local storage
// Unless the system scheme matches the stored scheme, in which case... remove from local storage
function savePreferredColorScheme(scheme){
  var systemScheme = 'light';

  if(window.matchMedia('(prefers-color-scheme: dark)').matches){
    systemScheme = 'dark';
  }

  if(systemScheme === scheme){
    localStorage.removeItem("scheme");
  } else {
    localStorage.setItem("scheme", scheme);
  }

}

// Get the current scheme, and apply the opposite
function toggleColorScheme(){
  let newScheme = "light";
  let scheme = getPreferredColorScheme();
  if (scheme === "light"){
    newScheme = "dark";
  }

  applyPreferredColorScheme(newScheme);
}

// Apply the chosen color scheme by traversing stylesheet rules, and applying a medium.
function applyPreferredColorScheme(scheme) {
    for (var s = 0; s < document.styleSheets.length; s++) {
        for (var i = 0; i < document.styleSheets[s].cssRules.length; i++) {
            rule = document.styleSheets[s].cssRules[i];
            if (rule && rule.media && rule.media.mediaText.includes("prefers-color-scheme")) {
                switch (scheme) {
                    case "light":
                        rule.media.appendMedium("original-prefers-color-scheme");
                        if (rule.media.mediaText.includes("light")) rule.media.deleteMedium("(prefers-color-scheme: light)");
                        if (rule.media.mediaText.includes("dark")) rule.media.deleteMedium("(prefers-color-scheme: dark)");
                        break;
                    case "dark":
                        rule.media.appendMedium("(prefers-color-scheme: light)");
                        rule.media.appendMedium("(prefers-color-scheme: dark)");
                        if (rule.media.mediaText.includes("original")) rule.media.deleteMedium("original-prefers-color-scheme");
                        break;
                    default:
                        rule.media.appendMedium("(prefers-color-scheme: dark)");
                        if (rule.media.mediaText.includes("light")) rule.media.deleteMedium("(prefers-color-scheme: light)");
                        if (rule.media.mediaText.includes("original")) rule.media.deleteMedium("original-prefers-color-scheme");
                        break;
                }
            }
        }
    }

    savePreferredColorScheme(scheme);
}

applyPreferredColorScheme(getPreferredColorScheme());

// @license-end