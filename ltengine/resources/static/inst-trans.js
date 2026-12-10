// @license magnet:?xt=urn:btih:0b31508aeb0634b347b8270c7bee4d411b5d4109&dn=agpl-3.0.txt AGPL-3.0
// =====================================================================
// instTrans mode (bilibili Index-Translate constrained translation)
// Pure helpers only (no Vue/DOM dependency) — sanity-tested with node
// (see inst-trans.test.js, run with `node --test inst-trans.test.js`).
//
// This file's single concern is the instTrans constraint helpers used
// by app.js (which is loaded after this file). The Prism config that
// used to live here moved to prism-config.js (Architecture review: the
// two concerns had unrelated load-order requirements — the Prism config
// against prism.min.js, the helpers against app.js).
//
// The constrained-translation scaffold is assembled SERVER-side from the
// first-class inst_trans_hard / inst_trans_soft / inst_trans_genre request
// fields (see build_inst_trans_scaffold in ltengine/src/prompt.rs). The
// client sends the raw text unwrapped in `q`: the server detects its
// language and mirrors trailing punctuation against the raw text
// server-side, so this file carries no language-name or punctuation
// tables.
// =====================================================================

/**
 * Split a multi-line constraint textarea value into trimmed, non-empty
 * lines (one constraint per line).
 *
 * @param {string|null|undefined} text raw textarea value
 * @returns {string[]} constraint lines (empty array when nothing to send)
 */
function instTransConstraintLines(text) {
    return String(text || '')
        .split('\n')
        .map(function (line) {
            return line.trim();
        })
        .filter(function (line) {
            return line !== '';
        });
}

/**
 * Select the instTrans request fields from the raw textarea/input values,
 * applying the wire rules the server's `InstTransConstraints::from_wire`
 * implements (see ltengine/src/prompt.rs): blank fields are omitted
 * entirely (the server treats absent fields as absent), and a genre alone
 * does not trigger the scaffold (it is only sent together with at least
 * one constraint line).
 *
 * @param {string|null|undefined} hard raw "hard constraints" textarea value
 * @param {string|null|undefined} soft raw "soft constraints" textarea value
 * @param {string|null|undefined} genre raw genre input value
 * @returns {{hard?: string, soft?: string, genre?: string}} the fields to
 *   send; absent keys must not be sent at all
 */
function instTransRequestFields(hard, soft, genre) {
    var fields = {};
    var hardLines = instTransConstraintLines(hard);
    var softLines = instTransConstraintLines(soft);
    if (hardLines.length > 0) {
        fields.hard = hardLines.join('\n');
    }
    if (softLines.length > 0) {
        fields.soft = softLines.join('\n');
    }
    var genreValue = String(genre || '').trim();
    if (genreValue !== '' && (hardLines.length > 0 || softLines.length > 0)) {
        fields.genre = genreValue;
    }
    return fields;
}

// Node (for inst-trans.test.js); in the browser the top-level declarations
// above are already globals used by app.js.
if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
        instTransConstraintLines: instTransConstraintLines,
        instTransRequestFields: instTransRequestFields
    };
}
// @license-end
