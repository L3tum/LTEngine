// @license magnet:?xt=urn:btih:0b31508aeb0634b347b8270c7bee4d411b5d4109&dn=agpl-3.0.txt AGPL-3.0
// Tests for the pure instTrans helper (inst-trans.js).
// Run with: node --test ltengine/resources/static/inst-trans.test.js
// (or `make test-js` from the repository root).
//
// Note: the constraint scaffold itself is assembled SERVER-side
// (build_inst_trans_scaffold in ltengine/src/prompt.rs); its format is
// pinned by the Rust tests in ltengine/src/tests/ (prompt.rs).
'use strict';

const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const assert = require('node:assert/strict');

const { instTransConstraintLines, instTransRequestFields } = require('./inst-trans.js');

test('instTransConstraintLines: trims and drops blank lines', () => {
    assert.deepEqual(instTransConstraintLines('a\n\n  b  \n'), ['a', 'b']);
    assert.deepEqual(instTransConstraintLines('碳纤维:carbon fiber'), ['碳纤维:carbon fiber']);
});

test('instTransConstraintLines: empty/null/whitespace inputs yield no lines', () => {
    assert.deepEqual(instTransConstraintLines(''), []);
    assert.deepEqual(instTransConstraintLines(null), []);
    assert.deepEqual(instTransConstraintLines(undefined), []);
    assert.deepEqual(instTransConstraintLines('  \n\t\n '), []);
});

test('instTransConstraintLines: only line splitting, no content changes', () => {
    assert.deepEqual(instTransConstraintLines('a: b\nc: d'), ['a: b', 'c: d']);
    assert.deepEqual(instTransConstraintLines('  leading '), ['leading']);
    assert.deepEqual(instTransConstraintLines('only-one'), ['only-one']);
});

// instTransRequestFields applies the wire rules that the server's
// InstTransConstraints::from_wire implements (see prompt.rs): blank
// fields are omitted entirely, and a genre alone does not trigger the
// scaffold (it is only sent together with at least one constraint line).

test('instTransRequestFields: hard-only constraints', () => {
    assert.deepEqual(instTransRequestFields('碳纤维\n', '', '小说'), {
        hard: '碳纤维',
        genre: '小说'
    });
});

test('instTransRequestFields: soft-only constraints', () => {
    assert.deepEqual(instTransRequestFields('', 'formal tone\n', ''), { soft: 'formal tone' });
});

test('instTransRequestFields: both constraints plus genre', () => {
    assert.deepEqual(instTransRequestFields('a\n\nb', ' c ', '  邮件 '), {
        hard: 'a\nb',
        soft: 'c',
        genre: '邮件'
    });
});

test('instTransRequestFields: genre alone does not produce any field', () => {
    assert.deepEqual(instTransRequestFields('', '', '小说'), {});
    assert.deepEqual(instTransRequestFields(null, undefined, '  小说 '), {});
});

test('instTransRequestFields: empty/blank inputs produce no fields at all', () => {
    assert.deepEqual(instTransRequestFields(null, undefined, ''), {});
    assert.deepEqual(instTransRequestFields('  \n', ' \n ', '  '), {});
});

// ---------------------------------------------------------------------
// H1-class regression guard: the nav actions (API key, theme toggle)
// used to be `href="javascript:..."` anchors. The page's
// Content-Security-Policy (script-src without 'unsafe-inline') blocks
// `javascript:` URL execution, so that made the "Set API Key" button
// and the theme toggle silent no-ops — in any `--api-key` deployment
// the web UI could no longer authenticate at all. The actions are
// wired through `data-action` attributes + click handlers in app.js
// instead; this guard pins that shape.
// ---------------------------------------------------------------------
test('index.html nav actions are CSP-safe (no javascript: anchors)', () => {
    const indexHtml = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
    assert.doesNotMatch(
        indexHtml,
        /href="javascript:/i,
        "nav actions must not use javascript: URL anchors (blocked by the page's CSP)"
    );
    assert.match(
        indexHtml,
        /data-action="set-api-key"/,
        'API-key anchor must be wired via data-action'
    );
    assert.match(
        indexHtml,
        /data-action="toggle-scheme"/,
        'theme anchor must be wired via data-action'
    );
});

test('app.js wires the data-action nav anchors to the action functions', () => {
    const appJs = fs.readFileSync(path.join(__dirname, 'app.js'), 'utf8');
    assert.match(
        appJs,
        /querySelectorAll\('a\[data-action\]'\)/,
        'app.js must select the data-action anchors'
    );
    assert.match(
        appJs,
        /action === 'set-api-key'\)\s*\{\s*setApiKey\(\)/,
        'set-api-key action must call setApiKey()'
    );
    assert.match(
        appJs,
        /action === 'toggle-scheme'\)\s*\{\s*toggleColorScheme\(\)/,
        'toggle-scheme action must call toggleColorScheme()'
    );
    assert.match(appJs, /function setApiKey\(\)/, 'setApiKey() must be defined');
    assert.match(appJs, /function toggleColorScheme\(\)/, 'toggleColorScheme() must be defined');
});
