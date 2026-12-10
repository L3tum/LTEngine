#!/usr/bin/env node
// DOM regression test for the benchmark report's expandable rows.
//
// Loads ltengine/src/benchmark_report_template.html (the template the
// Rust report generator ships), substitutes its placeholders with
// minimal sample values — including ONE header-row + detail-row pair in
// the exact structure benchmark.rs emits for {__rows__} — and executes
// the template's ACTUAL expandable-rows <script> portion in jsdom, so a
// future regression in the template itself (not in a copy of it) is
// caught here instead of in a user's rendered report.
//
// The pre-fix bug shape: `row.querySelector('.detail')` searched only
// the header row's descendants, where the detail <td> is NOT a
// descendant (it is the sibling <tr>'s cell), so `null.classList` threw
// a TypeError on every row click. This test clicks the real cell and
// asserts the show/expanded toggle works in both directions.
//
// Deliberately `runScripts: 'outside-only'` (not 'dangerously'): the
// template's inline chart IIFE calls canvas.getContext('2d'), which
// jsdom cannot satisfy without the `canvas` package and would throw
// before the expandable-rows code ran. We eval only the expandable-rows
// portion ourselves, so the chart script never runs here.
//
// File-based — no server needed. jsdom comes from smoke/node_modules
// (the same dependency as the browser smoke test: `npm install` in
// smoke/). Requires Node.js >= 18.

const fs = require('fs');
const path = require('path');
const { JSDOM } = require('jsdom');

const failures = [];
function check(name, ok, detail) {
    if (ok) {
        console.log(`  ok  ${name}`);
    } else {
        failures.push(name);
        console.error(`FAIL  ${name}${detail ? ` — ${detail}` : ''}`);
    }
}

// split/join replaces EVERY occurrence (unlike String.replace, which
// stops at the first — `{{total}}` appears twice in the template).
function replaceAll(str, needle, value) {
    return str.split(needle).join(value);
}

// The template's {__rows__} placeholder is filled with TWO sibling <tr>
// elements per benchmark item — a header row carrying the
// <td class="clickable"> cell, then a SEPARATE row with the detail
// <td colspan="7">. This pair mirrors that structure exactly (one item).
const SAMPLE_ROWS = [
    '<tr>',
    '<td class="clickable">1</td>',
    '<td>English</td>',
    '<td>English<span class="green"> ✓</span></td>',
    '<td>English<span class="green"> ✓</span></td>',
    '<td>Spanish</td>',
    '<td><span class="green">1.0000</span></td>',
    '<td><span class="green">Yes</span></td>',
    '</tr>',
    '<tr>',
    '<td colspan="7" class="detail">',
    '<label>Source:</label><span>Hello, world.</span>',
    '<label>Reference:</label><span>Hola, mundo.</span>',
    '<label>LLM Translation:</label><span>Hola, mundo.</span>',
    '</td>',
    '</tr>'
].join('\n');

const template = fs.readFileSync(
    path.join(__dirname, '..', 'ltengine', 'src', 'benchmark_report_template.html'),
    'utf8'
);

// Substitute the placeholders with minimal sample values so the file
// becomes valid HTML (the values are arbitrary — the test is about the
// expandable-rows wiring, not about report numbers).
let html = template;
const SAMPLES = [
    ['{{bleu_avg}}', '1'],
    ['{{exact_rate}}', '100%'],
    ['{{exact_count}}', '1'],
    ['{{total}}', '1'],
    ['{{whatlang_acc}}', '100%'],
    ['{{whatlang_correct}}', '1'],
    ['{{whatlang_brier}}', '0'],
    ['{__llm_stats__}', ''],
    ['{__data__}', '1'],
    ['{__labels__}', '"1"'],
    ['{__rows__}', SAMPLE_ROWS]
];
for (const [placeholder, value] of SAMPLES) {
    html = replaceAll(html, placeholder, value);
}

check(
    'sample values cover every template placeholder',
    !html.includes('{{') && !html.includes('{__'),
    'an unsubstituted template placeholder left in the HTML'
);

// The template's <script> block holds the chart IIFE AND the
// expandable-rows wiring; execute ONLY the expandable-rows portion —
// the template's actual shipped script text, from the '// Expandable
// rows' comment to the end of the script content.
const scriptOpen = html.indexOf('<script>');
const scriptClose = html.indexOf('</script>');
check('template carries an inline <script> block', scriptOpen >= 0 && scriptClose > scriptOpen);
const scriptContent = html.substring(scriptOpen + '<script>'.length, scriptClose);
const rowsMarker = scriptContent.indexOf('// Expandable rows');
check("template script carries the '// Expandable rows' section", rowsMarker >= 0);
const snippet = scriptContent.substring(rowsMarker);

const dom = new JSDOM(html, { runScripts: 'outside-only' });
const { window } = dom;

window.eval(snippet);

const cell = window.document.querySelector('.clickable');
check('the sample header row carries a .clickable cell', !!cell);
const detail = window.document.querySelector('.detail');
check('the sample detail row carries a .detail cell (sibling of the header row)', !!detail);

// Click 1: the detail row must show and the cell must be marked expanded.
cell.dispatchEvent(new window.MouseEvent('click', { bubbles: true }));
check(
    'first click shows the detail row',
    detail && detail.classList.contains('show'),
    `detail classes: ${detail && Array.from(detail.classList).join(' ')}`
);
check(
    'first click marks the cell expanded',
    cell.classList.contains('expanded'),
    `cell classes: ${Array.from(cell.classList).join(' ')}`
);

// Click 2: the toggle must remove both classes (collapse).
cell.dispatchEvent(new window.MouseEvent('click', { bubbles: true }));
check(
    'second click hides the detail row again (toggle off)',
    !detail.classList.contains('show'),
    `detail classes: ${detail && Array.from(detail.classList).join(' ')}`
);
check(
    'second click clears the expanded marker (toggle off)',
    !cell.classList.contains('expanded'),
    `cell classes: ${Array.from(cell.classList).join(' ')}`
);

if (failures.length > 0) {
    console.error(`\nDOM TEST FAILED (${failures.length} check(s)): ${failures.join('; ')}`);
    process.exit(1);
}
console.log('\nDOM TEST PASSED — expandable rows toggle correctly.');
