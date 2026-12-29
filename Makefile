# LTEngine — Quality & Development Makefile
# Run with `make` or `make <target>`

.PHONY: check fmt clippy test test-js dom-test lint-js checksums miri deny smoke all

# Handwritten frontend JS — the ONLY files the Prettier gate touches.
# Explicit list, deliberately not a glob: vendored/minified files under
# static/js/ (vue2.js, materialize.min.js, prism.min.js) must NEVER be
# reformatted.
JS_LINT_FILES = \
	ltengine/resources/static/app.js \
	ltengine/resources/static/inst-trans.js \
	ltengine/resources/static/prism-config.js \
	ltengine/resources/static/inst-trans.test.js \
	smoke/benchmark-report.dom.js \
	smoke/frontend.smoke.js

# Quick pre-commit checks
check:
	cargo check --all-targets --all-features

fmt:
	cargo fmt --all

fmt-check:
	cargo fmt --all -- --check

clippy:
	cargo clippy --all-targets --all-features -- -D warnings

test:
	cargo test --all-targets

# Frontend pure-helper tests (inst-trans.js) — requires Node.js >= 18
test-js:
	node --test ltengine/resources/static/inst-trans.test.js

# DOM regression test for the benchmark report's expandable rows and chart: runs
# the template's ACTUAL expandable-rows <script> portion in jsdom and
# asserts the click toggle (file-based, no server needed). jsdom comes
# from smoke/node_modules — the same dependency as the `smoke` target
# (`npm install` in smoke/). Requires Node.js >= 18.
dom-test:
	node smoke/benchmark-report.dom.js

# Minimal JS style gate: Prettier check over the handwritten frontend JS
# only (see JS_LINT_FILES above). Config lives in .prettierrc.json at the
# repo root (options chosen to minimize churn in the existing style:
# 4-space indent, single quotes — REQUIRED so the regex pins in
# inst-trans.test.js keep matching app.js — semicolons, no trailing
# commas, printWidth 100). The target itself pins prettier@3.10.2 (the
# same version CI uses); npx fetches it on first use if not already
# cached, so no global install is needed.
lint-js:
	npx --yes prettier@3.10.2 --check $(JS_LINT_FILES)

# Vendored-asset integrity pin: verifies the vendored JS libraries
# (Vue.js v2.6.14, Materialize v1.0.0, Prism), the vendored CSS files
# (Materialize, Material Icons, Prism), the Material Icons fonts, and
# favicon.ico (see ltengine/resources/static/SHA256SUMS for the
# provenance note) against their committed SHA256 hashes.
checksums:
	cd ltengine/resources/static && sha256sum -c SHA256SUMS

# Browser-level smoke test (jsdom): starts a debug build on SMOKE_PORT,
# waits for /health, clicks through the frontend nav (CSP regression
# guard), and kills the server. Requires Node.js >= 18 and `npm install`
# inside smoke/ (fetches jsdom).
SMOKE_PORT ?= 5052

smoke:
	sh smoke/run.sh $(SMOKE_PORT)

# MIRI — detects undefined behavior (slow, needs nightly toolchain + miri component)
# All tests use mocks. The wire-layer tests (tests/backend_http.rs) bind
# loopback sockets, which MIRI does not support — they are excluded via
# cfg(not(miri)) in src/tests/mod.rs.
miri:
	cargo +nightly miri test

# cargo-deny — license, security, banned crate checks
deny:
	cargo deny check licenses advisories bans

# Full pre-merge check suite
# (note: `make smoke` is a separate, slower browser-level check — run it
# after test-js when touching frontend resources; `lint-js` needs no
# global prettier install — it pins prettier@3.10.2 via npx)
all: check fmt-check clippy test test-js dom-test lint-js checksums deny

# Build for release (static musl binary)
build-release:
	cargo build --release

# Build docs
docs:
	cargo doc --open --no-deps
