# LTEngine — Quality & Development Makefile
# Run with `make` or `make <target>`

.PHONY: check fmt clippy test test-js miri deny smoke all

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
	cargo deny check licenses advisories ban

# Full pre-merge check suite
# (note: `make smoke` is a separate, slower browser-level check — run it
# after test-js when touching frontend resources)
all: check fmt-check clippy test test-js deny

# Build for release (static musl binary)
build-release:
	cargo build --release

# Build docs
docs:
	cargo doc --open --no-deps
