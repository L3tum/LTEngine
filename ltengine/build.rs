//! Build script: embeds `./resources` (the frontend) into the binary via
//! `static_files`, filtering out `*.test.js` files so test infrastructure
//! is never served from the production web root.

use static_files::resource_dir;

fn main() -> std::io::Result<()> {
    // Exclude JS test files from the embedded frontend: they are test
    // infrastructure (run via `make test-js`), not browser assets —
    // embedding them would serve the test suite publicly at the
    // production web root. Filtered by SUFFIX (not exact filename) so a
    // future `*.test.js` under resources/static/ cannot leak into the
    // shipped frontend.
    let mut builder = resource_dir("./resources");
    builder.with_filter(|p| {
        !p.file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.ends_with(".test.js"))
    });
    builder.build()
}
