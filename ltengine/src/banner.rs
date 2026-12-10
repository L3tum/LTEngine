//! ASCII art banner printed at server startup.

/// Print the ASCII-art banner to stdout (the user-facing output channel;
/// structured events go to stderr via `tracing`).
pub fn print_banner() {
    println!(
        r#"
 __________________________________________
    __  ____________            _          
   / / /_  __/ ____/___  ____ _(_)___  ___ 
  / /   / / / __/ / __ \/ __ `/ / __ \/ _ \
 / /___/ / / /___/ / / / /_/ / / / / /  __/
/_____/_/ /_____/_/ /_/\__, /_/_/ /_/\___/ 
                      /____/               

        Local AI Machine Translation
___________________________________________
"#
    );
}
