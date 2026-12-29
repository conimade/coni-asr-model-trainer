//! Entry point for the native desktop application.

#[cfg(all(feature = "gui", windows))]
fn main() {
    match studio::ui::shell_window::run_app() {
        Ok(()) => {}
        Err(err) => {
            eprintln!("SenseVoice Personal Studio failed to start: {err:#}");
            std::process::exit(1);
        }
    }
}

#[cfg(not(all(feature = "gui", windows)))]
fn main() {
    eprintln!(
        "sensevoice-studio GUI requires Windows and the `gui` feature (current version {}).",
        studio::APP_VERSION
    );
    std::process::exit(2);
}
