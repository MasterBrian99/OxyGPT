use std::process::Command;

fn main() {
    for path in [
        "../../.git/HEAD",
        "../../.git/refs",
        "../../crates",
        "src",
        "build.rs",
        "../../Cargo.lock",
    ] {
        println!("cargo:rerun-if-changed={path}");
    }
    let revision = Command::new("git")
        .args([
            "describe",
            "--always",
            "--dirty",
            "--abbrev=40",
            "--match",
            "",
        ])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .unwrap_or_else(|| "unknown".into());
    println!("cargo:rustc-env=OXYGPT_REVISION={}", revision.trim());
}
