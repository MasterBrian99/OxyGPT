use std::{path::Path, process::Command};

#[test]
fn seeded_cpu_cli_is_repeatable() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let run = || {
        let output = Command::new(env!("CARGO_BIN_EXE_tiny-train"))
            .current_dir(&root)
            .args([
                "--config",
                "configs/train-fixture.toml",
                "--shards",
                "tests/fixtures/shards_mini",
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout)
            .unwrap()
            .lines()
            .map(|line| line.split(" seconds=").next().unwrap().to_owned())
            .collect::<Vec<_>>()
    };
    let first = run();
    assert_eq!(first.len(), 5);
    assert_eq!(first, run());
}
