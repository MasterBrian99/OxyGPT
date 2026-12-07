use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_tiny-data")
}

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tinystories_mini")
}

#[test]
fn inspect_prints_machine_readable_report() {
    let output = Command::new(binary())
        .args(["inspect", "--source"])
        .arg(fixture_root())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["format_version"], 1);
    assert_eq!(report["records"]["total"], 7);
    assert_eq!(report["records"]["malformed"], 1);
    assert_eq!(report["source"]["kind"], "tiny_stories_all_data_directory");
}

#[test]
fn inspect_writes_report_file() {
    let temp = tempfile::tempdir().unwrap();
    let report_path = temp.path().join("nested/report.json");
    let output = Command::new(binary())
        .args(["inspect", "--source"])
        .arg(fixture_root())
        .args(["--output"])
        .arg(&report_path)
        .output()
        .unwrap();
    assert!(output.status.success());
    assert!(output.stdout.is_empty());
    let report: Value = serde_json::from_slice(&fs::read(&report_path).unwrap()).unwrap();
    assert_eq!(report["records"]["valid"], 6);
}

#[test]
fn normalize_writes_outputs_and_report() {
    let temp = tempfile::tempdir().unwrap();
    let output_dir = temp.path().join("normalized");
    let output = Command::new(binary())
        .args(["normalize", "--source"])
        .arg(fixture_root())
        .args(["--output"])
        .arg(&output_dir)
        .args(["--validation-fraction", "0.5", "--seed", "42"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["operation"], "normalize");
    assert_eq!(report["split"]["assigned_records"], 5);
    assert!(output_dir.join("train.jsonl").exists());
    assert!(output_dir.join("validation.jsonl").exists());
    assert!(output_dir.join("normalization-report.json").exists());
}

#[test]
fn unsupported_input_exits_nonzero_with_clear_error() {
    let temp = tempfile::tempdir().unwrap();
    let output = Command::new(binary())
        .args(["inspect", "--source"])
        .arg(temp.path())
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("unsupported dataset input"),
        "stderr: {stderr}"
    );
}

fn tokenizer_fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tokenizer_mini")
}

fn shards_fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/shards_mini")
}

#[test]
fn shard_writes_manifest_and_verify_succeeds() {
    let temp = tempfile::tempdir().unwrap();
    let output_dir = temp.path().join("processed");
    let tokenizer_root = tokenizer_fixture_root();
    let output = Command::new(binary())
        .args(["shard", "--tokenizer"])
        .arg(tokenizer_root.join("tokenizer.json"))
        .arg("--train-source")
        .arg(tokenizer_root.join("train.jsonl"))
        .arg("--validation-source")
        .arg(tokenizer_root.join("validation.jsonl"))
        .arg("--output")
        .arg(&output_dir)
        .args(["--shard-tokens", "64"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let manifest: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(manifest["format_version"], 1);
    assert_eq!(manifest["operation"], "shard");
    assert_eq!(manifest["tokenizer"]["vocab_size"], 320);
    assert_eq!(manifest["tokenizer"]["eos_token_id"], 3);
    assert_eq!(manifest["encoding"]["dtype"], "uint16");
    assert_eq!(manifest["encoding"]["byte_order"], "little");
    assert_eq!(manifest["encoding"]["story_separator_id"], 3);
    assert_eq!(manifest["splits"]["train"]["token_count"], 612);
    assert_eq!(manifest["splits"]["validation"]["token_count"], 184);
    assert_eq!(manifest["splits"]["train"]["shard_count"], 15);
    assert_eq!(manifest["splits"]["validation"]["shard_count"], 4);
    assert!(output_dir.join("manifest.json").exists());
    assert!(output_dir.join("train-0000.bin").exists());
    assert!(output_dir.join("validation-0003.bin").exists());

    let verify = Command::new(binary())
        .args(["verify", "--processed"])
        .arg(&output_dir)
        .output()
        .unwrap();
    assert!(
        verify.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&verify.stderr)
    );
    let report: Value = serde_json::from_slice(&verify.stdout).unwrap();
    assert_eq!(report["operation"], "verify");
    assert_eq!(report["checksums_verified"], true);
    assert_eq!(report["token_ranges_verified"], true);
    assert_eq!(report["manifest"], manifest);

    let existing = Command::new(binary())
        .args(["shard", "--tokenizer"])
        .arg(tokenizer_root.join("tokenizer.json"))
        .arg("--train-source")
        .arg(tokenizer_root.join("train.jsonl"))
        .arg("--validation-source")
        .arg(tokenizer_root.join("validation.jsonl"))
        .arg("--output")
        .arg(&output_dir)
        .args(["--shard-tokens", "64"])
        .output()
        .unwrap();
    assert!(!existing.status.success());
    assert!(String::from_utf8_lossy(&existing.stderr).contains("output file already exists"));

    let forced = Command::new(binary())
        .args(["shard", "--tokenizer"])
        .arg(tokenizer_root.join("tokenizer.json"))
        .arg("--train-source")
        .arg(tokenizer_root.join("train.jsonl"))
        .arg("--validation-source")
        .arg(tokenizer_root.join("validation.jsonl"))
        .arg("--output")
        .arg(&output_dir)
        .args(["--shard-tokens", "64", "--force"])
        .output()
        .unwrap();
    assert!(
        forced.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&forced.stderr)
    );

    let invalid = Command::new(binary())
        .args(["shard", "--tokenizer"])
        .arg(tokenizer_root.join("tokenizer.json"))
        .arg("--train-source")
        .arg(tokenizer_root.join("train.jsonl"))
        .arg("--validation-source")
        .arg(tokenizer_root.join("validation.jsonl"))
        .arg("--output")
        .arg(temp.path().join("zero-target"))
        .args(["--shard-tokens", "0"])
        .output()
        .unwrap();
    assert!(!invalid.status.success());
    assert!(
        String::from_utf8_lossy(&invalid.stderr).contains("shard_target_tokens must be positive")
    );
}

#[test]
fn verify_rejects_corrupted_shard_checksum() {
    let temp = tempfile::tempdir().unwrap();
    let tokenizer_root = tokenizer_fixture_root();
    let output_dir = temp.path().join("processed");
    let shard = Command::new(binary())
        .args(["shard", "--tokenizer"])
        .arg(tokenizer_root.join("tokenizer.json"))
        .arg("--train-source")
        .arg(tokenizer_root.join("train.jsonl"))
        .arg("--validation-source")
        .arg(tokenizer_root.join("validation.jsonl"))
        .arg("--output")
        .arg(&output_dir)
        .args(["--shard-tokens", "64"])
        .output()
        .unwrap();
    assert!(
        shard.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&shard.stderr)
    );
    let shard_path = output_dir.join("train-0000.bin");
    let mut bytes = fs::read(&shard_path).unwrap();
    bytes[0] ^= 0x01;
    fs::write(&shard_path, bytes).unwrap();
    let verify = Command::new(binary())
        .args(["verify", "--processed"])
        .arg(&output_dir)
        .output()
        .unwrap();
    assert!(!verify.status.success());
    assert!(
        String::from_utf8_lossy(&verify.stderr).contains("checksum mismatch"),
        "stderr: {}",
        String::from_utf8_lossy(&verify.stderr)
    );
}

#[test]
fn bench_load_prints_measured_loading_report() {
    let output = Command::new(binary())
        .args(["bench-load", "--processed"])
        .arg(shards_fixture_root())
        .args([
            "--split",
            "validation",
            "--context-length",
            "8",
            "--batch-size",
            "4",
            "--batches",
            "5",
            "--seed",
            "42",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["operation"], "bench-load");
    assert_eq!(report["split"], "validation");
    assert_eq!(report["context_length"], 8);
    assert_eq!(report["batch_size"], 4);
    assert_eq!(report["batches"], 5);
    assert_eq!(report["seed"], 42);
    assert_eq!(report["integrity_verified"], true);
    assert_eq!(report["input_tokens_loaded"], 160);
    assert_eq!(report["fixed_evaluation_window_count"], 22);
    assert!(report["loading_seconds"].as_f64().unwrap() > 0.0);
    assert!(report["open_seconds"].as_f64().unwrap() > 0.0);
    assert!(report["tokens_per_second"].as_f64().unwrap() > 0.0);

    let skipped = Command::new(binary())
        .args(["bench-load", "--processed"])
        .arg(shards_fixture_root())
        .args([
            "--split",
            "validation",
            "--context-length",
            "8",
            "--batch-size",
            "1",
            "--batches",
            "1",
            "--skip-integrity",
        ])
        .output()
        .unwrap();
    assert!(
        skipped.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&skipped.stderr)
    );
    let skipped_report: Value = serde_json::from_slice(&skipped.stdout).unwrap();
    assert_eq!(skipped_report["integrity_verified"], false);

    let invalid = Command::new(binary())
        .args(["bench-load", "--processed"])
        .arg(shards_fixture_root())
        .args(["--batches", "0"])
        .output()
        .unwrap();
    assert!(!invalid.status.success());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("--batches"));
}

#[test]
fn shard_reports_malformed_source_and_cleans_outputs() {
    let temp = tempfile::tempdir().unwrap();
    let tokenizer_root = tokenizer_fixture_root();
    let source = temp.path().join("bad-train.jsonl");
    fs::write(&source, "{not json}\n").unwrap();
    let output_dir = temp.path().join("processed");
    let output = Command::new(binary())
        .args(["shard", "--tokenizer"])
        .arg(tokenizer_root.join("tokenizer.json"))
        .arg("--train-source")
        .arg(&source)
        .arg("--validation-source")
        .arg(tokenizer_root.join("validation.jsonl"))
        .arg("--output")
        .arg(&output_dir)
        .args(["--shard-tokens", "64"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("JSON"),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!output_dir.join("manifest.json").exists());
    assert!(!output_dir.join("train-0000.bin").exists());
}
