use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_tiny-tokenize")
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tokenizer_mini")
}

fn fixture_tokenizer() -> PathBuf {
    fixture_dir().join("tokenizer.json")
}

#[test]
fn train_writes_artifact_and_protects_existing_outputs() {
    let temp = tempfile::tempdir().unwrap();
    let output_dir = temp.path().join("tokenizer");
    let source = fixture_dir().join("train.jsonl");
    let output = Command::new(binary())
        .args(["train", "--source"])
        .arg(&source)
        .args(["--output"])
        .arg(&output_dir)
        .args(["--vocab-size", "320", "--min-frequency", "2"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let metadata: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(metadata["operation"], "train");
    assert_eq!(metadata["model"]["vocab_size_actual"], 320);
    assert_eq!(metadata["special_tokens"]["<eos>"], 3);
    assert!(output_dir.join("tokenizer.json").exists());
    assert!(output_dir.join("metadata.json").exists());

    let again = Command::new(binary())
        .args(["train", "--source"])
        .arg(&source)
        .args(["--output"])
        .arg(&output_dir)
        .args(["--vocab-size", "320", "--min-frequency", "2"])
        .output()
        .unwrap();
    assert!(!again.status.success());
    assert!(String::from_utf8_lossy(&again.stderr).contains("output file already exists"));

    let forced = Command::new(binary())
        .args(["train", "--source"])
        .arg(&source)
        .args(["--output"])
        .arg(&output_dir)
        .args(["--vocab-size", "320", "--min-frequency", "2", "--force"])
        .output()
        .unwrap();
    assert!(forced.status.success());
}

#[test]
fn encode_and_decode_cli_round_trip_with_specials() {
    let tokenizer = fixture_tokenizer();
    let text = "Once upon a time, a tiny fox found a red ball.\nZoë smiled 🐢.";
    let encoded = Command::new(binary())
        .args(["encode", "--tokenizer"])
        .arg(&tokenizer)
        .args(["--text", text])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .unwrap();
    assert!(
        encoded.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&encoded.stderr)
    );
    let value: Value = serde_json::from_slice(&encoded.stdout).unwrap();
    let ids: Vec<u32> = value["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|id| id.as_u64().unwrap() as u32)
        .collect();
    assert_eq!(value["count"], ids.len());
    assert_eq!(value["tokens"].as_array().unwrap().len(), ids.len());

    let mut decode_args = vec!["decode".to_string(), "--tokenizer".to_string()];
    decode_args.push(tokenizer.to_string_lossy().to_string());
    decode_args.push("--ids".to_string());
    decode_args.extend(ids.iter().map(u32::to_string));
    let decoded = Command::new(binary()).args(&decode_args).output().unwrap();
    assert!(
        decoded.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&decoded.stderr)
    );
    assert_eq!(String::from_utf8(decoded.stdout).unwrap(), text);

    let with_specials = Command::new(binary())
        .args(["encode", "--tokenizer"])
        .arg(&tokenizer)
        .args(["--text", "hello", "--add-bos", "--add-eos"])
        .output()
        .unwrap();
    assert!(with_specials.status.success());
    let special_value: Value = serde_json::from_slice(&with_specials.stdout).unwrap();
    let special_ids: Vec<u64> = special_value["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|id| id.as_u64().unwrap())
        .collect();
    assert_eq!(special_ids.first(), Some(&2));
    assert_eq!(special_ids.last(), Some(&3));

    let ids_file = tempfile::NamedTempFile::new().unwrap();
    fs::write(ids_file.path(), serde_json::to_vec(&special_ids).unwrap()).unwrap();
    let decoded_json = Command::new(binary())
        .args(["decode", "--tokenizer"])
        .arg(&tokenizer)
        .args(["--input"])
        .arg(ids_file.path())
        .args(["--skip-special-tokens", "--format", "json"])
        .output()
        .unwrap();
    assert!(decoded_json.status.success());
    let decoded_value: Value = serde_json::from_slice(&decoded_json.stdout).unwrap();
    assert_eq!(decoded_value["text"], "hello");
    assert_eq!(decoded_value["token_count"], special_ids.len());
}

#[test]
fn encode_ids_format_and_decode_invalid_id_error() {
    let tokenizer = fixture_tokenizer();
    let encoded = Command::new(binary())
        .args(["encode", "--tokenizer"])
        .arg(&tokenizer)
        .args(["--text", "hello", "--format", "ids"])
        .output()
        .unwrap();
    assert!(encoded.status.success());
    let text = String::from_utf8(encoded.stdout).unwrap();
    let ids: Vec<u32> = text
        .split_whitespace()
        .map(|part| part.parse().unwrap())
        .collect();
    assert!(!ids.is_empty());
    assert!(!text.trim().is_empty());

    let decoded = Command::new(binary())
        .args(["decode", "--tokenizer"])
        .arg(&tokenizer)
        .args(["--ids", "999999"])
        .output()
        .unwrap();
    assert!(!decoded.status.success());
    assert!(String::from_utf8_lossy(&decoded.stderr).contains("invalid token id"));
}

#[test]
fn measure_and_inspect_cli_output_machine_readable_reports() {
    let temp = tempfile::tempdir().unwrap();
    let tokenizer = fixture_tokenizer();
    let validation = fixture_dir().join("validation.jsonl");
    let report_path = temp.path().join("reports/measurement.json");
    let measured = Command::new(binary())
        .args(["measure", "--tokenizer"])
        .arg(&tokenizer)
        .args(["--source"])
        .arg(&validation)
        .args(["--output"])
        .arg(&report_path)
        .output()
        .unwrap();
    assert!(
        measured.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&measured.stderr)
    );
    assert!(measured.stdout.is_empty());
    let report: Value = serde_json::from_slice(&fs::read(&report_path).unwrap()).unwrap();
    assert_eq!(report["operation"], "measure");
    assert_eq!(report["corpus"]["records"], 4);
    assert_eq!(report["metrics"]["unknown_tokens"], 0);
    assert_eq!(report["metrics"]["round_trip_mismatches"], 0);

    let inspected = Command::new(binary())
        .args(["inspect", "--tokenizer"])
        .arg(&tokenizer)
        .args(["--metadata"])
        .arg(fixture_dir().join("metadata.json"))
        .output()
        .unwrap();
    assert!(
        inspected.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&inspected.stderr)
    );
    let inspect_value: Value = serde_json::from_slice(&inspected.stdout).unwrap();
    assert_eq!(inspect_value["tokenizer"]["vocab_size"], 320);
    assert_eq!(inspect_value["metadata"]["verified"], true);

    let bad_metadata = temp.path().join("bad-metadata.json");
    let mut metadata: Value =
        serde_json::from_slice(&fs::read(fixture_dir().join("metadata.json")).unwrap()).unwrap();
    metadata["tokenizer"]["sha256"] = Value::String("00".repeat(32));
    fs::write(&bad_metadata, serde_json::to_vec(&metadata).unwrap()).unwrap();
    let rejected = Command::new(binary())
        .args(["inspect", "--tokenizer"])
        .arg(&tokenizer)
        .args(["--metadata"])
        .arg(&bad_metadata)
        .output()
        .unwrap();
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("does not match"));
}
