use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_tiny-bigram")
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(name)
}

fn run(args: &[&str]) -> std::process::Output {
    Command::new(binary()).args(args).output().unwrap()
}

#[test]
fn train_generate_inspect_fixture_round_trip() {
    let temp = tempfile::tempdir().unwrap();
    let checkpoint = temp.path().join("model.bigram");
    let processed = fixture("shards_mini");
    let output = run(&[
        "train",
        "--processed",
        processed.to_str().unwrap(),
        "--output",
        checkpoint.to_str().unwrap(),
        "--steps",
        "20",
        "--batch-size",
        "4",
        "--context-length",
        "8",
        "--learning-rate",
        "0.5",
        "--seed",
        "42",
        "--eval-batches",
        "2",
    ]);
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["operation"], "train");
    assert_eq!(report["vocab_size"], 320);
    assert_eq!(report["steps"], 20);
    assert_eq!(report["tokens_seen"], 20 * 4 * 8);
    assert_eq!(report["validation"]["batches"], 2);
    assert_eq!(report["validation"]["tokens"], 2 * 4 * 8);
    let initial = report["initial_loss"].as_f64().unwrap();
    let final_loss = report["final_loss"].as_f64().unwrap();
    assert!(final_loss < initial, "loss {initial} -> {final_loss}");
    assert_eq!(report["checkpoint"]["architecture"], "bigram");
    assert_eq!(report["checkpoint"]["vocab_size"], 320);
    let checkpoint_sha = report["checkpoint"]["sha256"].as_str().unwrap().to_string();
    assert!(checkpoint.exists());

    let inspect = run(&["inspect", "--checkpoint", checkpoint.to_str().unwrap()]);
    assert!(inspect.status.success());
    let inspected: Value = serde_json::from_slice(&inspect.stdout).unwrap();
    assert_eq!(inspected["operation"], "inspect");
    assert_eq!(inspected["checksum_verified"], true);
    assert_eq!(inspected["weights_finite"], true);
    assert_eq!(inspected["metadata"]["sha256"], checkpoint_sha);

    let generate = |seed: &str, extra: &[&str]| -> Value {
        let mut args = vec![
            "generate",
            "--checkpoint",
            checkpoint.to_str().unwrap(),
            "--start-token",
            "0",
            "--max-new-tokens",
            "8",
        ];
        if !seed.is_empty() {
            args.extend(["--seed", seed]);
        }
        args.extend_from_slice(extra);
        let output = run(&args);
        assert!(
            output.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).unwrap()
    };

    let first = generate("42", &[]);
    let second = generate("42", &[]);
    assert_eq!(first["mode"], "sampled");
    assert_eq!(first["generated_token_ids"], second["generated_token_ids"]);
    assert_eq!(first["checkpoint"]["sha256"], checkpoint_sha);
    let greedy = generate("", &["--greedy"]);
    assert_eq!(greedy["mode"], "greedy");

    let prompt = run(&[
        "generate",
        "--checkpoint",
        checkpoint.to_str().unwrap(),
        "--tokenizer",
        fixture("tokenizer_mini/tokenizer.json").to_str().unwrap(),
        "--prompt",
        "Once upon a time",
        "--max-new-tokens",
        "4",
        "--greedy",
    ]);
    assert!(
        prompt.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&prompt.stderr)
    );
    let prompt_report: Value = serde_json::from_slice(&prompt.stdout).unwrap();
    assert!(prompt_report["prompt_token_ids"].is_array());
    assert_eq!(
        prompt_report["token_ids"].as_array().unwrap().len(),
        prompt_report["prompt_token_ids"].as_array().unwrap().len()
            + prompt_report["generated_token_ids"]
                .as_array()
                .unwrap()
                .len()
    );
    assert!(prompt_report["text"].is_string());

    let refused = run(&[
        "train",
        "--processed",
        processed.to_str().unwrap(),
        "--output",
        checkpoint.to_str().unwrap(),
        "--steps",
        "1",
    ]);
    assert!(!refused.status.success());
    assert!(
        String::from_utf8_lossy(&refused.stderr).contains("already exists"),
        "stderr: {}",
        String::from_utf8_lossy(&refused.stderr)
    );
}

#[test]
fn invalid_checkpoint_and_arguments_exit_nonzero() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("bad.bigram");
    fs::write(&path, b"not a checkpoint").unwrap();
    let output = run(&["inspect", "--checkpoint", path.to_str().unwrap()]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("invalid bigram checkpoint"),
        "stderr: {stderr}"
    );

    let processed = fixture("shards_mini");
    let output = run(&[
        "train",
        "--processed",
        processed.to_str().unwrap(),
        "--output",
        temp.path().join("out.bigram").to_str().unwrap(),
        "--steps",
        "0",
    ]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("steps"));
}
