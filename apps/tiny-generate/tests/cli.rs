use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/generation_mini")
}

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_tiny-generate")
}

fn fixture() -> Value {
    serde_json::from_slice(&fs::read(fixture_dir().join("parity_cases.json")).unwrap()).unwrap()
}

fn case<'a>(fixture: &'a Value, name: &str) -> &'a Value {
    fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == name)
        .unwrap_or_else(|| panic!("missing case {name}"))
}

fn ids(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|id| id.as_u64().unwrap() as u32)
        .collect()
}

fn run(args: &[&str]) -> Output {
    Command::new(binary())
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .args(args)
        .output()
        .unwrap()
}

fn run_json(args: &[&str]) -> Value {
    let output = run(args);
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn json_args<'a>(bundle: &'a str, prompt: &'a str, extra: &'a [&'a str]) -> Vec<&'a str> {
    let mut args = vec!["--bundle", bundle, "--prompt", prompt, "--format", "json"];
    args.extend_from_slice(extra);
    args
}

#[test]
fn cli_matches_fixture_for_greedy_sampled_eos_context_and_streaming() {
    let fixture_value = fixture();
    let fixture = fixture_dir();
    let bundle = fixture.to_str().unwrap();

    let greedy = case(&fixture_value, "greedy_max_tokens");
    let greedy_max = greedy["max_new_tokens"].as_u64().unwrap().to_string();
    let eos = greedy["eos_token"].as_u64().unwrap().to_string();
    let greedy_extra = ["--max-new-tokens", &greedy_max, "--eos-token", &eos];
    let args = json_args(
        bundle,
        greedy["prompt_text"].as_str().unwrap(),
        &greedy_extra,
    );
    let report = run_json(&args);
    assert_eq!(report["mode"], "greedy");
    assert_eq!(report["seed"], Value::Null);
    assert_eq!(report["stop_reason"], greedy["stop_reason"]);
    assert_eq!(
        ids(&report["prompt_token_ids"]),
        ids(&greedy["prompt_token_ids"])
    );
    assert_eq!(
        ids(&report["generated_token_ids"]),
        ids(&greedy["generated_token_ids"])
    );
    assert_eq!(report["generated_text"], greedy["generated_text"]);
    assert_eq!(
        ids(&report["token_ids"]).len(),
        ids(&greedy["prompt_token_ids"]).len() + ids(&greedy["generated_token_ids"]).len()
    );
    assert!(report["bundle"]["model_sha256"].is_string());
    assert_eq!(report["bundle"]["parameters"], 7_632);

    let text_args = [
        "--bundle",
        bundle,
        "--prompt",
        greedy["prompt_text"].as_str().unwrap(),
        "--max-new-tokens",
        &greedy_max,
        "--eos-token",
        &eos,
    ];
    let text = run(&text_args);
    assert!(
        text.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&text.stderr)
    );
    let mut expected_text = greedy["generated_text"].as_str().unwrap().to_string();
    expected_text.push('\n');
    assert_eq!(String::from_utf8(text.stdout).unwrap(), expected_text);

    let context = case(&fixture_value, "greedy_context_limit");
    let context_args = json_args(
        bundle,
        context["prompt_text"].as_str().unwrap(),
        &["--max-new-tokens", "32"],
    );
    let context_report = run_json(&context_args);
    assert_eq!(context_report["stop_reason"], "context_limit");
    assert_eq!(
        ids(&context_report["generated_token_ids"]),
        ids(&context["generated_token_ids"])
    );

    let eos_case = case(&fixture_value, "greedy_eos");
    let eos_id = eos_case["eos_token"].as_u64().unwrap().to_string();
    let eos_extra = ["--max-new-tokens", "4", "--eos-token", &eos_id];
    let eos_args = json_args(
        bundle,
        eos_case["prompt_text"].as_str().unwrap(),
        &eos_extra,
    );
    let eos_report = run_json(&eos_args);
    assert_eq!(eos_report["stop_reason"], "eos");
    assert_eq!(
        ids(&eos_report["generated_token_ids"]),
        ids(&eos_case["generated_token_ids"])
    );

    let sampled = case(&fixture_value, "sampled_temperature_top_k_top_p");
    let sampled_seed = sampled["seed"].as_u64().unwrap().to_string();
    let sampled_temperature = sampled["temperature"].to_string();
    let sampled_top_k = sampled["top_k"].as_u64().unwrap().to_string();
    let sampled_top_p = sampled["top_p"].to_string();
    let max_new = sampled["max_new_tokens"].as_u64().unwrap().to_string();
    let sampled_extra = [
        "--max-new-tokens",
        &max_new,
        "--seed",
        &sampled_seed,
        "--temperature",
        &sampled_temperature,
        "--top-k",
        &sampled_top_k,
        "--top-p",
        &sampled_top_p,
        "--eos-token",
        &eos,
    ];
    let sampled_args = json_args(
        bundle,
        sampled["prompt_text"].as_str().unwrap(),
        &sampled_extra,
    );
    let first = run_json(&sampled_args);
    let second = run_json(&sampled_args);
    assert_eq!(first["mode"], "sampled");
    assert_eq!(first["seed"].as_u64().unwrap(), 42);
    assert_eq!(
        ids(&first["generated_token_ids"]),
        ids(&sampled["generated_token_ids"])
    );
    assert_eq!(first["generated_token_ids"], second["generated_token_ids"]);
    assert_eq!(first["stop_reason"], sampled["stop_reason"]);
    assert_eq!(first["generated_text"], sampled["generated_text"]);

    let sampled_eos = case(&fixture_value, "sampled_eos");
    let first_sampled = sampled_eos["eos_token"].as_u64().unwrap().to_string();
    let sampled_eos_extra = [
        "--max-new-tokens",
        "5",
        "--seed",
        "42",
        "--temperature",
        "0.8",
        "--top-k",
        "16",
        "--top-p",
        "0.9",
        "--eos-token",
        &first_sampled,
    ];
    let sampled_eos_args = json_args(
        bundle,
        sampled_eos["prompt_text"].as_str().unwrap(),
        &sampled_eos_extra,
    );
    let sampled_eos_report = run_json(&sampled_eos_args);
    assert_eq!(sampled_eos_report["stop_reason"], "eos");
    assert_eq!(
        ids(&sampled_eos_report["generated_token_ids"]),
        ids(&sampled_eos["generated_token_ids"])
    );
}

#[test]
fn invalid_cli_arguments_and_bundles_exit_nonzero_with_clear_errors() {
    let fixture = fixture_dir();
    let bundle = fixture.to_str().unwrap();
    let long_prompt = "word ".repeat(20);
    let cases: Vec<(Vec<&str>, &str)> = vec![
        (
            json_args(bundle, "Once", &["--max-new-tokens", "0"]),
            "max_new_tokens",
        ),
        (
            json_args(bundle, "Once", &["--temperature", "0"]),
            "temperature",
        ),
        (
            json_args(bundle, "Once", &["--temperature", "NaN"]),
            "temperature",
        ),
        (json_args(bundle, "Once", &["--top-k", "0"]), "top_k"),
        (json_args(bundle, "Once", &["--top-p", "0"]), "top_p"),
        (json_args(bundle, "Once", &["--top-p", "1.5"]), "top_p"),
        (
            json_args(bundle, "Once", &["--eos-token", "320"]),
            "eos token id",
        ),
        (
            json_args(
                bundle,
                "Once",
                &["--max-new-tokens", "999999999999999999999999"],
            ),
            "max-new-tokens",
        ),
        (
            json_args(bundle, "", &[]),
            "prompt must contain at least one token",
        ),
        (
            json_args(bundle, &long_prompt, &[]),
            "exceeds model context",
        ),
        (
            json_args("/does/not/exist/bundle", "Once", &[]),
            "loading bundle",
        ),
    ];
    for (args, expected) in cases {
        let output = run(&args);
        assert!(
            !output.status.success(),
            "args {args:?} unexpectedly succeeded with {}",
            String::from_utf8_lossy(&output.stdout)
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr
                .to_ascii_lowercase()
                .contains(&expected.to_ascii_lowercase()),
            "args {args:?} stderr `{stderr}` did not contain `{expected}`"
        );
    }
}
