use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_tiny-eval")
}

fn run(args: &[&str]) -> Output {
    Command::new(binary())
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn assert_success(output: &Output) -> String {
    assert!(
        output.status.success(),
        "command failed\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout.clone()).unwrap()
}

fn run_json(args: &[&str]) -> Value {
    let output = run(args);
    let stdout = assert_success(&output);
    serde_json::from_str(&stdout).unwrap()
}

fn fixture_bundle() -> &'static str {
    "tests/fixtures/generation_mini"
}

fn fixture_shards() -> &'static str {
    "tests/fixtures/shards_mini"
}

fn fixture_prompts() -> &'static str {
    "tests/fixtures/evaluation_mini/prompts.json"
}

#[test]
fn heldout_cli_matches_fixture_repeats_and_protects_output() {
    let args = [
        "heldout",
        "--bundle",
        fixture_bundle(),
        "--shards",
        fixture_shards(),
        "--context-length",
        "8",
        "--windows",
        "6",
        "--batch-size",
        "2",
    ];
    let first = run_json(&args);
    let second = run_json(&args);
    assert_eq!(first["format_version"], 1);
    assert_eq!(first["tool"], "orvaxis-tiny-eval");
    assert_eq!(first["operation"], "heldout_evaluation");
    assert_eq!(first["bundle"]["parameters"], 7_632);
    assert_eq!(first["bundle"]["model_sha256"].as_str().unwrap().len(), 64);
    assert_eq!(first["dataset"]["split"], "validation");
    assert_eq!(first["dataset"]["source"]["records"], 4);
    assert_eq!(first["metrics"]["windows"], 6);
    assert_eq!(first["metrics"]["valid_tokens"], 48);
    assert_eq!(first["metrics"]["text_bytes"], 65);
    assert_eq!(first["settings"]["context_length"], 8);
    assert_eq!(first["settings"]["batches"], 3);
    assert_eq!(
        first["settings"]["window_specs"].as_array().unwrap().len(),
        6
    );
    assert_eq!(
        first["identity_checks"]["tokenizer_sha256_matches_dataset"],
        true
    );
    assert_eq!(
        first["identity_checks"]["bundle_dataset_manifest_matches"],
        false
    );
    assert_eq!(first["backend"]["backend"], "burn-flex-cpu");
    assert_eq!(first["backend"]["dtype"], "F32");
    assert!(first["hardware"]["logical_cpus"].as_u64().unwrap() >= 1);
    assert!(first["memory"]["peak_rss_bytes"].as_u64().unwrap() > 0);
    assert_eq!(first["metrics"], second["metrics"]);
    assert_eq!(first["settings"], second["settings"]);

    let expected: Value = serde_json::from_slice(
        &fs::read(root().join("tests/fixtures/evaluation_mini/expected.json")).unwrap(),
    )
    .unwrap();
    for key in [
        "nll_nats",
        "nll_bits",
        "loss",
        "perplexity",
        "bits_per_byte",
    ] {
        let actual = first["metrics"][key].as_f64().unwrap();
        let expected = expected["metrics"][key].as_f64().unwrap();
        assert!(
            (actual - expected).abs() <= 1e-5,
            "{key}: actual {actual} expected {expected}"
        );
    }

    let temp = tempfile::tempdir().unwrap();
    let output_path = temp.path().join("heldout.json");
    let output_arg = output_path.to_str().unwrap();
    let with_output = run(&[
        "heldout",
        "--bundle",
        fixture_bundle(),
        "--shards",
        fixture_shards(),
        "--context-length",
        "8",
        "--windows",
        "6",
        "--batch-size",
        "2",
        "--output",
        output_arg,
    ]);
    assert_success(&with_output);
    let written: Value = serde_json::from_slice(&fs::read(&output_path).unwrap()).unwrap();
    assert_eq!(written["metrics"], first["metrics"]);
    let duplicate = run(&[
        "heldout",
        "--bundle",
        fixture_bundle(),
        "--shards",
        fixture_shards(),
        "--context-length",
        "8",
        "--windows",
        "6",
        "--batch-size",
        "2",
        "--output",
        output_arg,
    ]);
    assert!(!duplicate.status.success());
    assert!(String::from_utf8_lossy(&duplicate.stderr).contains("already exists"));
    let overwrite = run(&[
        "heldout",
        "--bundle",
        fixture_bundle(),
        "--shards",
        fixture_shards(),
        "--context-length",
        "8",
        "--windows",
        "6",
        "--batch-size",
        "2",
        "--output",
        output_arg,
        "--force",
    ]);
    assert_success(&overwrite);
}

#[test]
fn prompts_cli_records_missing_and_partial_qualitative_assessments() {
    let base = [
        "prompts",
        "--bundle",
        fixture_bundle(),
        "--prompts",
        fixture_prompts(),
        "--max-new-tokens",
        "4",
    ];
    let unassessed = run_json(&base);
    assert_eq!(unassessed["operation"], "prompt_suite");
    assert_eq!(unassessed["settings"]["mode"], "greedy");
    assert_eq!(unassessed["results"].as_array().unwrap().len(), 2);
    assert_eq!(unassessed["results"][0]["id"], "once");
    assert_eq!(
        unassessed["results"][0]["generated_token_ids"],
        serde_json::json!([52, 52, 311, 311])
    );
    assert_eq!(unassessed["results"][0]["stop_reason"], "max_new_tokens");
    assert_eq!(unassessed["qualitative"]["status"], "not_assessed");
    assert_eq!(
        unassessed["qualitative"]["assessments"],
        serde_json::json!([])
    );
    assert_eq!(
        unassessed["qualitative"]["missing_prompt_ids"],
        serde_json::json!(["once", "time"])
    );
    assert_eq!(unassessed["qualitative"]["subjective"], true);

    let partial = run_json(&[
        "prompts",
        "--bundle",
        fixture_bundle(),
        "--prompts",
        fixture_prompts(),
        "--max-new-tokens",
        "4",
        "--assessment",
        "tests/fixtures/evaluation_mini/assessment_partial.json",
    ]);
    assert_eq!(partial["qualitative"]["status"], "partially_assessed");
    assert_eq!(
        partial["qualitative"]["missing_prompt_ids"],
        serde_json::json!(["time"])
    );
    assert_eq!(
        partial["qualitative"]["assessments"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        partial["qualitative"]["assessments"][0]["dimensions"]["repetition"]["rating"],
        2
    );
    assert!(partial["qualitative"]["assessments"][0]["dimensions"]["creativity"].is_null());
    assert_eq!(
        partial["qualitative"]["missing_dimensions"][0]["dimensions"]
            .as_array()
            .unwrap()
            .len(),
        3
    );

    let full = run_json(&[
        "prompts",
        "--bundle",
        fixture_bundle(),
        "--prompts",
        fixture_prompts(),
        "--max-new-tokens",
        "4",
        "--assessment",
        "tests/fixtures/evaluation_mini/assessment_full.json",
    ]);
    assert_eq!(full["qualitative"]["status"], "assessed");
    assert_eq!(
        full["qualitative"]["missing_prompt_ids"],
        serde_json::json!([])
    );
    assert_eq!(
        full["qualitative"]["assessments"].as_array().unwrap().len(),
        2
    );

    let sampled_args = [
        "prompts",
        "--bundle",
        fixture_bundle(),
        "--prompts",
        fixture_prompts(),
        "--max-new-tokens",
        "3",
        "--seed",
        "42",
        "--temperature",
        "0.8",
        "--top-k",
        "16",
        "--top-p",
        "0.9",
    ];
    let sampled_first = run_json(&sampled_args);
    let sampled_second = run_json(&sampled_args);
    assert_eq!(sampled_first["settings"]["mode"], "sampled");
    for (first, second) in sampled_first["results"]
        .as_array()
        .unwrap()
        .iter()
        .zip(sampled_second["results"].as_array().unwrap())
    {
        assert_eq!(first["prompt_token_ids"], second["prompt_token_ids"]);
        assert_eq!(first["generated_token_ids"], second["generated_token_ids"]);
        assert_eq!(first["generated_text"], second["generated_text"]);
        assert_eq!(first["stop_reason"], second["stop_reason"]);
    }

    let bad_assessment = run(&[
        "prompts",
        "--bundle",
        fixture_bundle(),
        "--prompts",
        fixture_prompts(),
        "--max-new-tokens",
        "4",
        "--assessment",
        "does/not/exist.json",
    ]);
    assert!(!bad_assessment.status.success());
    let bad_options = run(&[
        "prompts",
        "--bundle",
        fixture_bundle(),
        "--prompts",
        fixture_prompts(),
        "--max-new-tokens",
        "0",
    ]);
    assert!(!bad_options.status.success());
}

#[test]
fn bench_inference_and_bench_train_are_bounded_and_recorded() {
    let benchmark_args = [
        "bench-inference",
        "--bundle",
        fixture_bundle(),
        "--prompt",
        "Once",
        "--max-new-tokens",
        "4",
        "--warmup",
        "1",
        "--repetitions",
        "2",
    ];
    let first = run_json(&benchmark_args);
    let second = run_json(&benchmark_args);
    assert_eq!(first["operation"], "inference_benchmark");
    assert_eq!(
        first["generated_token_ids"],
        serde_json::json!([52, 52, 311, 311])
    );
    assert_eq!(first["warmup_runs"], 1);
    assert_eq!(first["runs"].as_array().unwrap().len(), 2);
    assert_eq!(first["repeat_tokens_identical"], true);
    assert_eq!(first["generated_token_ids"], second["generated_token_ids"]);
    assert!(
        first["summary"]["median_tokens_per_second"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    assert!(
        first["summary"]["median_generation_seconds"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    assert!(
        first["summary"]["median_time_to_first_token_seconds"]
            .as_f64()
            .unwrap()
            >= 0.0
    );
    assert_eq!(first["memory"]["model_file_bytes"], 31_920);

    let train_args = [
        "bench-train",
        "--config",
        "configs/train-fixture.toml",
        "--shards",
        fixture_shards(),
        "--steps",
        "1",
    ];
    let train = run_json(&train_args);
    assert_eq!(train["operation"], "training_benchmark");
    assert_eq!(train["summary"]["updates"], 1);
    assert_eq!(train["summary"]["tokens"], 64);
    assert_eq!(train["updates"].as_array().unwrap().len(), 1);
    assert!(train["summary"]["median_update_seconds"].as_f64().unwrap() > 0.0);
    assert!(
        train["summary"]["median_tokens_per_second"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    assert_eq!(train["backend"]["backend"], "burn-flex-cpu");
    assert_eq!(train["dataset"]["split"], "train");
    assert_eq!(
        train["dataset"]["tokenizer_sha256"],
        "09823510c55f1f9740d9ff5683a7ce07d56eec771a966e2b1e99c6cea9c46fc3"
    );
    assert!(
        train["measurement_scope"]
            .as_str()
            .unwrap()
            .contains("bounded")
    );
    assert!(train["config_sha256"].as_str().unwrap().len() == 64);
    assert_eq!(train["dataset"]["source"]["records"], 16);

    let too_many = run(&[
        "bench-train",
        "--config",
        "configs/train-fixture.toml",
        "--shards",
        fixture_shards(),
        "--steps",
        "21",
    ]);
    assert!(!too_many.status.success());
    assert!(String::from_utf8_lossy(&too_many.stderr).contains("steps must be in 1..=20"));

    let beyond_config = run(&[
        "bench-train",
        "--config",
        "configs/train-fixture.toml",
        "--shards",
        fixture_shards(),
        "--steps",
        "4",
    ]);
    assert!(!beyond_config.status.success());
    assert!(String::from_utf8_lossy(&beyond_config.stderr).contains("exceeds configured"));
}

#[test]
fn summarize_cli_writes_reproducible_summary_and_protects_artifacts() {
    let temp = tempfile::tempdir().unwrap();
    let heldout = temp.path().join("heldout.json");
    let prompts = temp.path().join("prompts.json");
    let inference = temp.path().join("bench.json");
    let train = temp.path().join("train.json");
    for (path, args) in [
        (
            &heldout,
            vec![
                "heldout",
                "--bundle",
                fixture_bundle(),
                "--shards",
                fixture_shards(),
                "--context-length",
                "8",
                "--windows",
                "6",
                "--batch-size",
                "2",
            ],
        ),
        (
            &prompts,
            vec![
                "prompts",
                "--bundle",
                fixture_bundle(),
                "--prompts",
                fixture_prompts(),
                "--max-new-tokens",
                "4",
            ],
        ),
        (
            &inference,
            vec![
                "bench-inference",
                "--bundle",
                fixture_bundle(),
                "--prompt",
                "Once",
                "--max-new-tokens",
                "4",
                "--repetitions",
                "1",
                "--warmup",
                "0",
            ],
        ),
        (
            &train,
            vec![
                "bench-train",
                "--config",
                "configs/train-fixture.toml",
                "--shards",
                fixture_shards(),
                "--steps",
                "1",
            ],
        ),
    ] {
        let mut full = args;
        full.push("--output");
        let path_string = path.to_str().unwrap().to_string();
        // Own the path string for the argument slice lifetime.
        let path_ref: &str = &path_string;
        full.push(path_ref);
        let output = run(&full);
        assert_success(&output);
    }
    let out_dir = temp.path().join("summary");
    let summarize = |force: bool| {
        let mut args = vec![
            "summarize".to_string(),
            "--input".to_string(),
            heldout.to_string_lossy().into_owned(),
            "--input".to_string(),
            prompts.to_string_lossy().into_owned(),
            "--input".to_string(),
            inference.to_string_lossy().into_owned(),
            "--input".to_string(),
            train.to_string_lossy().into_owned(),
            "--output-dir".to_string(),
            out_dir.to_string_lossy().into_owned(),
        ];
        if force {
            args.push("--force".to_string());
        }
        let refs: Vec<&str> = args.iter().map(String::as_str).collect();
        run(&refs)
    };
    assert_success(&summarize(false));
    let summary_json: Value =
        serde_json::from_slice(&fs::read(out_dir.join("summary.json")).unwrap()).unwrap();
    assert_eq!(summary_json["operation"], "summary");
    assert_eq!(summary_json["sources"].as_array().unwrap().len(), 4);
    assert_eq!(summary_json["models"].as_array().unwrap().len(), 2);
    let bundle_model = summary_json["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["label"] == "generation_mini")
        .unwrap();
    assert_eq!(
        bundle_model["missing_operations"],
        serde_json::json!(["training_benchmark"])
    );
    assert_eq!(bundle_model["heldout"]["metrics"]["valid_tokens"], 48);
    assert_eq!(
        bundle_model["prompt_suite"]["qualitative"]["status"],
        "not_assessed"
    );
    assert!(bundle_model["inference_benchmark"]["summary"]["median_tokens_per_second"].is_number());
    let markdown = fs::read_to_string(out_dir.join("summary.md")).unwrap();
    assert!(markdown.contains("not included"));
    assert!(markdown.contains("n/a"));
    assert!(markdown.contains("not_assessed"));
    assert!(markdown.contains("bounded single-process training throughput check"));
    for name in [
        "validation_loss.svg",
        "validation_perplexity.svg",
        "validation_bits_per_byte.svg",
        "inference_throughput.svg",
        "peak_memory.svg",
        "training_throughput.svg",
    ] {
        let svg = fs::read_to_string(out_dir.join(name)).unwrap();
        assert!(svg.contains("<svg") && svg.contains("</svg>"), "{name}");
    }
    let duplicate = summarize(false);
    assert!(!duplicate.status.success());
    assert!(String::from_utf8_lossy(&duplicate.stderr).contains("already exists"));
    assert_success(&summarize(true));

    let bad_input = temp.path().join("bad.json");
    fs::write(&bad_input, "{}").unwrap();
    let bad = run(&[
        "summarize",
        "--input",
        bad_input.to_str().unwrap(),
        "--output-dir",
        temp.path().join("bad-summary").to_str().unwrap(),
    ]);
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("format_version"));
}

#[test]
fn cli_reports_clear_errors_for_missing_inputs() {
    let missing_bundle = run(&[
        "heldout",
        "--bundle",
        "does/not/exist",
        "--shards",
        fixture_shards(),
    ]);
    assert!(!missing_bundle.status.success());
    assert!(String::from_utf8_lossy(&missing_bundle.stderr).contains("loading bundle"));
    let bad_shards = run(&[
        "heldout",
        "--bundle",
        fixture_bundle(),
        "--shards",
        "does/not/exist",
    ]);
    assert!(!bad_shards.status.success());
    assert!(String::from_utf8_lossy(&bad_shards.stderr).contains("opening shards"));
    let missing_prompts = run(&[
        "prompts",
        "--bundle",
        fixture_bundle(),
        "--prompts",
        "does/not/exist.json",
        "--max-new-tokens",
        "1",
    ]);
    assert!(!missing_prompts.status.success());
    assert!(String::from_utf8_lossy(&missing_prompts.stderr).contains("prompt suite"));
    let too_many_sampling = run(&[
        "bench-inference",
        "--bundle",
        fixture_bundle(),
        "--prompt",
        "Once",
        "--repetitions",
        "0",
    ]);
    assert!(!too_many_sampling.status.success());
    assert!(String::from_utf8_lossy(&too_many_sampling.stderr).contains("repetitions"));
}
