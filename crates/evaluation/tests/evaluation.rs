use std::fs;
use std::path::{Path, PathBuf};

use burn::tensor::Device;
use oxygpt_evaluation::{
    AssessmentFile, AssessmentIdentity, BackendInfo, BundleIdentity, DatasetIdentity, HardwareInfo,
    HeldoutOptions, HeldoutReport, IdentityChecks, InferenceBenchOptions, MemoryInfo, PromptSuite,
    SummaryInput, benchmark_inference, build_qualitative_report, build_summary, evaluate_heldout,
    run_prompt_suite, select_fixed_windows, sha256_hex,
};
use oxygpt_inference::{GenerateOptions, load_bundle};
use oxygpt_shards::{ShardSet, Split, SplitReader};
use serde_json::Value;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn bundle_dir() -> PathBuf {
    root().join("tests/fixtures/generation_mini")
}

fn shards_dir() -> PathBuf {
    root().join("tests/fixtures/shards_mini")
}

fn fixture_dir() -> PathBuf {
    root().join("tests/fixtures/evaluation_mini")
}

fn assert_close(actual: f64, expected: f64, tolerance: f64, name: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{name}: actual {actual} expected {expected} difference {} > {tolerance}",
        (actual - expected).abs()
    );
}

#[test]
fn fixture_heldout_matches_shared_python_expectations_and_repeats_exactly() {
    let expected: Value =
        serde_json::from_slice(&fs::read(fixture_dir().join("expected.json")).unwrap()).unwrap();
    let device = Device::flex();
    let bundle = load_bundle(&bundle_dir(), &device).unwrap();
    let shards = ShardSet::open(&shards_dir()).unwrap();
    let reader = shards.validation();
    let options = HeldoutOptions {
        context_length: expected["settings"]["context_length"].as_u64().unwrap() as usize,
        windows: expected["settings"]["windows"].as_u64().unwrap() as usize,
        batch_size: expected["settings"]["batch_size"].as_u64().unwrap() as usize,
    };
    let first = evaluate_heldout(&bundle.model, &bundle.tokenizer, &reader, &options).unwrap();
    let second = evaluate_heldout(&bundle.model, &bundle.tokenizer, &reader, &options).unwrap();
    assert_eq!(
        first, second,
        "deterministic evaluation must repeat exactly"
    );

    let expected_windows: Vec<(usize, u64)> = expected["windows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|window| {
            (
                window["shard"].as_u64().unwrap() as usize,
                window["start"].as_u64().unwrap(),
            )
        })
        .collect();
    let actual_windows: Vec<(usize, u64)> = first
        .window_specs
        .iter()
        .map(|window| (window.shard, window.start))
        .collect();
    assert_eq!(actual_windows, expected_windows);

    let metrics = &first.metrics;
    let expected_metrics = &expected["metrics"];
    assert_eq!(
        metrics.windows,
        expected_metrics["windows"].as_u64().unwrap() as usize
    );
    assert_eq!(
        metrics.valid_tokens,
        expected_metrics["valid_tokens"].as_u64().unwrap()
    );
    assert_eq!(
        metrics.text_bytes,
        expected_metrics["text_bytes"].as_u64().unwrap()
    );
    assert_close(
        metrics.nll_nats,
        expected_metrics["nll_nats"].as_f64().unwrap(),
        1e-5,
        "nll_nats",
    );
    assert_close(
        metrics.nll_bits,
        expected_metrics["nll_bits"].as_f64().unwrap(),
        1e-5,
        "nll_bits",
    );
    assert_close(
        metrics.loss,
        expected_metrics["loss"].as_f64().unwrap(),
        1e-5,
        "loss",
    );
    assert_close(
        metrics.perplexity,
        expected_metrics["perplexity"].as_f64().unwrap(),
        1e-5,
        "perplexity",
    );
    assert_close(
        metrics.bits_per_byte.unwrap(),
        expected_metrics["bits_per_byte"].as_f64().unwrap(),
        1e-5,
        "bits_per_byte",
    );

    let single = evaluate_heldout(
        &bundle.model,
        &bundle.tokenizer,
        &reader,
        &HeldoutOptions {
            batch_size: 1,
            ..options
        },
    )
    .unwrap();
    assert_eq!(single.metrics.valid_tokens, metrics.valid_tokens);
    assert_eq!(single.metrics.text_bytes, metrics.text_bytes);
    assert_eq!(single.window_specs, first.window_specs);
    assert_close(single.metrics.loss, metrics.loss, 1e-5, "batch change loss");
    assert_close(
        single.metrics.bits_per_byte.unwrap(),
        metrics.bits_per_byte.unwrap(),
        1e-5,
        "batch change bits per byte",
    );

    let bundle_identity = BundleIdentity::from_bundle(&bundle_dir(), &bundle).unwrap();
    let dataset =
        DatasetIdentity::from_manifest(&shards_dir(), shards.manifest(), Split::Validation)
            .unwrap();
    let checks = IdentityChecks::compare(&bundle_identity, &dataset);
    assert!(checks.tokenizer_sha256_matches_dataset);
    assert!(checks.tokenizer_contract_matches_dataset);
    assert!(
        !checks.bundle_dataset_manifest_matches,
        "synthetic generation fixture metadata is not tied to shards_mini"
    );
    assert_eq!(bundle_identity.parameters, 7_632);
    assert_eq!(dataset.source.records, 4);
    assert_eq!(dataset.split_token_count, 184);
    assert_eq!(dataset.split_shard_count, 4);
}

fn fixture_reader<'a>(shards: &'a ShardSet) -> SplitReader<'a> {
    shards.validation()
}

#[test]
fn heldout_rejects_invalid_options_and_insufficient_windows() {
    let device = Device::flex();
    let bundle = load_bundle(&bundle_dir(), &device).unwrap();
    let shards = ShardSet::open(&shards_dir()).unwrap();
    let reader = fixture_reader(&shards);
    let cases = [
        HeldoutOptions {
            context_length: 0,
            windows: 1,
            batch_size: 1,
        },
        HeldoutOptions {
            context_length: 17,
            windows: 1,
            batch_size: 1,
        },
        HeldoutOptions {
            context_length: 8,
            windows: 0,
            batch_size: 1,
        },
        HeldoutOptions {
            context_length: 8,
            windows: 1,
            batch_size: 0,
        },
        HeldoutOptions {
            context_length: 8,
            windows: 1000,
            batch_size: 1,
        },
    ];
    for options in cases {
        assert!(
            evaluate_heldout(&bundle.model, &bundle.tokenizer, &reader, &options).is_err(),
            "{options:?} should fail"
        );
    }
    assert!(select_fixed_windows(&reader, 8, 1).is_ok());
    let error = select_fixed_windows(&reader, 8, 1000)
        .unwrap_err()
        .to_string();
    assert!(error.contains("only"), "{error}");
}

#[test]
fn prompt_suite_runs_are_deterministic_and_sampling_is_reproducible() {
    let device = Device::flex();
    let bundle = load_bundle(&bundle_dir(), &device).unwrap();
    let suite = PromptSuite::from_file(&fixture_dir().join("prompts.json")).unwrap();
    let greedy = GenerateOptions {
        max_new_tokens: 4,
        eos_token: Some(bundle.tokenizer.eos_token_id()),
        ..Default::default()
    };
    let first = run_prompt_suite(&bundle.model, &bundle.tokenizer, &suite, &greedy).unwrap();
    let second = run_prompt_suite(&bundle.model, &bundle.tokenizer, &suite, &greedy).unwrap();
    assert_eq!(first.len(), 2);
    assert_eq!(first[0].id, "once");
    assert_eq!(first[1].id, "time");
    assert_eq!(first[0].prompt_token_ids, vec![304, 307]);
    assert_eq!(first[0].generated_token_ids, vec![52, 52, 311, 311]);
    assert_eq!(first[0].stop_reason, "max_new_tokens");
    assert_eq!(first[0].generated_tokens, 4);
    assert!(first[0].generated_text.contains('Q'));
    assert!(first[0].full_text.starts_with("Once"));
    assert!(first[0].generation_seconds >= 0.0);
    assert!(first[0].tokens_per_second >= 0.0);
    for (a, b) in first.iter().zip(&second) {
        assert_eq!(a.id, b.id);
        assert_eq!(a.prompt_token_ids, b.prompt_token_ids);
        assert_eq!(a.generated_token_ids, b.generated_token_ids);
        assert_eq!(a.generated_text, b.generated_text);
        assert_eq!(a.stop_reason, b.stop_reason);
    }

    let sampled = GenerateOptions {
        max_new_tokens: 4,
        seed: Some(42),
        temperature: 0.8,
        top_k: Some(16),
        top_p: Some(0.9),
        eos_token: Some(bundle.tokenizer.eos_token_id()),
    };
    let sampled_first =
        run_prompt_suite(&bundle.model, &bundle.tokenizer, &suite, &sampled).unwrap();
    let sampled_second =
        run_prompt_suite(&bundle.model, &bundle.tokenizer, &suite, &sampled).unwrap();
    for (a, b) in sampled_first.iter().zip(&sampled_second) {
        assert_eq!(a.generated_token_ids, b.generated_token_ids);
        assert_eq!(a.generated_text, b.generated_text);
    }

    let long_suite = PromptSuite {
        format_version: 1,
        suite: "too-long".into(),
        prompts: vec![oxygpt_evaluation::Prompt {
            id: "long".into(),
            text: "word ".repeat(40),
        }],
    };
    let error = run_prompt_suite(&bundle.model, &bundle.tokenizer, &long_suite, &greedy)
        .unwrap_err()
        .to_string();
    assert!(error.contains("exceeds model context"), "{error}");

    let invalid_eos = GenerateOptions {
        max_new_tokens: 1,
        eos_token: Some(320),
        ..Default::default()
    };
    assert!(run_prompt_suite(&bundle.model, &bundle.tokenizer, &suite, &invalid_eos).is_err());
}

#[test]
fn qualitative_fixtures_mark_missing_prompts_and_dimensions() {
    let suite = PromptSuite::from_file(&fixture_dir().join("prompts.json")).unwrap();
    let partial_path = fixture_dir().join("assessment_partial.json");
    let partial = AssessmentFile::from_file(&partial_path).unwrap();
    let report = build_qualitative_report(
        &suite,
        Some(AssessmentIdentity::from_file(&partial_path).unwrap()),
        Some(&partial),
    )
    .unwrap();
    assert_eq!(report.status, "partially_assessed");
    assert_eq!(report.missing_prompt_ids, vec!["time"]);
    assert_eq!(report.assessments.len(), 1);
    assert_eq!(report.assessments[0].prompt_id, "once");
    assert_eq!(report.assessments[0].missing_dimensions.len(), 3);
    assert!(report.assessments[0].dimensions["repetition"].is_some());
    assert!(report.assessments[0].dimensions["creativity"].is_none());
    assert_eq!(report.missing_dimensions.len(), 1);

    let full_path = fixture_dir().join("assessment_full.json");
    let full = AssessmentFile::from_file(&full_path).unwrap();
    let report = build_qualitative_report(&suite, None, Some(&full)).unwrap();
    assert_eq!(report.status, "assessed");
    assert!(report.missing_prompt_ids.is_empty());
    assert!(report.missing_dimensions.is_empty());
    assert_eq!(report.assessments.len(), 2);

    let none = build_qualitative_report(&suite, None, None).unwrap();
    assert_eq!(none.status, "not_assessed");
    assert!(none.assessments.is_empty());
    assert_eq!(none.missing_prompt_ids, vec!["once", "time"]);
    let value = serde_json::to_value(&none).unwrap();
    assert_eq!(value["assessments"], serde_json::json!([]));

    let temp = tempfile::tempdir().unwrap();
    let bad_path = temp.path().join("bad.json");
    fs::write(
        &bad_path,
        r#"{"format_version":1,"subjective":true,"assessor":"x","assessments":[{"prompt_id":"once","dimensions":{"humor":{"rating":3,"notes":"no"}}}]}"#,
    )
    .unwrap();
    assert!(AssessmentFile::from_file(&bad_path).is_err());
}

#[test]
fn inference_benchmark_repeats_tokens_and_validates_options() {
    let device = Device::flex();
    let bundle = load_bundle(&bundle_dir(), &device).unwrap();
    let options = InferenceBenchOptions {
        prompt: "Once".into(),
        generate: GenerateOptions {
            max_new_tokens: 4,
            eos_token: Some(bundle.tokenizer.eos_token_id()),
            ..Default::default()
        },
        warmup: 1,
        repetitions: 2,
    };
    let benchmark = benchmark_inference(&bundle.model, &bundle.tokenizer, &options).unwrap();
    assert_eq!(benchmark.generated_token_ids, vec![52, 52, 311, 311]);
    assert_eq!(benchmark.stop_reason, "max_new_tokens");
    assert_eq!(benchmark.warmup_runs, 1);
    assert_eq!(benchmark.runs.len(), 2);
    assert!(benchmark.repeat_tokens_identical);
    assert_eq!(benchmark.runs[0].generated_tokens, 4);
    assert!(benchmark.runs[0].time_to_first_token_seconds.is_some());
    assert!(benchmark.summary.median_tokens_per_second >= 0.0);
    assert!(benchmark.summary.median_generation_seconds >= 0.0);
    assert!(benchmark.generated_text.contains('Q'));

    let sampled = InferenceBenchOptions {
        prompt: "Once".into(),
        generate: GenerateOptions {
            max_new_tokens: 3,
            seed: Some(42),
            temperature: 0.8,
            top_k: Some(16),
            top_p: Some(0.9),
            eos_token: Some(bundle.tokenizer.eos_token_id()),
        },
        warmup: 0,
        repetitions: 2,
    };
    let benchmark = benchmark_inference(&bundle.model, &bundle.tokenizer, &sampled).unwrap();
    assert_eq!(benchmark.generated_token_ids.len(), 3);
    assert!(benchmark.repeat_tokens_identical);

    let invalid = InferenceBenchOptions {
        repetitions: 0,
        ..options.clone()
    };
    assert!(benchmark_inference(&bundle.model, &bundle.tokenizer, &invalid).is_err());
    let invalid = InferenceBenchOptions {
        prompt: String::new(),
        ..options
    };
    assert!(benchmark_inference(&bundle.model, &bundle.tokenizer, &invalid).is_err());
}

#[test]
fn summary_groups_reports_marks_missing_data_and_renders_svg_plots() {
    let device = Device::flex();
    let bundle = load_bundle(&bundle_dir(), &device).unwrap();
    let shards = ShardSet::open(&shards_dir()).unwrap();
    let reader = shards.validation();
    let heldout_result = evaluate_heldout(
        &bundle.model,
        &bundle.tokenizer,
        &reader,
        &HeldoutOptions {
            context_length: 8,
            windows: 6,
            batch_size: 2,
        },
    )
    .unwrap();
    let bundle_identity = BundleIdentity::from_bundle(&bundle_dir(), &bundle).unwrap();
    let dataset =
        DatasetIdentity::from_manifest(&shards_dir(), shards.manifest(), Split::Validation)
            .unwrap();
    let checks = IdentityChecks::compare(&bundle_identity, &dataset);
    let heldout = HeldoutReport::new(
        bundle_identity.clone(),
        dataset,
        checks,
        heldout_result,
        HardwareInfo::detect(),
        BackendInfo::for_device("cpu").unwrap(),
        0.01,
        0.001,
        0.01,
        MemoryInfo::capture(
            Some(bundle_identity.model_file_bytes),
            Some(bundle.metadata.tokenizer.bytes),
        ),
    );
    let suite = PromptSuite::from_file(&fixture_dir().join("prompts.json")).unwrap();
    let results = run_prompt_suite(
        &bundle.model,
        &bundle.tokenizer,
        &suite,
        &GenerateOptions {
            max_new_tokens: 4,
            eos_token: Some(bundle.tokenizer.eos_token_id()),
            ..Default::default()
        },
    )
    .unwrap();
    let qualitative = build_qualitative_report(&suite, None, None).unwrap();
    let prompts = oxygpt_evaluation::PromptSuiteReport::new(
        bundle_identity.clone(),
        oxygpt_evaluation::SuiteIdentity::from_file(&fixture_dir().join("prompts.json"), &suite)
            .unwrap(),
        oxygpt_evaluation::SamplingSettings::from_options(&GenerateOptions {
            max_new_tokens: 4,
            eos_token: Some(bundle.tokenizer.eos_token_id()),
            ..Default::default()
        })
        .unwrap(),
        HardwareInfo::detect(),
        BackendInfo::for_device("cpu").unwrap(),
        0.01,
        results,
        qualitative,
        MemoryInfo::capture(
            Some(bundle_identity.model_file_bytes),
            Some(bundle.metadata.tokenizer.bytes),
        ),
    )
    .unwrap();
    let heldout_value = serde_json::to_value(&heldout).unwrap();
    let prompt_value = serde_json::to_value(&prompts).unwrap();
    let heldout_bytes = serde_json::to_vec_pretty(&heldout_value).unwrap();
    let prompt_bytes = serde_json::to_vec_pretty(&prompt_value).unwrap();
    let inputs = vec![
        SummaryInput {
            path: "heldout.json".into(),
            sha256: sha256_hex(&heldout_bytes),
            value: heldout_value.clone(),
        },
        SummaryInput {
            path: "prompts.json".into(),
            sha256: sha256_hex(&prompt_bytes),
            value: prompt_value,
        },
    ];
    let artifacts = build_summary(&inputs).unwrap();
    assert_eq!(artifacts.document.models.len(), 1);
    let model = &artifacts.document.models[0];
    assert_eq!(model.label, "generation_mini");
    assert!(model.heldout.is_some());
    assert!(model.prompt_suite.is_some());
    assert!(model.inference_benchmark.is_none());
    assert!(model.training_benchmark.is_none());
    assert!(
        model
            .missing_operations
            .contains(&"inference_benchmark".to_string())
    );
    assert!(
        model
            .missing_operations
            .contains(&"training_benchmark".to_string())
    );
    assert!(artifacts.summary_markdown.contains("not included"));
    assert!(artifacts.summary_markdown.contains("n/a"));
    assert!(artifacts.summary_markdown.contains("not_assessed"));
    assert!(artifacts.summary_markdown.contains("generation_mini"));
    assert_eq!(artifacts.plots.len(), 6);
    for (name, svg) in &artifacts.plots {
        assert!(name.ends_with(".svg"));
        assert!(svg.contains("<svg"));
        assert!(svg.contains("</svg>"));
    }
    assert!(artifacts.summary_json.ends_with('\n'));
    assert!(
        artifacts
            .summary_json
            .contains("\"operation\": \"summary\"")
    );

    let mut second_value = heldout_value;
    second_value["bundle"]["model_sha256"] = serde_json::json!("f".repeat(64));
    second_value["bundle"]["path"] = serde_json::json!("runs/other-model/bundle");
    second_value["bundle"]["parameters"] = serde_json::json!(999_999);
    second_value["bundle"]["training_tokens"] = serde_json::json!(123_456_789);
    let second_bytes = serde_json::to_vec_pretty(&second_value).unwrap();
    let confounded = build_summary(&[
        inputs[0].clone(),
        SummaryInput {
            path: "other.json".into(),
            sha256: sha256_hex(&second_bytes),
            value: second_value,
        },
    ])
    .unwrap();
    assert_eq!(confounded.document.models.len(), 2);
    assert!(
        confounded
            .document
            .notes
            .iter()
            .any(|note| note.contains("confounded"))
    );
    let labels: Vec<_> = confounded
        .document
        .models
        .iter()
        .map(|model| model.label.as_str())
        .collect();
    assert!(labels.contains(&"generation_mini"));
    assert!(labels.contains(&"other-model"));
}
