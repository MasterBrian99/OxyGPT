use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use oxygpt_dataset::normalize::{assign_validation, split_bucket};
use oxygpt_dataset::{DatasetError, NormalizeOptions, normalize_source, stream::story_digest};
use serde_json::Value;

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tinystories_mini")
}

fn write_file(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, content).unwrap();
}

fn read_stories(path: &Path) -> Vec<String> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|line| {
            let value: Value = serde_json::from_str(line).unwrap();
            let object = value.as_object().unwrap();
            assert_eq!(object.len(), 1);
            object["story"].as_str().unwrap().to_string()
        })
        .collect()
}

fn sha256_file(path: &Path) -> String {
    oxygpt_dataset::inspect::sha256_file(path).unwrap().1
}

#[test]
fn normalizes_with_deterministic_story_level_holdout() {
    let root = fixture_root();
    let before: Vec<String> = fs::read_dir(root.join("TinyStories_all_data"))
        .unwrap()
        .map(|entry| {
            let path = entry.unwrap().path();
            sha256_file(&path)
        })
        .collect();

    let temp = tempfile::tempdir().unwrap();
    let output = temp.path().join("normalized");
    let options = NormalizeOptions {
        validation_fraction: 0.5,
        seed: 42,
        force: false,
    };
    let report = normalize_source(&root, &output, &options).unwrap();

    assert_eq!(report.format_version, 1);
    assert_eq!(report.operation, "normalize");
    assert_eq!(report.split.seed, 42);
    assert_eq!(report.split.validation_fraction, 0.5);
    assert_eq!(report.split.assigned_records, 5);
    assert_eq!(
        report.split.train_records + report.split.validation_records,
        5
    );
    assert_eq!(report.exclusions.malformed_records, 1);
    assert_eq!(report.exclusions.empty_stories, 1);
    assert_eq!(report.exclusions.total_excluded, 2);
    assert_eq!(report.exclusions.examples.len(), 2);
    assert!(
        report
            .exclusions
            .examples
            .iter()
            .any(|example| example.reason.contains("empty"))
    );
    assert_eq!(report.duplicates.unique_stories, 4);
    assert_eq!(report.duplicates.duplicate_records, 1);
    assert_eq!(report.duplicates.duplicate_groups, 1);
    assert_eq!(report.duplicates.max_multiplicity, 2);
    assert_eq!(report.duplicates.cross_split_duplicates, 0);

    let train_stories = read_stories(&output.join("train.jsonl"));
    let validation_stories = read_stories(&output.join("validation.jsonl"));
    assert_eq!(train_stories.len() as u64, report.split.train_records);
    assert_eq!(
        validation_stories.len() as u64,
        report.split.validation_records
    );
    assert_eq!(train_stories.len() + validation_stories.len(), 5);
    assert!(!train_stories.is_empty() && !validation_stories.is_empty());

    // The duplicated fox story must stay together in one split.
    let fox = "Once upon a time, a tiny fox found a red ball.\nShe rolled it home to her den.";
    let fox_train = train_stories.iter().filter(|s| s.as_str() == fox).count();
    let fox_validation = validation_stories
        .iter()
        .filter(|s| s.as_str() == fox)
        .count();
    assert!(fox_train == 2 || fox_validation == 2);
    assert!(fox_train == 0 || fox_validation == 0);

    // Unicode text and tabs/newlines are preserved exactly, not trimmed.
    let all: Vec<&String> = train_stories
        .iter()
        .chain(validation_stories.iter())
        .collect();
    assert!(
        all.iter()
            .any(|story| story.as_str() == "Zoë saw a 🐢 near the pond.\n\tIt smiled.")
    );
    assert!(all.iter().all(|story| !story.is_empty()));

    for output_file in [&report.outputs.train, &report.outputs.validation] {
        let path = output.join(output_file.name);
        let bytes = fs::read(&path).unwrap();
        assert_eq!(bytes.len() as u64, output_file.bytes);
        assert_eq!(sha256_file(&path), output_file.sha256);
        assert_eq!(output_file.records, read_stories(&path).len() as u64);
    }
    assert!(output.join("normalization-report.json").exists());
    let report_value: Value = serde_json::from_str(
        &fs::read_to_string(output.join("normalization-report.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(report_value["split"]["assigned_records"], 5);
    assert_eq!(report_value["source"]["source_read_only"], true);

    // Source files remain unchanged and no temporary files remain.
    let after: Vec<String> = fs::read_dir(root.join("TinyStories_all_data"))
        .unwrap()
        .map(|entry| {
            let path = entry.unwrap().path();
            sha256_file(&path)
        })
        .collect();
    assert_eq!(before, after);
    let leftovers: Vec<_> = fs::read_dir(&output)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().to_string())
        .filter(|name| name.starts_with('.'))
        .collect();
    assert!(leftovers.is_empty(), "temp files left: {leftovers:?}");
}

#[test]
fn same_seed_is_byte_identical_and_different_seed_changes_buckets() {
    let root = fixture_root();
    let temp = tempfile::tempdir().unwrap();
    let options = NormalizeOptions {
        validation_fraction: 0.5,
        seed: 7,
        force: false,
    };
    let first = temp.path().join("first");
    let second = temp.path().join("second");
    let report1 = normalize_source(&root, &first, &options).unwrap();
    let report2 = normalize_source(&root, &second, &options).unwrap();
    assert_eq!(
        fs::read(first.join("train.jsonl")).unwrap(),
        fs::read(second.join("train.jsonl")).unwrap()
    );
    assert_eq!(
        fs::read(first.join("validation.jsonl")).unwrap(),
        fs::read(second.join("validation.jsonl")).unwrap()
    );
    assert_eq!(report1.outputs.train.sha256, report2.outputs.train.sha256);
    assert_eq!(
        report1.outputs.validation.sha256,
        report2.outputs.validation.sha256
    );

    let story = "A small bird sang on a wire.";
    assert_ne!(split_bucket(1, story), split_bucket(2, story));
    assert!(assign_validation(1, 1.0, story));
    assert!(!assign_validation(1, 0.0, story));
}

#[test]
fn protects_existing_outputs_and_source_read_only() {
    let root = fixture_root();
    let temp = tempfile::tempdir().unwrap();
    let output = temp.path().join("out");
    let options = NormalizeOptions {
        validation_fraction: 0.5,
        seed: 42,
        force: false,
    };
    normalize_source(&root, &output, &options).unwrap();
    let error = normalize_source(&root, &output, &options).unwrap_err();
    match error {
        DatasetError::OutputExists { path } => {
            assert!(path.ends_with("train.jsonl"));
        }
        other => panic!("unexpected error: {other}"),
    }

    let force_options = NormalizeOptions {
        force: true,
        ..options
    };
    normalize_source(&root, &output, &force_options).unwrap();

    // Output inside the read-only source must be rejected before creating it.
    let forbidden = root.join("normalized-out");
    let error = normalize_source(&root, &forbidden, &options).unwrap_err();
    assert!(matches!(error, DatasetError::OutputInsideSource { .. }));
    assert!(!forbidden.exists());
}

#[test]
fn rejects_invalid_fraction() {
    let root = fixture_root();
    let temp = tempfile::tempdir().unwrap();
    for fraction in [0.0, 1.0, -0.1, 1.1, f64::NAN, f64::INFINITY] {
        let options = NormalizeOptions {
            validation_fraction: fraction,
            seed: 42,
            force: false,
        };
        let error = normalize_source(&root, &temp.path().join("out"), &options).unwrap_err();
        assert!(matches!(error, DatasetError::InvalidArgument(_)));
    }
}

#[test]
fn malformed_json_fails_clearly_and_leaves_no_outputs() {
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("source");
    write_file(&source.join("data00.json"), r#"[{"story":"ok"},{"story":"#);
    let output = temp.path().join("out");
    let error = normalize_source(&source, &output, &NormalizeOptions::default()).unwrap_err();
    match error {
        DatasetError::InvalidJson { path, .. } => assert!(path.ends_with("data00.json")),
        other => panic!("unexpected error: {other}"),
    }
    if output.exists() {
        let entries: Vec<_> = fs::read_dir(&output).unwrap().collect();
        assert!(entries.is_empty(), "partial outputs remained: {entries:?}");
    }
}

#[test]
fn duplicate_digest_is_stable() {
    let digest = story_digest("same story");
    assert_eq!(digest, story_digest("same story"));
    let mut counts = BTreeMap::new();
    *counts.entry(digest).or_insert(0) += 1;
    assert_eq!(counts[&digest], 1);
}
