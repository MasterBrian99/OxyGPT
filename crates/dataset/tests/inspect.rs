use std::fs;
use std::path::{Path, PathBuf};

use oxygpt_dataset::inspect::sha256_file;
use oxygpt_dataset::{DatasetError, discover_source, inspect_source};

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tinystories_mini")
}

fn write_file(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, content).unwrap();
}

#[test]
fn inspects_wrapper_directory_and_reports_quality() {
    let root = fixture_root();
    let layout = discover_source(&root).unwrap();
    assert_eq!(layout.files.len(), 2);
    assert!(layout.data_path.ends_with("TinyStories_all_data"));

    let before: Vec<_> = layout.files.iter().map(|path| hash_of(path)).collect();

    let report = inspect_source(&root).unwrap();
    assert_eq!(report.format_version, 1);
    assert_eq!(report.source.file_count, 2);
    assert_eq!(
        report
            .source
            .files
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>(),
        ["data00.json", "data01.json"]
    );
    assert_eq!(report.records.total, 7);
    assert_eq!(report.records.valid, 6);
    assert_eq!(report.records.malformed, 1);
    assert_eq!(report.records.empty_stories, 1);
    assert_eq!(report.records.malformed_examples.len(), 1);
    assert_eq!(report.records.malformed_examples[0].file, "data01.json");
    assert_eq!(report.records.malformed_examples[0].record_index, 3);
    assert!(
        report.records.malformed_examples[0]
            .reason
            .contains("story")
    );

    assert_eq!(report.schema.field_type_counts["story"]["string"], 6);
    assert_eq!(report.schema.field_type_counts["instruction"]["object"], 6);
    assert_eq!(report.schema.field_type_counts["summary"]["string"], 6);
    assert_eq!(report.schema.field_type_counts["source"]["string"], 6);
    assert_eq!(report.schema.field_presence_counts["story"], 6);
    assert_eq!(report.schema.field_presence_counts["instruction"], 6);
    assert_eq!(report.schema.field_presence_counts["summary"], 6);
    assert_eq!(report.schema.field_presence_counts["source"], 6);
    assert_eq!(report.schema.source_values["GPT-4"], 4);
    assert_eq!(report.schema.source_values["GPT-3.5"], 2);
    assert_eq!(report.schema.unknown_field_counts["extra"], 1);

    assert_eq!(report.duplicates.unique_stories, 5);
    assert_eq!(report.duplicates.duplicate_records, 1);
    assert_eq!(report.duplicates.duplicate_groups, 1);
    assert_eq!(report.duplicates.max_multiplicity, 2);
    assert_eq!(report.duplicates.examples.len(), 1);
    assert_eq!(report.duplicates.examples[0].file, "data00.json");
    assert_eq!(report.duplicates.examples[0].occurrences, 2);
    assert!(
        report.duplicates.examples[0]
            .preview
            .starts_with("Once upon a time")
    );

    assert_eq!(report.lengths.characters.min, 0);
    assert_eq!(report.lengths.characters.max, 77);
    assert_eq!(report.lengths.bytes.max, 77);
    assert_eq!(report.previews.len(), 3);
    assert_eq!(report.previews[0].file, "data00.json");
    assert_eq!(report.previews[0].record_index, 0);
    assert!(!report.previews[0].truncated);
    assert!(report.previews[0].text.contains("tiny fox"));

    assert!(!report.splits.detected);
    assert!(report.splits.official_splits.is_empty());
    assert!(report.splits.note.contains("No official"));
    assert!(report.identity.source_read_only);
    assert!(!report.identity.official_split_files_present);

    let files_total: u64 = report.source.files.iter().map(|f| f.bytes).sum();
    assert_eq!(report.source.total_bytes, files_total);
    let hash = &report.source.files[0].sha256;
    assert_eq!(hash.len(), 64);
    assert!(hash.bytes().all(|b| b.is_ascii_hexdigit()));

    let after: Vec<_> = layout.files.iter().map(|path| hash_of(path)).collect();
    assert_eq!(before, after, "inspection must not modify source files");

    let json = serde_json::to_value(&report).unwrap();
    assert_eq!(json["format_version"], 1);
    assert_eq!(json["records"]["total"], 7);
}

#[test]
fn inspects_single_json_array_file() {
    let temp = tempfile::tempdir().unwrap();
    let file = temp.path().join("stories.json");
    write_file(
        &file,
        r#"[{"story":"One story.","source":"synthetic"},{"story":"Two stories."}]"#,
    );
    let report = inspect_source(&file).unwrap();
    assert_eq!(
        report.source.kind,
        oxygpt_dataset::SourceKind::JsonArrayFile
    );
    assert_eq!(report.records.total, 2);
    assert_eq!(report.records.valid, 2);
    assert_eq!(report.schema.source_values["synthetic"], 1);
    assert_eq!(report.source.files[0].name, "stories.json");
}

#[test]
fn counts_malformed_records_without_aborting() {
    let temp = tempfile::tempdir().unwrap();
    let file = temp.path().join("stories.json");
    write_file(
        &file,
        r#"[null,5,{},{"story":5},{"story":"ok","source":5},{"story":"good"}]"#,
    );
    let report = inspect_source(&file).unwrap();
    assert_eq!(report.records.total, 6);
    assert_eq!(report.records.valid, 1);
    assert_eq!(report.records.malformed, 5);
    assert_eq!(report.records.malformed_examples.len(), 5);
}

fn hash_of(path: &Path) -> String {
    sha256_file(path).unwrap().1
}

#[test]
fn rejects_truncated_json_with_file_context() {
    let temp = tempfile::tempdir().unwrap();
    let file = temp.path().join("data00.json");
    write_file(&file, r#"[{"story":"cut off""#);
    let error = inspect_source(&file).unwrap_err();
    match error {
        DatasetError::InvalidJson { path, message } => {
            assert!(path.ends_with("data00.json"));
            assert!(message.contains("line"));
        }
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn rejects_non_array_and_trailing_json() {
    let temp = tempfile::tempdir().unwrap();
    let object_file = temp.path().join("object.json");
    write_file(&object_file, r#"{"story":"not an array"}"#);
    assert!(matches!(
        inspect_source(&object_file).unwrap_err(),
        DatasetError::InvalidJson { .. }
    ));

    let trailing_file = temp.path().join("trailing.json");
    write_file(&trailing_file, r#"[{"story":"ok"}] {"story":"extra"}"#);
    assert!(matches!(
        inspect_source(&trailing_file).unwrap_err(),
        DatasetError::InvalidJson { .. }
    ));
}

#[test]
fn rejects_unsupported_inputs_clearly() {
    let temp = tempfile::tempdir().unwrap();

    let text_file = temp.path().join("notes.txt");
    write_file(&text_file, "not json");
    match inspect_source(&text_file).unwrap_err() {
        DatasetError::Unsupported { reason, .. } => assert!(reason.contains("JSON")),
        other => panic!("unexpected error: {other}"),
    }

    let empty_dir = temp.path().join("empty");
    fs::create_dir_all(&empty_dir).unwrap();
    match inspect_source(&empty_dir).unwrap_err() {
        DatasetError::Unsupported { reason, .. } => assert!(reason.contains("no dataNN.json")),
        other => panic!("unexpected error: {other}"),
    }

    let ambiguous = temp.path().join("ambiguous");
    write_file(&ambiguous.join("a/data00.json"), "[]");
    write_file(&ambiguous.join("b/data00.json"), "[]");
    match inspect_source(&ambiguous).unwrap_err() {
        DatasetError::Unsupported { reason, .. } => assert!(reason.contains("ambiguous")),
        other => panic!("unexpected error: {other}"),
    }

    let collision = temp.path().join("collision");
    write_file(&collision.join("data1.json"), "[]");
    write_file(&collision.join("data01.json"), "[]");
    match inspect_source(&collision).unwrap_err() {
        DatasetError::Unsupported { reason, .. } => assert!(reason.contains("duplicate data file")),
        other => panic!("unexpected error: {other}"),
    }

    let missing = temp.path().join("missing");
    assert!(matches!(
        inspect_source(&missing).unwrap_err(),
        DatasetError::Io { .. }
    ));
}

#[test]
fn report_serializes_and_is_deterministic() {
    let root = fixture_root();
    let first = serde_json::to_value(inspect_source(&root).unwrap()).unwrap();
    let second = serde_json::to_value(inspect_source(&root).unwrap()).unwrap();
    assert_eq!(first, second);
    // Ensure the serialized report is ordinary JSON and key fields are present.
    let object = first.as_object().unwrap();
    for key in [
        "source",
        "identity",
        "records",
        "schema",
        "lengths",
        "duplicates",
        "splits",
        "previews",
    ] {
        assert!(object.contains_key(key), "missing {key}");
    }
}
