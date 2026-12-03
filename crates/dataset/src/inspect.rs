//! Streaming inspection of a local TinyStories dataset.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::discover::{ArchiveInfo, SourceKind, discover_source, relative_file_name};
use crate::error::DatasetError;
use crate::stream::{HashingReader, RecordOutcome, StoryRecord, stream_json_array};

/// Version of the machine-readable inspection report schema.
pub const REPORT_FORMAT_VERSION: u32 = 1;

/// Complete machine-readable dataset inspection report.
#[derive(Debug, Serialize)]
pub struct InspectionReport {
    /// Report schema version.
    pub format_version: u32,
    /// Producer identifier.
    pub tool: &'static str,
    /// Source location and per-file hashes.
    pub source: SourceReport,
    /// Dataset identity and split availability.
    pub identity: IdentityReport,
    /// Record counts including malformed and empty records.
    pub records: RecordCounts,
    /// Observed schema and field distributions.
    pub schema: SchemaReport,
    /// Story length statistics in characters, UTF-8 bytes, and words.
    pub lengths: LengthReport,
    /// Exact duplicate story statistics.
    pub duplicates: DuplicateReport,
    /// Split detection information.
    pub splits: SplitReport,
    /// Representative previews of valid records.
    pub previews: Vec<Preview>,
}

/// Source layout and file hashes.
#[derive(Debug, Clone, Serialize)]
pub struct SourceReport {
    /// Path as supplied by the user.
    pub requested_path: String,
    /// Resolved directory or file containing JSON data.
    pub data_path: String,
    /// Detected layout.
    pub kind: SourceKind,
    /// Number of input JSON files.
    pub file_count: usize,
    /// Total bytes across input JSON files.
    pub total_bytes: u64,
    /// Per-file summaries in processing order.
    pub files: Vec<FileSummary>,
    /// Sibling `.tar.gz` archive metadata, if observed.
    pub sibling_archive: Option<ArchiveInfo>,
    /// Source files were opened read-only and never modified.
    pub source_read_only: bool,
}

/// Per-file record counts and integrity metadata.
#[derive(Debug, Clone, Serialize)]
pub struct FileSummary {
    /// Path relative to the resolved data location.
    pub name: String,
    /// File size in bytes.
    pub bytes: u64,
    /// Lowercase hex SHA-256 of the complete file.
    pub sha256: String,
    /// Total JSON array elements.
    pub records: u64,
    /// Records with a valid string `story` and valid optional field types.
    pub valid_records: u64,
    /// Records rejected by schema validation or counted malformed.
    pub malformed_records: u64,
    /// Valid records whose story is the empty string.
    pub empty_story_records: u64,
}

/// Dataset identity and provenance notes.
#[derive(Debug, Clone, Serialize)]
pub struct IdentityReport {
    /// Dataset family name.
    pub dataset: &'static str,
    /// Upstream reference.
    pub upstream_reference: &'static str,
    /// Observed on-disk format description.
    pub observed_format: String,
    /// Whether the source contains separate official split files.
    pub official_split_files_present: bool,
    /// Upstream license note; local files contain no license text.
    pub license_note: &'static str,
    /// Source was opened read-only and never modified.
    pub source_read_only: bool,
}

/// Top-level record counts.
#[derive(Debug, Clone, Serialize)]
pub struct RecordCounts {
    /// Total JSON array elements inspected.
    pub total: u64,
    /// Records matching the story-object schema.
    pub valid: u64,
    /// Records rejected by schema validation.
    pub malformed: u64,
    /// Valid records with an empty `story` string.
    pub empty_stories: u64,
    /// Up to 20 malformed-record examples with reasons.
    pub malformed_examples: Vec<MalformedExample>,
}

/// A malformed record sample.
#[derive(Debug, Clone, Serialize)]
pub struct MalformedExample {
    /// File name relative to the data location.
    pub file: String,
    /// Zero-based record index within the file.
    pub record_index: u64,
    /// Validation failure reason.
    pub reason: String,
}

/// Observed schema counts over valid records.
#[derive(Debug, Clone, Serialize)]
pub struct SchemaReport {
    /// Required top-level field.
    pub required_fields: Vec<&'static str>,
    /// Recognized optional top-level fields.
    pub known_optional_fields: Vec<&'static str>,
    /// Counts of JSON types per known field over valid records.
    pub field_type_counts: BTreeMap<String, BTreeMap<String, u64>>,
    /// Counts of present values per known field over valid records.
    pub field_presence_counts: BTreeMap<String, u64>,
    /// Counts of unrecognized top-level fields over valid records.
    pub unknown_field_counts: BTreeMap<String, u64>,
    /// Distribution of string `source` values, when present.
    pub source_values: BTreeMap<String, u64>,
}

/// Length statistics for one measurement unit.
#[derive(Debug, Clone, Serialize)]
pub struct LengthStats {
    /// Minimum observed length.
    pub min: u64,
    /// Maximum observed length.
    pub max: u64,
    /// Arithmetic mean.
    pub mean: f64,
    /// Population standard deviation.
    pub stddev: f64,
    /// 50th percentile (nearest-rank).
    pub p50: u64,
    /// 90th percentile (nearest-rank).
    pub p90: u64,
    /// 95th percentile (nearest-rank).
    pub p95: u64,
    /// 99th percentile (nearest-rank).
    pub p99: u64,
    /// 99.9th percentile (nearest-rank).
    pub p999: u64,
    /// Sum over all measured records.
    pub total: u64,
}

/// Story length statistics over valid non-empty records (empty records included
/// in counts as length zero).
#[derive(Debug, Clone, Serialize)]
pub struct LengthReport {
    /// Measurement description.
    pub description: &'static str,
    /// Unicode scalar value count of decoded `story` text.
    pub characters: LengthStats,
    /// UTF-8 byte length of decoded `story` text.
    pub bytes: LengthStats,
    /// `split_whitespace()` word count of decoded `story` text.
    pub words: LengthStats,
}

/// Duplicate story statistics.
#[derive(Debug, Clone, Serialize)]
pub struct DuplicateReport {
    /// Method description.
    pub method: &'static str,
    /// Number of distinct exact story strings.
    pub unique_stories: u64,
    /// Number of records beyond the first occurrence of a story.
    pub duplicate_records: u64,
    /// Number of distinct story strings that occur more than once.
    pub duplicate_groups: u64,
    /// Largest occurrence count of any story string.
    pub max_multiplicity: u32,
    /// Representative duplicate groups (up to 10).
    pub examples: Vec<DuplicateExample>,
}

/// One duplicate group example.
#[derive(Debug, Clone, Serialize)]
pub struct DuplicateExample {
    /// File containing the first occurrence.
    pub file: String,
    /// Record index of the first occurrence.
    pub record_index: u64,
    /// Total observed occurrences of this exact story.
    pub occurrences: u32,
    /// Truncated preview of the duplicated story.
    pub preview: String,
}

/// Split detection summary.
#[derive(Debug, Clone, Serialize)]
pub struct SplitReport {
    /// Whether official separate split files were detected.
    pub detected: bool,
    /// Official split names detected (empty for this source).
    pub official_splits: Vec<String>,
    /// Explanation for the current source.
    pub note: String,
    /// Recommended deterministic holdout policy when no official split exists.
    pub recommended_holdout: &'static str,
}

/// Truncated preview of a valid record.
#[derive(Debug, Clone, Serialize)]
pub struct Preview {
    /// File name relative to the data location.
    pub file: String,
    /// Zero-based record index.
    pub record_index: u64,
    /// Full story character count.
    pub characters: u64,
    /// Whether the preview text was truncated.
    pub truncated: bool,
    /// Story text preview.
    pub text: String,
}

const PREVIEW_CHAR_LIMIT: usize = 400;
const PREVIEW_COUNT: usize = 3;
const MALFORMED_EXAMPLE_LIMIT: usize = 20;
const DUPLICATE_EXAMPLE_LIMIT: usize = 10;

/// Inspect a local dataset without modifying any source file.
pub fn inspect_source(source: &Path) -> Result<InspectionReport, DatasetError> {
    let layout = discover_source(source)?;
    let file_count = layout.files.len();
    let mut files = Vec::with_capacity(file_count);
    let mut total_bytes = 0u64;

    let mut total_records = 0u64;
    let mut valid_records = 0u64;
    let mut malformed_records = 0u64;
    let mut empty_stories = 0u64;
    let mut malformed_examples = Vec::new();
    let mut previews = Vec::new();

    let mut field_type_counts: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();
    let mut field_presence_counts: BTreeMap<String, u64> = BTreeMap::new();
    let mut unknown_field_counts: BTreeMap<String, u64> = BTreeMap::new();
    let mut source_values: BTreeMap<String, u64> = BTreeMap::new();
    for field in ["story", "instruction", "summary", "source"] {
        field_type_counts.insert(field.to_string(), BTreeMap::new());
        field_presence_counts.insert(field.to_string(), 0);
    }

    let mut char_lengths = LengthAccumulator::default();
    let mut byte_lengths = LengthAccumulator::default();
    let mut word_lengths = LengthAccumulator::default();
    let mut duplicates = DuplicateTracker::default();
    let file_names: Vec<String> = layout
        .files
        .iter()
        .map(|path| relative_file_name(path, &layout.data_path))
        .collect();

    for (file_idx, (path, file_name)) in layout.files.iter().zip(&file_names).enumerate() {
        let file = File::open(path).map_err(|e| DatasetError::Io {
            path: path.clone(),
            source: e,
        })?;
        let reader = BufReader::new(file);
        let mut hashing = HashingReader::new(reader);

        let mut file_records = 0u64;
        let mut file_valid = 0u64;
        let mut file_malformed = 0u64;
        let mut file_empty = 0u64;

        stream_json_array(path, &mut hashing, |record_index, outcome| {
            file_records += 1;
            total_records += 1;
            match outcome {
                RecordOutcome::Malformed(reason) => {
                    file_malformed += 1;
                    malformed_records += 1;
                    if malformed_examples.len() < MALFORMED_EXAMPLE_LIMIT {
                        malformed_examples.push(MalformedExample {
                            file: file_name.clone(),
                            record_index,
                            reason,
                        });
                    }
                }
                RecordOutcome::Valid(record) => {
                    file_valid += 1;
                    valid_records += 1;
                    let story_empty = record.story.is_empty();
                    if story_empty {
                        file_empty += 1;
                        empty_stories += 1;
                    }
                    observe_schema(
                        &record,
                        &mut field_type_counts,
                        &mut field_presence_counts,
                        &mut unknown_field_counts,
                        &mut source_values,
                    );
                    let chars = record.story.chars().count() as u64;
                    let bytes = record.story.len() as u64;
                    let words = record.story.split_whitespace().count() as u64;
                    char_lengths.push(chars);
                    byte_lengths.push(bytes);
                    word_lengths.push(words);

                    let digest = crate::stream::story_digest(&record.story);
                    duplicates.observe(digest, file_idx as u32, record_index, &record.story);

                    if !story_empty && previews.len() < PREVIEW_COUNT {
                        previews.push(make_preview(file_name, record_index, &record.story));
                    }
                }
            }
            Ok(())
        })
        .map_err(|e| match e {
            DatasetError::InvalidJson { message, .. } => DatasetError::InvalidJson {
                path: path.clone(),
                message,
            },
            other => other,
        })?;

        let (file_bytes, digest, _inner) = hashing.finish().map_err(|e| DatasetError::Io {
            path: path.clone(),
            source: e,
        })?;
        total_bytes += file_bytes;
        files.push(FileSummary {
            name: file_name.clone(),
            bytes: file_bytes,
            sha256: hex::encode(digest),
            records: file_records,
            valid_records: file_valid,
            malformed_records: file_malformed,
            empty_story_records: file_empty,
        });
    }

    let official_split_files_present = false;
    let observed_format = match layout.kind {
        SourceKind::TinyStoriesAllDataDirectory => format!(
            "TinyStories_all_data JSON arrays ({} files, fields: story, instruction, summary, source)",
            layout.files.len()
        ),
        SourceKind::JsonArrayFile => {
            "JSON array of story objects (fields: story and optional instruction, summary, source)"
                .to_string()
        }
    };

    let duplicate_report = duplicates.finish(&file_names);

    Ok(InspectionReport {
        format_version: REPORT_FORMAT_VERSION,
        tool: "orvaxis-tiny-data",
        source: SourceReport {
            requested_path: layout.requested_path.to_string_lossy().to_string(),
            data_path: layout.data_path.to_string_lossy().to_string(),
            kind: layout.kind,
            file_count,
            total_bytes,
            files,
            sibling_archive: layout.sibling_archive,
            source_read_only: true,
        },
        identity: IdentityReport {
            dataset: "TinyStories",
            upstream_reference: "https://huggingface.co/datasets/roneneldan/TinyStories (arXiv:2305.07759)",
            observed_format,
            official_split_files_present,
            license_note: "No license file is embedded in the local dataset files. The upstream TinyStories dataset card reports CDLA-Sharing-1.0; verify upstream terms before redistribution.",
            source_read_only: true,
        },
        records: RecordCounts {
            total: total_records,
            valid: valid_records,
            malformed: malformed_records,
            empty_stories,
            malformed_examples,
        },
        schema: SchemaReport {
            required_fields: vec!["story"],
            known_optional_fields: vec!["instruction", "summary", "source"],
            field_type_counts,
            field_presence_counts,
            unknown_field_counts,
            source_values,
        },
        lengths: LengthReport {
            description: "Lengths of decoded `story` text over valid records; percentiles use the nearest-rank method.",
            characters: char_lengths.finish(),
            bytes: byte_lengths.finish(),
            words: word_lengths.finish(),
        },
        duplicates: duplicate_report,
        splits: SplitReport {
            detected: official_split_files_present,
            official_splits: Vec::new(),
            note: "No official train/validation split files are present in this local source. All inspected records belong to one unsplit collection.".to_string(),
            recommended_holdout: "Use `tiny-data normalize` with a deterministic hash-based story-level holdout before fitting the tokenizer. Exact duplicate stories hash identically and therefore stay in the same split.",
        },
        previews,
    })
}

fn observe_schema(
    record: &StoryRecord,
    field_type_counts: &mut BTreeMap<String, BTreeMap<String, u64>>,
    field_presence_counts: &mut BTreeMap<String, u64>,
    unknown_field_counts: &mut BTreeMap<String, u64>,
    source_values: &mut BTreeMap<String, u64>,
) {
    increment_type(field_type_counts, "story", "string");
    *field_presence_counts
        .entry("story".to_string())
        .or_insert(0) += 1;

    if let Some(source) = &record.source {
        increment_type(field_type_counts, "source", "string");
        *field_presence_counts
            .entry("source".to_string())
            .or_insert(0) += 1;
        *source_values.entry(source.clone()).or_insert(0) += 1;
    }
    if record.has_summary {
        increment_type(field_type_counts, "summary", "string");
        *field_presence_counts
            .entry("summary".to_string())
            .or_insert(0) += 1;
    }
    if record.has_instruction {
        increment_type(field_type_counts, "instruction", "object");
        *field_presence_counts
            .entry("instruction".to_string())
            .or_insert(0) += 1;
    }
    for field in &record.unknown_fields {
        *unknown_field_counts.entry(field.clone()).or_insert(0) += 1;
    }
}

fn increment_type(
    counts: &mut BTreeMap<String, BTreeMap<String, u64>>,
    field: &str,
    value_type: &str,
) {
    *counts
        .entry(field.to_string())
        .or_default()
        .entry(value_type.to_string())
        .or_insert(0) += 1;
}

fn make_preview(file: &str, record_index: u64, story: &str) -> Preview {
    let characters = story.chars().count() as u64;
    let truncated = story.chars().count() > PREVIEW_CHAR_LIMIT;
    let text: String = story.chars().take(PREVIEW_CHAR_LIMIT).collect();
    Preview {
        file: file.to_string(),
        record_index,
        characters,
        truncated,
        text,
    }
}

#[derive(Default)]
struct LengthAccumulator {
    values: Vec<u64>,
    total: u64,
}

impl LengthAccumulator {
    fn push(&mut self, value: u64) {
        self.values.push(value);
        self.total += value;
    }

    fn finish(mut self) -> LengthStats {
        self.values.sort_unstable();
        if self.values.is_empty() {
            return LengthStats {
                min: 0,
                max: 0,
                mean: 0.0,
                stddev: 0.0,
                p50: 0,
                p90: 0,
                p95: 0,
                p99: 0,
                p999: 0,
                total: 0,
            };
        }
        let n = self.values.len();
        let min = self.values[0];
        let max = self.values[n - 1];
        let mean = self.total as f64 / n as f64;
        let variance = self
            .values
            .iter()
            .map(|&v| {
                let delta = v as f64 - mean;
                delta * delta
            })
            .sum::<f64>()
            / n as f64;
        LengthStats {
            min,
            max,
            mean,
            stddev: variance.sqrt(),
            p50: percentile(&self.values, 0.50),
            p90: percentile(&self.values, 0.90),
            p95: percentile(&self.values, 0.95),
            p99: percentile(&self.values, 0.99),
            p999: percentile(&self.values, 0.999),
            total: self.total,
        }
    }
}

fn percentile(sorted: &[u64], fraction: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let rank = (fraction * sorted.len() as f64).ceil() as usize;
    let index = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[index]
}

#[derive(Clone)]
struct DuplicateEntry {
    count: u32,
    file_idx: u32,
    record_index: u64,
}

struct PendingDuplicateExample {
    digest: [u8; 32],
    file_idx: u32,
    record_index: u64,
    preview: String,
}

#[derive(Default)]
struct DuplicateTracker {
    entries: HashMap<[u8; 32], DuplicateEntry>,
    duplicate_records: u64,
    duplicate_groups: u64,
    max_multiplicity: u32,
    examples: Vec<PendingDuplicateExample>,
}

impl DuplicateTracker {
    fn observe(&mut self, digest: [u8; 32], file_idx: u32, record_index: u64, story: &str) {
        if let Some(entry) = self.entries.get_mut(&digest) {
            if entry.count == 1 {
                self.duplicate_groups += 1;
                if self.examples.len() < DUPLICATE_EXAMPLE_LIMIT {
                    self.examples.push(PendingDuplicateExample {
                        digest,
                        file_idx: entry.file_idx,
                        record_index: entry.record_index,
                        preview: make_preview_text(story),
                    });
                }
            }
            entry.count += 1;
            self.duplicate_records += 1;
            self.max_multiplicity = self.max_multiplicity.max(entry.count);
        } else {
            self.entries.insert(
                digest,
                DuplicateEntry {
                    count: 1,
                    file_idx,
                    record_index,
                },
            );
            self.max_multiplicity = self.max_multiplicity.max(1);
        }
    }

    fn finish(self, file_names: &[String]) -> DuplicateReport {
        let examples = self
            .examples
            .into_iter()
            .map(|example| {
                let occurrences = self
                    .entries
                    .get(&example.digest)
                    .map(|entry| entry.count)
                    .unwrap_or(2);
                let file = file_names
                    .get(example.file_idx as usize)
                    .cloned()
                    .unwrap_or_default();
                DuplicateExample {
                    file,
                    record_index: example.record_index,
                    occurrences,
                    preview: example.preview,
                }
            })
            .collect();
        DuplicateReport {
            method: "Exact equality of decoded story strings, grouped by SHA-256 digest",
            unique_stories: self.entries.len() as u64,
            duplicate_records: self.duplicate_records,
            duplicate_groups: self.duplicate_groups,
            max_multiplicity: self.max_multiplicity,
            examples,
        }
    }
}

fn make_preview_text(story: &str) -> String {
    story.chars().take(PREVIEW_CHAR_LIMIT).collect()
}

/// Hash a file directly; useful for tests and provenance checks.
pub fn sha256_file(path: &Path) -> Result<(u64, String), DatasetError> {
    let file = File::open(path).map_err(|e| DatasetError::Io {
        path: path.to_path_buf(),
        source: e,
    })?;
    let reader = HashingReader::new(file);
    let (bytes, digest, _inner) = reader.finish().map_err(|e| DatasetError::Io {
        path: path.to_path_buf(),
        source: e,
    })?;
    Ok((bytes, hex::encode(digest)))
}

/// Hex SHA-256 of a serialized report's canonical JSON representation, useful
/// for deterministic report checks.
pub fn sha256_bytes(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}
