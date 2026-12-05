//! Streaming normalization into story-level train/validation JSONL files.
//!
//! Raw source files are opened read-only. Normalized records contain only the
//! decoded `story` string, written as one JSON object per line. Malformed and
//! empty records are excluded with explicit counts and example reasons in the
//! normalization report, never silently dropped.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::discover::{discover_source, relative_file_name};
use crate::error::DatasetError;
use crate::inspect::{FileSummary, SourceReport};
use crate::stream::{HashingReader, HashingWriter, RecordOutcome, story_digest, stream_json_array};

/// Version of the machine-readable normalization report schema.
pub const NORMALIZE_REPORT_FORMAT_VERSION: u32 = 1;

/// Domain separation prefix for deterministic split hashing.
pub const SPLIT_DOMAIN: &[u8] = b"orvaxis-tinystories-split-v1\0";

const EXCLUSION_EXAMPLE_LIMIT: usize = 20;

/// Options for [`normalize_source`].
#[derive(Debug, Clone)]
pub struct NormalizeOptions {
    /// Fraction of distinct stories assigned to validation, strictly between 0 and 1.
    pub validation_fraction: f64,
    /// Seed mixed into the story-level split hash.
    pub seed: u64,
    /// Replace existing normalized outputs when true.
    pub force: bool,
}

impl Default for NormalizeOptions {
    fn default() -> Self {
        Self {
            validation_fraction: 0.01,
            seed: 42,
            force: false,
        }
    }
}

/// Report produced by a normalization run.
#[derive(Debug, Clone, Serialize)]
pub struct NormalizationReport {
    /// Report schema version.
    pub format_version: u32,
    /// Producer identifier.
    pub tool: &'static str,
    /// Operation name.
    pub operation: &'static str,
    /// Source identity, file hashes, and read-only notice.
    pub source: SourceReport,
    /// Split policy and resulting record counts.
    pub split: NormalizationSplitReport,
    /// Records not written to normalized output.
    pub exclusions: ExclusionReport,
    /// Exact duplicate tracking and cross-split guarantee.
    pub duplicates: NormalizationDuplicateReport,
    /// Output file metadata and hashes.
    pub outputs: NormalizationOutputs,
    /// Normalization format description.
    pub normalized_format: &'static str,
}

/// Split policy and counts.
#[derive(Debug, Clone, Serialize)]
pub struct NormalizationSplitReport {
    /// Human-readable policy name.
    pub policy: &'static str,
    /// Exact deterministic hash rule.
    pub hash_rule: &'static str,
    /// Seed used in the split hash.
    pub seed: u64,
    /// Configured validation fraction.
    pub validation_fraction: f64,
    /// Records written to train.jsonl.
    pub train_records: u64,
    /// Records written to validation.jsonl.
    pub validation_records: u64,
    /// Schema-valid, non-empty records assigned to a split.
    pub assigned_records: u64,
    /// Official splits were not present in this local source.
    pub official_split_available: bool,
}

/// Explicit exclusion accounting.
#[derive(Debug, Clone, Serialize)]
pub struct ExclusionReport {
    /// Records rejected by schema validation.
    pub malformed_records: u64,
    /// Valid records whose story was the empty string.
    pub empty_stories: u64,
    /// Total records excluded (malformed + empty).
    pub total_excluded: u64,
    /// Policy statement.
    pub policy: &'static str,
    /// Up to 20 representative excluded records with reasons.
    pub examples: Vec<ExclusionExample>,
}

/// One excluded-record example.
#[derive(Debug, Clone, Serialize)]
pub struct ExclusionExample {
    /// Source file name.
    pub file: String,
    /// Zero-based record index in the source file.
    pub record_index: u64,
    /// Exclusion reason.
    pub reason: String,
}

/// Duplicate accounting during normalization.
#[derive(Debug, Clone, Serialize)]
pub struct NormalizationDuplicateReport {
    /// Method description.
    pub method: &'static str,
    /// Distinct exact story strings among assigned records.
    pub unique_stories: u64,
    /// Assigned records beyond the first occurrence of a story.
    pub duplicate_records: u64,
    /// Distinct stories appearing more than once.
    pub duplicate_groups: u64,
    /// Largest multiplicity among assigned stories.
    pub max_multiplicity: u32,
    /// Duplicates observed on both sides of the split (must be zero).
    pub cross_split_duplicates: u64,
    /// Handling policy.
    pub policy: &'static str,
}

/// Normalized output metadata.
#[derive(Debug, Clone, Serialize)]
pub struct NormalizationOutputs {
    /// Training split file.
    pub train: NormalizedOutputFile,
    /// Validation split file.
    pub validation: NormalizedOutputFile,
}

/// One normalized output file.
#[derive(Debug, Clone, Serialize)]
pub struct NormalizedOutputFile {
    /// File name relative to the output directory.
    pub name: &'static str,
    /// Number of JSONL records.
    pub records: u64,
    /// File size in bytes.
    pub bytes: u64,
    /// Lowercase hex SHA-256 of the complete output file.
    pub sha256: String,
}

/// Streaming normalization entry point.
pub fn normalize_source(
    source: &Path,
    output_dir: &Path,
    options: &NormalizeOptions,
) -> Result<NormalizationReport, DatasetError> {
    validate_options(options)?;
    let layout = discover_source(source)?;
    ensure_output_outside_source(source, output_dir)?;

    fs::create_dir_all(output_dir).map_err(|e| DatasetError::Io {
        path: output_dir.to_path_buf(),
        source: e,
    })?;
    if !output_dir.is_dir() {
        return Err(DatasetError::Unsupported {
            path: output_dir.to_path_buf(),
            reason: "output path exists and is not a directory".to_string(),
        });
    }

    let final_train = output_dir.join("train.jsonl");
    let final_validation = output_dir.join("validation.jsonl");
    let final_report = output_dir.join("normalization-report.json");
    if !options.force {
        for path in [&final_train, &final_validation, &final_report] {
            if path.exists() {
                return Err(DatasetError::OutputExists { path: path.clone() });
            }
        }
    }

    let unique = format!(
        "{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    );
    let temp_train = output_dir.join(format!(".train.jsonl.tmp-{unique}"));
    let temp_validation = output_dir.join(format!(".validation.jsonl.tmp-{unique}"));
    let temp_report = output_dir.join(format!(".normalization-report.json.tmp-{unique}"));

    let result = normalize_inner(
        &layout,
        options,
        &temp_train,
        &temp_validation,
        &temp_report,
    );

    match result {
        Ok(report) => {
            if let Err(error) = publish_outputs(
                &temp_train,
                &final_train,
                &temp_validation,
                &final_validation,
                &temp_report,
                &final_report,
            ) {
                cleanup_temp(&[&temp_train, &temp_validation, &temp_report]);
                return Err(error);
            }
            Ok(report)
        }
        Err(error) => {
            cleanup_temp(&[&temp_train, &temp_validation, &temp_report]);
            Err(error)
        }
    }
}

fn validate_options(options: &NormalizeOptions) -> Result<(), DatasetError> {
    if !options.validation_fraction.is_finite()
        || !(options.validation_fraction > 0.0 && options.validation_fraction < 1.0)
    {
        return Err(DatasetError::InvalidArgument(
            "validation_fraction must be finite and strictly between 0 and 1".to_string(),
        ));
    }
    Ok(())
}

fn ensure_output_outside_source(source: &Path, output: &Path) -> Result<(), DatasetError> {
    let source_canonical = fs::canonicalize(source).map_err(|e| DatasetError::Io {
        path: source.to_path_buf(),
        source: e,
    })?;
    let output_canonical = canonicalize_candidate(output)?;
    if output_canonical.starts_with(&source_canonical) {
        return Err(DatasetError::OutputInsideSource {
            output: output.to_path_buf(),
            source_path: source.to_path_buf(),
        });
    }
    Ok(())
}

fn canonicalize_candidate(path: &Path) -> Result<PathBuf, DatasetError> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| DatasetError::Io {
                path: path.to_path_buf(),
                source: e,
            })?
            .join(path)
    };
    let mut missing = Vec::new();
    let mut current = absolute;
    while !current.exists() {
        let Some(name) = current.file_name() else {
            break;
        };
        missing.push(name.to_os_string());
        current.pop();
    }
    let mut canonical = fs::canonicalize(&current).map_err(|e| DatasetError::Io {
        path: current.clone(),
        source: e,
    })?;
    for part in missing.iter().rev() {
        canonical.push(part);
    }
    Ok(canonical)
}

fn normalize_inner(
    layout: &crate::discover::SourceLayout,
    options: &NormalizeOptions,
    temp_train: &Path,
    temp_validation: &Path,
    temp_report: &Path,
) -> Result<NormalizationReport, DatasetError> {
    let train_file = File::create(temp_train).map_err(|e| DatasetError::Output {
        path: temp_train.to_path_buf(),
        source: e,
    })?;
    let validation_file = File::create(temp_validation).map_err(|e| DatasetError::Output {
        path: temp_validation.to_path_buf(),
        source: e,
    })?;
    let mut train_writer = HashingWriter::new(BufWriter::new(train_file));
    let mut validation_writer = HashingWriter::new(BufWriter::new(validation_file));

    let file_names: Vec<String> = layout
        .files
        .iter()
        .map(|path| relative_file_name(path, &layout.data_path))
        .collect();
    let mut files = Vec::with_capacity(layout.files.len());
    let mut total_bytes = 0u64;

    let mut train_records = 0u64;
    let mut validation_records = 0u64;
    let mut malformed_records = 0u64;
    let mut empty_stories = 0u64;
    let mut exclusion_examples = Vec::new();
    let mut duplicates = NormalizeDuplicateTracker::default();

    for (path, file_name) in layout.files.iter().zip(&file_names) {
        let file = File::open(path).map_err(|e| DatasetError::Io {
            path: path.clone(),
            source: e,
        })?;
        let mut hashing = HashingReader::new(std::io::BufReader::new(file));
        let mut file_records = 0u64;
        let mut file_valid = 0u64;
        let mut file_malformed = 0u64;
        let mut file_empty = 0u64;

        stream_json_array(path, &mut hashing, |record_index, outcome| {
            file_records += 1;
            match outcome {
                RecordOutcome::Malformed(reason) => {
                    file_malformed += 1;
                    malformed_records += 1;
                    push_exclusion(&mut exclusion_examples, file_name, record_index, reason);
                }
                RecordOutcome::Valid(record) => {
                    file_valid += 1;
                    if record.story.is_empty() {
                        file_empty += 1;
                        empty_stories += 1;
                        push_exclusion(
                            &mut exclusion_examples,
                            file_name,
                            record_index,
                            "empty story string".to_string(),
                        );
                        return Ok(());
                    }
                    let is_validation =
                        assign_validation(options.seed, options.validation_fraction, &record.story);
                    let digest = story_digest(&record.story);
                    duplicates.observe(digest, is_validation);
                    if is_validation {
                        write_story_line(&mut validation_writer, &record.story, temp_validation)?;
                        validation_records += 1;
                    } else {
                        write_story_line(&mut train_writer, &record.story, temp_train)?;
                        train_records += 1;
                    }
                }
            }
            Ok(())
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

    let (train_bytes, train_sha256) = finish_output(train_writer, temp_train)?;
    let (validation_bytes, validation_sha256) = finish_output(validation_writer, temp_validation)?;

    let assigned_records = train_records + validation_records;
    let duplicate_report = duplicates.finish(assigned_records);
    let report = NormalizationReport {
        format_version: NORMALIZE_REPORT_FORMAT_VERSION,
        tool: "orvaxis-tiny-data",
        operation: "normalize",
        source: SourceReport {
            requested_path: layout.requested_path.to_string_lossy().to_string(),
            data_path: layout.data_path.to_string_lossy().to_string(),
            kind: layout.kind,
            file_count: layout.files.len(),
            total_bytes,
            files,
            sibling_archive: layout.sibling_archive.clone(),
            source_read_only: true,
        },
        split: NormalizationSplitReport {
            policy: "deterministic hash-based story-level holdout",
            hash_rule: "SHA-256(\"orvaxis-tinystories-split-v1\\0\" || seed_le_u64 || story_utf8); interpret the first 8 digest bytes as a little-endian unsigned 64-bit integer u; assign to validation iff (u / 2^64) < validation_fraction",
            seed: options.seed,
            validation_fraction: options.validation_fraction,
            train_records,
            validation_records,
            assigned_records,
            official_split_available: false,
        },
        exclusions: ExclusionReport {
            malformed_records,
            empty_stories,
            total_excluded: malformed_records + empty_stories,
            policy: "Malformed records and empty stories are excluded from normalized output; counts and representative reasons are recorded here. All other records are written unchanged without truncation.",
            examples: exclusion_examples,
        },
        duplicates: duplicate_report,
        outputs: NormalizationOutputs {
            train: NormalizedOutputFile {
                name: "train.jsonl",
                records: train_records,
                bytes: train_bytes,
                sha256: train_sha256,
            },
            validation: NormalizedOutputFile {
                name: "validation.jsonl",
                records: validation_records,
                bytes: validation_bytes,
                sha256: validation_sha256,
            },
        },
        normalized_format: "JSONL, one object {\"story\": \"...\"} per line; decoded story text is preserved exactly (no trimming or Unicode normalization).",
    };

    write_report_file(&report, temp_report)?;
    Ok(report)
}

fn write_story_line<W: Write>(
    writer: &mut W,
    story: &str,
    path: &Path,
) -> Result<(), DatasetError> {
    #[derive(Serialize)]
    struct Line<'a> {
        story: &'a str,
    }
    serde_json::to_writer(&mut *writer, &Line { story }).map_err(|e| DatasetError::Output {
        path: path.to_path_buf(),
        source: std::io::Error::other(e),
    })?;
    writer.write_all(b"\n").map_err(|e| DatasetError::Output {
        path: path.to_path_buf(),
        source: e,
    })
}

fn finish_output(
    writer: HashingWriter<BufWriter<File>>,
    path: &Path,
) -> Result<(u64, String), DatasetError> {
    let (bytes, digest, buffered) = writer.finish().map_err(|e| DatasetError::Output {
        path: path.to_path_buf(),
        source: e,
    })?;
    let file = buffered.into_inner().map_err(|e| DatasetError::Output {
        path: path.to_path_buf(),
        source: e.into_error(),
    })?;
    file.sync_all().map_err(|e| DatasetError::Output {
        path: path.to_path_buf(),
        source: e,
    })?;
    Ok((bytes, hex::encode(digest)))
}

fn write_report_file(report: &NormalizationReport, path: &Path) -> Result<(), DatasetError> {
    let file = File::create(path).map_err(|e| DatasetError::Output {
        path: path.to_path_buf(),
        source: e,
    })?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut writer, report).map_err(|e| DatasetError::Output {
        path: path.to_path_buf(),
        source: std::io::Error::other(e),
    })?;
    writer.write_all(b"\n").map_err(|e| DatasetError::Output {
        path: path.to_path_buf(),
        source: e,
    })?;
    writer.flush().map_err(|e| DatasetError::Output {
        path: path.to_path_buf(),
        source: e,
    })?;
    let file = writer.into_inner().map_err(|e| DatasetError::Output {
        path: path.to_path_buf(),
        source: e.into_error(),
    })?;
    file.sync_all().map_err(|e| DatasetError::Output {
        path: path.to_path_buf(),
        source: e,
    })?;
    Ok(())
}

fn publish_outputs(
    temp_train: &Path,
    final_train: &Path,
    temp_validation: &Path,
    final_validation: &Path,
    temp_report: &Path,
    final_report: &Path,
) -> Result<(), DatasetError> {
    for (temp, final_path) in [
        (temp_train, final_train),
        (temp_validation, final_validation),
        (temp_report, final_report),
    ] {
        fs::rename(temp, final_path).map_err(|e| DatasetError::Output {
            path: final_path.to_path_buf(),
            source: e,
        })?;
    }
    Ok(())
}

fn cleanup_temp(paths: &[&Path]) {
    for path in paths {
        let _ = fs::remove_file(path);
    }
}

/// Deterministic split bucket for a story.
///
/// The hash is domain-separated and seeded so changing the seed produces an
/// independent holdout while identical story text always hashes identically.
pub fn split_bucket(seed: u64, story: &str) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(SPLIT_DOMAIN);
    hasher.update(seed.to_le_bytes());
    hasher.update(story.as_bytes());
    let digest = hasher.finalize();
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&digest[..8]);
    u64::from_le_bytes(bytes)
}

/// Whether a story belongs to validation for the given seed and fraction.
pub fn assign_validation(seed: u64, validation_fraction: f64, story: &str) -> bool {
    let bucket = split_bucket(seed, story);
    let normalized = (bucket as f64) / 18_446_744_073_709_551_616.0;
    normalized < validation_fraction
}

fn push_exclusion(
    examples: &mut Vec<ExclusionExample>,
    file: &str,
    record_index: u64,
    reason: String,
) {
    if examples.len() < EXCLUSION_EXAMPLE_LIMIT {
        examples.push(ExclusionExample {
            file: file.to_string(),
            record_index,
            reason,
        });
    }
}

#[derive(Clone, Copy)]
struct DuplicateEntry {
    count: u32,
    is_validation: bool,
}

#[derive(Default)]
struct NormalizeDuplicateTracker {
    entries: HashMap<[u8; 32], DuplicateEntry>,
    duplicate_records: u64,
    duplicate_groups: u64,
    max_multiplicity: u32,
    cross_split_duplicates: u64,
}

impl NormalizeDuplicateTracker {
    fn observe(&mut self, digest: [u8; 32], is_validation: bool) {
        if let Some(entry) = self.entries.get_mut(&digest) {
            if entry.count == 1 {
                self.duplicate_groups += 1;
            }
            if entry.is_validation != is_validation {
                self.cross_split_duplicates += 1;
            }
            entry.count += 1;
            self.duplicate_records += 1;
            self.max_multiplicity = self.max_multiplicity.max(entry.count);
        } else {
            self.entries.insert(
                digest,
                DuplicateEntry {
                    count: 1,
                    is_validation,
                },
            );
            self.max_multiplicity = self.max_multiplicity.max(1);
        }
    }

    fn finish(self, assigned_records: u64) -> NormalizationDuplicateReport {
        let unique_stories = self.entries.len() as u64;
        debug_assert_eq!(unique_stories + self.duplicate_records, assigned_records);
        NormalizationDuplicateReport {
            method: "Exact equality of decoded story strings, grouped by SHA-256 digest",
            unique_stories,
            duplicate_records: self.duplicate_records,
            duplicate_groups: self.duplicate_groups,
            max_multiplicity: self.max_multiplicity,
            cross_split_duplicates: self.cross_split_duplicates,
            policy: "All schema-valid non-empty records are retained. Identical story strings hash identically from (seed, story) and therefore always land in the same split.",
        }
    }
}
