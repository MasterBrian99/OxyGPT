//! Compression, unknown-token, round-trip, and speed measurement on normalized JSONL.

use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::TokenizerError;
use crate::jsonl::parse_story_line;
use crate::metadata::sha256_hex;
use crate::tokenizer::LoadedTokenizer;

/// Version of the measurement report schema.
pub const MEASUREMENT_FORMAT_VERSION: u32 = 1;

const MISMATCH_EXAMPLE_LIMIT: usize = 5;

/// Options for [`measure_source`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeasureOptions {
    /// Decode every encoded story and check exact round-trip equality.
    pub check_round_trip: bool,
}

impl Default for MeasureOptions {
    fn default() -> Self {
        Self {
            check_round_trip: true,
        }
    }
}

/// Machine-readable tokenizer measurement report.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MeasurementReport {
    /// Report schema version.
    pub format_version: u32,
    /// Producer identifier.
    pub tool: String,
    /// Operation name.
    pub operation: String,
    /// Measured tokenizer identity.
    pub tokenizer: MeasuredTokenizer,
    /// Measured corpus identity.
    pub corpus: MeasuredCorpus,
    /// Compression and throughput metrics.
    pub metrics: MeasurementMetrics,
}

/// Tokenizer identity in a measurement report.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MeasuredTokenizer {
    /// Tokenizer file path as supplied.
    pub path: String,
    /// Tokenizer file size in bytes.
    pub bytes: u64,
    /// Lowercase hex SHA-256 of tokenizer.json.
    pub sha256: String,
    /// Vocabulary size including special tokens.
    pub vocab_size: usize,
    /// Actual unknown token ID.
    pub unk_token_id: u32,
    /// Special-token mapping read from the artifact.
    pub special_tokens: std::collections::BTreeMap<String, u32>,
}

/// Corpus identity in a measurement report.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MeasuredCorpus {
    /// Source JSONL path as supplied.
    pub path: String,
    /// Raw source bytes read.
    pub bytes: u64,
    /// Lowercase hex SHA-256 of the complete source file.
    pub sha256: String,
    /// Number of stories encoded.
    pub records: u64,
}

/// Measured tokenizer metrics.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MeasurementMetrics {
    /// Total UTF-8 bytes of story text (excluding JSON framing).
    pub story_bytes: u64,
    /// Total Unicode scalar values of story text.
    pub story_characters: u64,
    /// Total encoded tokens.
    pub token_count: u64,
    /// Encoded tokens equal to the artifact's `<unk>` ID.
    pub unknown_tokens: u64,
    /// Unknown tokens divided by total tokens (0.0 for an empty token count).
    pub unknown_token_rate: f64,
    /// Total tokens divided by total story UTF-8 bytes.
    pub tokens_per_byte: f64,
    /// Total story UTF-8 bytes divided by total tokens.
    pub bytes_per_token: f64,
    /// Average tokens per story.
    pub tokens_per_story: f64,
    /// Whether round-trip decoding was checked.
    pub round_trip_checked: bool,
    /// Stories whose decoded text differed from the source story.
    pub round_trip_mismatches: u64,
    /// Up to five representative round-trip mismatches.
    pub round_trip_mismatch_examples: Vec<RoundTripMismatch>,
    /// Wall time spent inside encode calls.
    pub encoding_seconds: f64,
    /// Tokens encoded per second during encode calls.
    pub tokens_per_second: f64,
    /// Story UTF-8 bytes encoded per second during encode calls.
    pub bytes_per_second: f64,
    /// Stories encoded per second during encode calls.
    pub stories_per_second: f64,
}

/// One representative round-trip mismatch.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RoundTripMismatch {
    /// Zero-based story index.
    pub record_index: u64,
    /// Prefix of the source story (at most 40 characters).
    pub source_preview: String,
    /// Prefix of the decoded text (at most 40 characters).
    pub decoded_preview: String,
}

/// Measure a tokenizer over a normalized story JSONL file.
pub fn measure_source(
    tokenizer_path: &Path,
    source: &Path,
    options: &MeasureOptions,
) -> Result<MeasurementReport, TokenizerError> {
    let tokenizer_bytes = fs::read(tokenizer_path).map_err(|error| TokenizerError::Io {
        path: tokenizer_path.to_path_buf(),
        source: error,
    })?;
    let tokenizer = LoadedTokenizer::from_file(tokenizer_path)?;

    let reader = File::open(source).map_err(|error| TokenizerError::Io {
        path: source.to_path_buf(),
        source: error,
    })?;
    let mut reader = BufReader::new(reader);
    let mut line = Vec::new();
    let mut hasher = Sha256::new();
    let mut source_bytes = 0u64;
    let mut records = 0u64;
    let mut story_bytes = 0u64;
    let mut story_characters = 0u64;
    let mut token_count = 0u64;
    let mut unknown_tokens = 0u64;
    let mut round_trip_mismatches = 0u64;
    let mut mismatch_examples = Vec::new();
    let mut encoding_seconds = 0.0f64;
    let mut line_number = 0u64;

    loop {
        line.clear();
        let read = reader
            .read_until(b'\n', &mut line)
            .map_err(|error| TokenizerError::Io {
                path: source.to_path_buf(),
                source: error,
            })?;
        if read == 0 {
            break;
        }
        line_number += 1;
        source_bytes += read as u64;
        hasher.update(&line);
        let story = parse_story_line(source, line_number, &line)?;

        let started = Instant::now();
        let encoded = tokenizer.encode_ids(&story)?;
        encoding_seconds += started.elapsed().as_secs_f64();

        token_count += encoded.len() as u64;
        unknown_tokens += encoded
            .iter()
            .filter(|&&id| id == tokenizer.unk_token_id())
            .count() as u64;
        story_bytes += story.len() as u64;
        story_characters += story.chars().count() as u64;

        if options.check_round_trip {
            let decoded = tokenizer.decode(&encoded, false)?;
            if decoded != story {
                round_trip_mismatches += 1;
                if mismatch_examples.len() < MISMATCH_EXAMPLE_LIMIT {
                    mismatch_examples.push(RoundTripMismatch {
                        record_index: records,
                        source_preview: preview(&story),
                        decoded_preview: preview(&decoded),
                    });
                }
            }
        }
        records += 1;
    }

    if records == 0 {
        return Err(TokenizerError::EmptyCorpus {
            path: source.to_path_buf(),
        });
    }

    let ratio = |numerator: u64, denominator: u64| -> f64 {
        if denominator == 0 {
            0.0
        } else {
            numerator as f64 / denominator as f64
        }
    };
    let rate = |count: u64| -> f64 {
        if encoding_seconds > 0.0 {
            count as f64 / encoding_seconds
        } else {
            0.0
        }
    };

    Ok(MeasurementReport {
        format_version: MEASUREMENT_FORMAT_VERSION,
        tool: "orvaxis-tiny-tokenize".to_string(),
        operation: "measure".to_string(),
        tokenizer: MeasuredTokenizer {
            path: tokenizer_path.to_string_lossy().to_string(),
            bytes: tokenizer_bytes.len() as u64,
            sha256: sha256_hex(&tokenizer_bytes),
            vocab_size: tokenizer.vocab_size(),
            unk_token_id: tokenizer.unk_token_id(),
            special_tokens: tokenizer.special_tokens().clone(),
        },
        corpus: MeasuredCorpus {
            path: source.to_string_lossy().to_string(),
            bytes: source_bytes,
            sha256: hex::encode(hasher.finalize()),
            records,
        },
        metrics: MeasurementMetrics {
            story_bytes,
            story_characters,
            token_count,
            unknown_tokens,
            unknown_token_rate: ratio(unknown_tokens, token_count),
            tokens_per_byte: ratio(token_count, story_bytes),
            bytes_per_token: ratio(story_bytes, token_count),
            tokens_per_story: ratio(token_count, records),
            round_trip_checked: options.check_round_trip,
            round_trip_mismatches,
            round_trip_mismatch_examples: mismatch_examples,
            encoding_seconds,
            tokens_per_second: rate(token_count),
            bytes_per_second: rate(story_bytes),
            stories_per_second: rate(records),
        },
    })
}

fn preview(text: &str) -> String {
    text.chars().take(40).collect()
}
