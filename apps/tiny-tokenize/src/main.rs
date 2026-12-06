//! Tokenizer training, encode/decode, measurement, and inspection CLI.

use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;

use anyhow::{Context, Result, anyhow, bail};
use clap::{Parser, Subcommand, ValueEnum};
use oxygpt_tokenizer::{
    EncodeOptions, LoadedTokenizer, MeasureOptions, TokenizerMetadata, TrainOptions,
    measure_source, sha256_file, train_from_jsonl,
};

#[derive(Debug, Parser)]
#[command(
    name = "tiny-tokenize",
    version,
    about = "Train, inspect, encode, decode, and measure the project byte-level BPE tokenizer"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum EncodeFormat {
    Json,
    Ids,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum DecodeFormat {
    Text,
    Json,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Train a byte-level BPE tokenizer from a normalized training-split JSONL file.
    Train {
        /// Normalized JSONL file containing one {"story": "..."} record per line.
        #[arg(long)]
        source: PathBuf,
        /// Output directory for tokenizer.json and metadata.json.
        #[arg(long, default_value = "data/tokenizer")]
        output: PathBuf,
        /// Target vocabulary size including special tokens (minimum 260).
        #[arg(long, default_value_t = oxygpt_tokenizer::DEFAULT_VOCAB_SIZE)]
        vocab_size: usize,
        /// Minimum pair frequency for a BPE merge.
        #[arg(long, default_value_t = oxygpt_tokenizer::DEFAULT_MIN_FREQUENCY)]
        min_frequency: u64,
        /// Replace existing tokenizer.json and metadata.json.
        #[arg(long)]
        force: bool,
        /// Show tokenizer training progress.
        #[arg(long)]
        progress: bool,
    },
    /// Encode text to token IDs.
    Encode {
        /// Path to tokenizer.json.
        #[arg(long)]
        tokenizer: PathBuf,
        /// Text to encode.
        #[arg(long, conflicts_with = "input")]
        text: Option<String>,
        /// UTF-8 text file to encode as one document.
        #[arg(long, conflicts_with = "text")]
        input: Option<PathBuf>,
        /// Insert the artifact's <bos> token ID before the encoded IDs.
        #[arg(long)]
        add_bos: bool,
        /// Append the artifact's <eos> token ID after the encoded IDs.
        #[arg(long)]
        add_eos: bool,
        /// Output format: JSON details or space-separated IDs.
        #[arg(long, value_enum, default_value_t = EncodeFormat::Json)]
        format: EncodeFormat,
    },
    /// Decode token IDs back to text.
    Decode {
        /// Path to tokenizer.json.
        #[arg(long)]
        tokenizer: PathBuf,
        /// Token IDs (space- or comma-separated).
        #[arg(long, num_args = 1.., value_delimiter = ',', conflicts_with = "input")]
        ids: Option<Vec<u32>>,
        /// File containing a JSON array of IDs or whitespace/comma-separated IDs.
        #[arg(long, conflicts_with = "ids")]
        input: Option<PathBuf>,
        /// Skip special tokens while decoding.
        #[arg(long)]
        skip_special_tokens: bool,
        /// Output format: exact decoded text or JSON.
        #[arg(long, value_enum, default_value_t = DecodeFormat::Text)]
        format: DecodeFormat,
    },
    /// Measure compression, unknown-token rate, round trips, and encode speed.
    Measure {
        /// Path to tokenizer.json.
        #[arg(long)]
        tokenizer: PathBuf,
        /// Normalized JSONL file containing one {"story": "..."} record per line.
        #[arg(long)]
        source: PathBuf,
        /// Optional path for the report JSON; stdout is used when omitted.
        #[arg(long)]
        output: Option<PathBuf>,
        /// Skip decode round-trip verification.
        #[arg(long)]
        skip_round_trip: bool,
    },
    /// Load tokenizer.json, report contract fields, and optionally verify metadata.
    Inspect {
        /// Path to tokenizer.json.
        #[arg(long)]
        tokenizer: PathBuf,
        /// Optional metadata.json to verify against tokenizer.json.
        #[arg(long)]
        metadata: Option<PathBuf>,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Train {
            source,
            output,
            vocab_size,
            min_frequency,
            force,
            progress,
        } => {
            let options = TrainOptions {
                vocab_size,
                min_frequency,
                force,
                show_progress: progress,
            };
            let metadata = train_from_jsonl(&source, &output, &options)?;
            write_pretty_json_stdout(&metadata)?;
        }
        Command::Encode {
            tokenizer,
            text,
            input,
            add_bos,
            add_eos,
            format,
        } => {
            let text = match (text, input) {
                (Some(text), None) => text,
                (None, Some(path)) => fs::read_to_string(&path)
                    .with_context(|| format!("reading text input {}", path.display()))?,
                (None, None) => bail!("either --text or --input is required"),
                (Some(_), Some(_)) => bail!("--text and --input are mutually exclusive"),
            };
            let loaded = LoadedTokenizer::from_file(&tokenizer)?;
            let encoded = loaded.encode(&text, EncodeOptions { add_bos, add_eos })?;
            match format {
                EncodeFormat::Json => {
                    let value = serde_json::json!({
                        "ids": encoded.ids,
                        "tokens": encoded.tokens,
                        "count": encoded.ids.len(),
                        "text_bytes": text.len(),
                    });
                    write_pretty_json_stdout(&value)?;
                }
                EncodeFormat::Ids => {
                    let line = encoded
                        .ids
                        .iter()
                        .map(u32::to_string)
                        .collect::<Vec<_>>()
                        .join(" ");
                    let mut stdout = io::stdout().lock();
                    stdout.write_all(line.as_bytes())?;
                    stdout.write_all(b"\n")?;
                }
            }
        }
        Command::Decode {
            tokenizer,
            ids,
            input,
            skip_special_tokens,
            format,
        } => {
            let ids = match (ids, input) {
                (Some(ids), None) => ids,
                (None, Some(path)) => {
                    let text = fs::read_to_string(&path)
                        .with_context(|| format!("reading ids input {}", path.display()))?;
                    parse_ids(&text)
                        .with_context(|| format!("parsing ids from {}", path.display()))?
                }
                (None, None) => bail!("either --ids or --input is required"),
                (Some(_), Some(_)) => bail!("--ids and --input are mutually exclusive"),
            };
            let loaded = LoadedTokenizer::from_file(&tokenizer)?;
            let text = loaded.decode(&ids, skip_special_tokens)?;
            match format {
                DecodeFormat::Text => {
                    let mut stdout = io::stdout().lock();
                    stdout.write_all(text.as_bytes())?;
                }
                DecodeFormat::Json => {
                    let value = serde_json::json!({
                        "text": text,
                        "token_count": ids.len(),
                        "skip_special_tokens": skip_special_tokens,
                    });
                    write_pretty_json_stdout(&value)?;
                }
            }
        }
        Command::Measure {
            tokenizer,
            source,
            output,
            skip_round_trip,
        } => {
            let options = MeasureOptions {
                check_round_trip: !skip_round_trip,
            };
            let report = measure_source(&tokenizer, &source, &options)?;
            let mut json = serde_json::to_vec_pretty(&report)?;
            json.push(b'\n');
            if let Some(path) = output {
                if let Some(parent) = path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent).with_context(|| {
                        format!("creating report directory {}", parent.display())
                    })?;
                }
                fs::write(&path, &json)
                    .with_context(|| format!("writing measurement report {}", path.display()))?;
            } else {
                io::stdout().write_all(&json)?;
            }
        }
        Command::Inspect {
            tokenizer,
            metadata,
        } => {
            let loaded = LoadedTokenizer::from_file(&tokenizer)?;
            let actual_sha256 = sha256_file(&tokenizer)?;
            let bytes = fs::metadata(&tokenizer)
                .with_context(|| format!("stat {}", tokenizer.display()))?
                .len();
            let mut report = serde_json::json!({
                "format_version": 1,
                "operation": "inspect",
                "tokenizer": {
                    "path": tokenizer.to_string_lossy(),
                    "bytes": bytes,
                    "sha256": actual_sha256,
                    "vocab_size": loaded.vocab_size(),
                    "unk_token_id": loaded.unk_token_id(),
                    "special_tokens": loaded.special_tokens(),
                },
            });
            if let Some(metadata_path) = metadata {
                let metadata_bytes = fs::read(&metadata_path)
                    .with_context(|| format!("reading metadata {}", metadata_path.display()))?;
                let parsed: TokenizerMetadata = serde_json::from_slice(&metadata_bytes)
                    .with_context(|| format!("parsing metadata {}", metadata_path.display()))?;
                let actual_vocabulary = loaded.vocabulary();
                verify_metadata(
                    &parsed,
                    &actual_sha256,
                    bytes,
                    loaded.vocab_size(),
                    loaded.special_tokens(),
                    &actual_vocabulary,
                )?;
                report["metadata"] = serde_json::json!({
                    "path": metadata_path.to_string_lossy(),
                    "verified": true,
                    "format_version": parsed.format_version,
                    "training_records": parsed.training.records,
                    "training_story_bytes": parsed.training.story_bytes,
                });
            }
            write_pretty_json_stdout(&report)?;
        }
    }
    Ok(())
}

fn verify_metadata(
    metadata: &TokenizerMetadata,
    actual_sha256: &str,
    actual_bytes: u64,
    actual_vocab_size: usize,
    actual_specials: &std::collections::BTreeMap<String, u32>,
    actual_vocabulary: &std::collections::BTreeMap<String, u32>,
) -> Result<()> {
    if metadata.tokenizer.sha256 != actual_sha256 {
        bail!(
            "metadata tokenizer SHA-256 {} does not match tokenizer.json {}",
            metadata.tokenizer.sha256,
            actual_sha256
        );
    }
    if metadata.tokenizer.bytes != actual_bytes {
        bail!(
            "metadata tokenizer size {} does not match tokenizer.json {}",
            metadata.tokenizer.bytes,
            actual_bytes
        );
    }
    if metadata.model.vocab_size_actual != actual_vocab_size {
        bail!(
            "metadata vocabulary size {} does not match tokenizer.json {}",
            metadata.model.vocab_size_actual,
            actual_vocab_size
        );
    }
    if &metadata.special_tokens != actual_specials {
        bail!("metadata special-token mapping does not match tokenizer.json");
    }
    if &metadata.vocabulary != actual_vocabulary {
        bail!("metadata vocabulary mapping does not match tokenizer.json");
    }
    Ok(())
}

fn parse_ids(text: &str) -> Result<Vec<u32>> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if trimmed.starts_with('[') {
        return serde_json::from_str::<Vec<u32>>(trimmed)
            .map_err(|error| anyhow!("invalid JSON id array: {error}"));
    }
    trimmed
        .split(|character: char| character.is_whitespace() || character == ',')
        .filter(|part| !part.is_empty())
        .map(|part| {
            part.parse::<u32>()
                .map_err(|error| anyhow!("invalid token id `{part}`: {error}"))
        })
        .collect()
}

fn write_pretty_json_stdout<T: serde::Serialize>(value: &T) -> Result<()> {
    let mut json = serde_json::to_vec_pretty(value)?;
    json.push(b'\n');
    io::stdout().write_all(&json)?;
    Ok(())
}
