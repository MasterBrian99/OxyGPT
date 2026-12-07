//! Dataset inspection, normalization, token-shard preparation, and validation CLI.

use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use oxygpt_dataset::{NormalizeOptions, inspect_source, normalize_source};
use oxygpt_shards::{
    DEFAULT_SHARD_TARGET_TOKENS, OpenOptions, ShardOptions, ShardSet, Split, TrainingSampler,
    verify_processed_directory, write_shards,
};

#[derive(Debug, Parser)]
#[command(
    name = "tiny-data",
    version,
    about = "Inspect, normalize, prepare, and verify the local TinyStories token data"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum SplitArg {
    Train,
    Validation,
}

impl From<SplitArg> for Split {
    fn from(value: SplitArg) -> Self {
        match value {
            SplitArg::Train => Split::Train,
            SplitArg::Validation => Split::Validation,
        }
    }
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Stream the dataset and emit a machine-readable inspection report.
    Inspect {
        /// Local dataset directory (containing dataNN.json or TinyStories_all_data) or JSON array file.
        #[arg(long)]
        source: PathBuf,
        /// Optional path for the report JSON; stdout is used when omitted.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Stream normalized story JSONL train/validation files with a deterministic story-level holdout.
    Normalize {
        /// Local dataset directory or JSON array file.
        #[arg(long)]
        source: PathBuf,
        /// Output directory for train.jsonl, validation.jsonl, and normalization-report.json.
        #[arg(long)]
        output: PathBuf,
        /// Fraction of distinct stories assigned to validation, strictly between 0 and 1.
        #[arg(long, default_value_t = 0.01)]
        validation_fraction: f64,
        /// Seed mixed into the deterministic story-level split hash.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Replace existing normalized output files.
        #[arg(long)]
        force: bool,
    },
    /// Encode normalized train and validation JSONL into uint16 token shards and a manifest.
    Shard {
        /// Path to the trained tokenizer.json.
        #[arg(long)]
        tokenizer: PathBuf,
        /// Normalized training-split JSONL containing one {"story": "..."} per line.
        #[arg(long)]
        train_source: PathBuf,
        /// Normalized validation-split JSONL containing one {"story": "..."} per line.
        #[arg(long)]
        validation_source: PathBuf,
        /// Output directory for train-NNNN.bin, validation-NNNN.bin, and manifest.json.
        #[arg(long, default_value = "data/processed")]
        output: PathBuf,
        /// Target maximum token count per shard; new shards start at story boundaries.
        #[arg(long, default_value_t = DEFAULT_SHARD_TARGET_TOKENS)]
        shard_tokens: u64,
        /// Insert the artifact's <bos> token before every story.
        #[arg(long)]
        add_bos: bool,
        /// Replace existing shard and manifest outputs.
        #[arg(long)]
        force: bool,
    },
    /// Validate a processed manifest, shard sizes, checksums, and token ID ranges.
    Verify {
        /// Processed artifact directory containing manifest.json and shard files.
        #[arg(long)]
        processed: PathBuf,
    },
    /// Benchmark memory-mapped batch loading on a processed artifact directory.
    BenchLoad {
        /// Processed artifact directory containing manifest.json and shard files.
        #[arg(long)]
        processed: PathBuf,
        /// Split to sample from.
        #[arg(long, value_enum, default_value_t = SplitArg::Train)]
        split: SplitArg,
        /// Context length T; each loaded window reads T+1 tokens.
        #[arg(long, default_value_t = 256)]
        context_length: usize,
        /// Batch size B.
        #[arg(long, default_value_t = 32)]
        batch_size: usize,
        /// Number of seeded batches to load.
        #[arg(long, default_value_t = 100)]
        batches: usize,
        /// Seed for deterministic training-window sampling.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Skip opening checksum and token-range verification.
        #[arg(long)]
        skip_integrity: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Inspect { source, output } => {
            let report = inspect_source(&source)?;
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
                    .with_context(|| format!("writing inspection report {}", path.display()))?;
            } else {
                io::stdout().write_all(&json)?;
            }
        }
        Command::Normalize {
            source,
            output,
            validation_fraction,
            seed,
            force,
        } => {
            let options = NormalizeOptions {
                validation_fraction,
                seed,
                force,
            };
            let report = normalize_source(&source, &output, &options)?;
            let mut json = serde_json::to_vec_pretty(&report)?;
            json.push(b'\n');
            io::stdout().write_all(&json)?;
        }
        Command::Shard {
            tokenizer,
            train_source,
            validation_source,
            output,
            shard_tokens,
            add_bos,
            force,
        } => {
            let options = ShardOptions {
                shard_target_tokens: shard_tokens,
                insert_bos: add_bos,
                force,
            };
            let manifest = write_shards(
                &tokenizer,
                &train_source,
                &validation_source,
                &output,
                &options,
            )?;
            let mut json = serde_json::to_vec_pretty(&manifest)?;
            json.push(b'\n');
            io::stdout().write_all(&json)?;
        }
        Command::Verify { processed } => {
            let manifest = verify_processed_directory(&processed, true)?;
            let report = serde_json::json!({
                "format_version": 1,
                "tool": "orvaxis-tiny-data",
                "operation": "verify",
                "processed": processed.to_string_lossy(),
                "checksums_verified": true,
                "token_ranges_verified": true,
                "manifest": manifest,
            });
            let mut json = serde_json::to_vec_pretty(&report)?;
            json.push(b'\n');
            io::stdout().write_all(&json)?;
        }
        Command::BenchLoad {
            processed,
            split,
            context_length,
            batch_size,
            batches,
            seed,
            skip_integrity,
        } => {
            if batches == 0 {
                anyhow::bail!("--batches must be at least 1");
            }
            if batch_size == 0 {
                anyhow::bail!("--batch-size must be at least 1");
            }
            if context_length == 0 {
                anyhow::bail!("--context-length must be at least 1");
            }
            let split: Split = split.into();
            let open_started = Instant::now();
            let set = ShardSet::open_with_options(
                &processed,
                OpenOptions {
                    verify_integrity: !skip_integrity,
                },
            )?;
            let open_seconds = open_started.elapsed().as_secs_f64();
            let reader = set.split(split);
            let mut sampler = TrainingSampler::new(&reader, context_length, seed)?;
            let fixed_evaluation_window_count = reader.fixed_windows(context_length)?.count();
            let load_started = Instant::now();
            for _ in 0..batches {
                let batch = sampler.next_batch(&reader, batch_size)?;
                std::hint::black_box(batch);
            }
            let loading_seconds = load_started.elapsed().as_secs_f64();
            let input_tokens_loaded = batches
                .checked_mul(batch_size)
                .and_then(|value| value.checked_mul(context_length))
                .ok_or_else(|| anyhow::anyhow!("input token count overflows usize"))?
                as u64;
            let report = serde_json::json!({
                "format_version": 1,
                "tool": "orvaxis-tiny-data",
                "operation": "bench-load",
                "processed": processed.to_string_lossy(),
                "split": split.as_str(),
                "context_length": context_length,
                "batch_size": batch_size,
                "batches": batches,
                "seed": seed,
                "integrity_verified": !skip_integrity,
                "open_seconds": open_seconds,
                "loading_seconds": loading_seconds,
                "input_tokens_loaded": input_tokens_loaded,
                "tokens_per_second": input_tokens_loaded as f64 / loading_seconds.max(f64::MIN_POSITIVE),
                "batches_per_second": batches as f64 / loading_seconds.max(f64::MIN_POSITIVE),
                "fixed_evaluation_window_count": fixed_evaluation_window_count,
            });
            let mut json = serde_json::to_vec_pretty(&report)?;
            json.push(b'\n');
            io::stdout().write_all(&json)?;
        }
    }
    Ok(())
}
