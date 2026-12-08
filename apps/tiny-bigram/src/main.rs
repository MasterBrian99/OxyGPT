//! Thin CLI for bigram training, generation, and checkpoint inspection.

use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use oxygpt_bigram::{
    BigramModel, EvalOptions, GenerateOptions, TrainOptions, evaluate_fixed_windows, generate,
    load_checkpoint_with_info, save_checkpoint, train_on_reader,
};
use oxygpt_shards::{ShardSet, Split};
use oxygpt_tokenizer::LoadedTokenizer;

#[derive(Debug, Parser)]
#[command(
    name = "tiny-bigram",
    version,
    about = "Train, generate from, and inspect the Phase 4 bigram language model"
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
    /// Train a bigram model from validated token shards and save a checkpoint.
    Train(TrainArgs),
    /// Load a checkpoint and generate greedy or seeded token sequences.
    Generate(GenerateArgs),
    /// Validate a checkpoint and report its metadata and checksum.
    Inspect(InspectArgs),
}

#[derive(Debug, Args)]
struct TrainArgs {
    /// Processed shard directory containing manifest.json and shard files.
    #[arg(long)]
    processed: PathBuf,
    /// Split to train on.
    #[arg(long, value_enum, default_value_t = SplitArg::Train)]
    split: SplitArg,
    /// Output checkpoint file path.
    #[arg(long)]
    output: PathBuf,
    /// Number of SGD optimizer steps.
    #[arg(long, default_value_t = 100)]
    steps: u64,
    /// Number of sampled windows per step.
    #[arg(long, default_value_t = 8)]
    batch_size: usize,
    /// Context length T per window; each window contributes T shifted pairs.
    #[arg(long, default_value_t = 16)]
    context_length: usize,
    /// SGD learning rate.
    #[arg(long, default_value_t = 0.5)]
    learning_rate: f64,
    /// Seed for deterministic training-window sampling.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Optional number of fixed-window validation batches to evaluate after training.
    #[arg(long, default_value_t = 0)]
    eval_batches: usize,
    /// Replace an existing checkpoint output.
    #[arg(long)]
    force: bool,
}

#[derive(Debug, Args)]
struct GenerateArgs {
    /// Path to a version-1 bigram checkpoint.
    #[arg(long)]
    checkpoint: PathBuf,
    /// Starting token ID (mutually exclusive with --prompt).
    #[arg(long, conflicts_with = "prompt")]
    start_token: Option<u16>,
    /// Prompt text encoded with --tokenizer; generation continues from its last token.
    #[arg(long, requires = "tokenizer", conflicts_with = "start_token")]
    prompt: Option<String>,
    /// Optional tokenizer artifact used to encode --prompt and decode output text.
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    /// Maximum number of new tokens to generate.
    #[arg(long, default_value_t = 32)]
    max_new_tokens: usize,
    /// Seed enabling deterministic categorical sampling; omit for greedy decoding.
    #[arg(long, conflicts_with = "greedy")]
    seed: Option<u64>,
    /// Sampling temperature (finite and strictly positive).
    #[arg(long, default_value_t = 1.0)]
    temperature: f64,
    /// Optional EOS token ID; generation stops after it is emitted.
    #[arg(long)]
    eos_token: Option<u16>,
    /// Force greedy decoding even if a seed is supplied (conflicts with --seed).
    #[arg(long)]
    greedy: bool,
}

#[derive(Debug, Args)]
struct InspectArgs {
    /// Path to a version-1 bigram checkpoint.
    #[arg(long)]
    checkpoint: PathBuf,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Train(args) => run_train(args),
        Command::Generate(args) => run_generate(args),
        Command::Inspect(args) => run_inspect(args),
    }
}

fn run_train(args: TrainArgs) -> Result<()> {
    let total_started = Instant::now();
    let split: Split = args.split.into();
    let open_started = Instant::now();
    let set = ShardSet::open(&args.processed)?;
    let open_seconds = open_started.elapsed().as_secs_f64();
    let manifest = set.manifest();
    let vocab_size = manifest.tokenizer.vocab_size;
    let mut model = BigramModel::new(vocab_size)?;
    let reader = set.split(split);
    let options = TrainOptions {
        steps: args.steps,
        batch_size: args.batch_size,
        context_length: args.context_length,
        learning_rate: args.learning_rate,
        seed: args.seed,
    };
    let train_started = Instant::now();
    let report = train_on_reader(&mut model, &reader, &options)?;
    let train_seconds = train_started.elapsed().as_secs_f64();

    let validation = if args.eval_batches > 0 {
        let eval_started = Instant::now();
        let eval = evaluate_fixed_windows(
            &model,
            &set.validation(),
            &EvalOptions {
                batch_size: args.batch_size,
                context_length: args.context_length,
                max_batches: args.eval_batches,
            },
        )?;
        Some((eval, eval_started.elapsed().as_secs_f64()))
    } else {
        None
    };

    let save_started = Instant::now();
    let checkpoint = save_checkpoint(&model, &args.output, args.force)?;
    let save_seconds = save_started.elapsed().as_secs_f64();
    let total_seconds = total_started.elapsed().as_secs_f64();
    let validation_json = validation.as_ref().map(|(eval, seconds)| {
        serde_json::json!({
            "split": "validation",
            "batch_size": args.batch_size,
            "context_length": args.context_length,
            "max_batches": args.eval_batches,
            "batches": eval.batches,
            "windows": eval.windows,
            "tokens": eval.tokens,
            "loss": eval.loss,
            "perplexity": eval.perplexity,
            "eval_seconds": seconds,
        })
    });
    let output = serde_json::json!({
        "format_version": 1,
        "tool": "orvaxis-tiny-bigram",
        "operation": "train",
        "processed": args.processed.to_string_lossy(),
        "split": split.as_str(),
        "vocab_size": vocab_size,
        "tokenizer": {
            "path": manifest.tokenizer.path,
            "sha256": manifest.tokenizer.sha256,
            "vocab_size": manifest.tokenizer.vocab_size,
        },
        "steps": report.steps,
        "batch_size": report.batch_size,
        "context_length": report.context_length,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "tokens_seen": report.tokens_seen,
        "initial_loss": report.initial_loss,
        "final_loss": report.final_loss,
        "mean_loss": report.mean_loss,
        "open_seconds": open_seconds,
        "train_seconds": train_seconds,
        "save_seconds": save_seconds,
        "total_seconds": total_seconds,
        "tokens_per_second": report.tokens_seen as f64 / train_seconds.max(f64::MIN_POSITIVE),
        "checkpoint": checkpoint,
        "validation": validation_json,
    });
    write_pretty_json_stdout(&output)
}

fn run_generate(args: GenerateArgs) -> Result<()> {
    let (model, checkpoint_info) = load_checkpoint_with_info(&args.checkpoint)?;
    let loaded_tokenizer = match &args.tokenizer {
        Some(path) => Some(LoadedTokenizer::from_file(path)?),
        None => None,
    };
    let (start_token, prompt_token_ids) = match (&args.start_token, &args.prompt) {
        (Some(token), None) => (*token, None),
        (None, Some(prompt)) => {
            let tokenizer = loaded_tokenizer
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("--prompt requires --tokenizer"))?;
            let ids = tokenizer.encode_ids(prompt)?;
            if ids.is_empty() {
                bail!("prompt encoded to zero tokens");
            }
            let mut checked = Vec::with_capacity(ids.len());
            for (position, id) in ids.iter().enumerate() {
                let token = u16::try_from(*id).with_context(|| {
                    format!(
                        "prompt token id {id} at position {position} exceeds uint16 token storage"
                    )
                })?;
                if usize::from(token) >= model.vocab_size() {
                    bail!(
                        "prompt token id {token} at position {position} is outside model vocabulary size {}",
                        model.vocab_size()
                    );
                }
                checked.push(token);
            }
            let last = *checked
                .last()
                .ok_or_else(|| anyhow::anyhow!("prompt encoded to zero tokens"))?;
            (last, Some(checked))
        }
        (Some(_), Some(_)) => bail!("--start-token and --prompt are mutually exclusive"),
        (None, None) => bail!("either --start-token or --prompt with --tokenizer is required"),
    };
    let seed = if args.greedy { None } else { args.seed };
    let options = GenerateOptions {
        max_new_tokens: args.max_new_tokens,
        seed,
        temperature: args.temperature,
        eos_token: args.eos_token,
    };
    let generated = generate(&model, start_token, &options)?;
    let token_ids: Vec<u16> = match &prompt_token_ids {
        Some(prompt_ids) => {
            let mut ids = prompt_ids.clone();
            ids.extend_from_slice(&generated);
            ids
        }
        None => {
            let mut ids = vec![start_token];
            ids.extend_from_slice(&generated);
            ids
        }
    };
    let text = match &loaded_tokenizer {
        Some(tokenizer) => {
            let ids: Vec<u32> = token_ids.iter().map(|&id| u32::from(id)).collect();
            Some(tokenizer.decode(&ids, true)?)
        }
        None => None,
    };
    let output = serde_json::json!({
        "format_version": 1,
        "tool": "orvaxis-tiny-bigram",
        "operation": "generate",
        "checkpoint": checkpoint_info,
        "mode": if options.seed.is_some() { "sampled" } else { "greedy" },
        "seed": options.seed,
        "temperature": options.temperature,
        "eos_token": options.eos_token,
        "start_token": start_token,
        "prompt_token_ids": prompt_token_ids,
        "generated_token_ids": generated,
        "token_ids": token_ids,
        "text": text,
    });
    write_pretty_json_stdout(&output)
}

fn run_inspect(args: InspectArgs) -> Result<()> {
    let (_model, info) = load_checkpoint_with_info(&args.checkpoint)?;
    let output = serde_json::json!({
        "format_version": 1,
        "tool": "orvaxis-tiny-bigram",
        "operation": "inspect",
        "checksum_verified": true,
        "weights_finite": true,
        "metadata": info,
    });
    write_pretty_json_stdout(&output)
}

fn write_pretty_json_stdout(value: &serde_json::Value) -> Result<()> {
    let mut json = serde_json::to_vec_pretty(value)?;
    json.push(b'\n');
    io::stdout().write_all(&json)?;
    Ok(())
}
