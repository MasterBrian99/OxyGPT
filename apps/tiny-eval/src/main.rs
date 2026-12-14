//! Reproducible evaluation CLI for portable OxyGPT decoder bundles.

mod train_bench;

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use burn::tensor::Device;
use clap::{Args, Parser, Subcommand, ValueEnum};
use oxygpt_evaluation::{
    AssessmentFile, AssessmentIdentity, BackendInfo, BundleIdentity, DatasetIdentity, HardwareInfo,
    HeldoutOptions, HeldoutReport, IdentityChecks, InferenceBenchOptions, InferenceBenchReport,
    MemoryInfo, PromptSuite, PromptSuiteReport, SamplingSettings, SuiteIdentity, SummaryInput,
    benchmark_inference, build_qualitative_report, build_summary, evaluate_heldout,
    run_prompt_suite, validate_bundle_dataset_tokenizer, validation_reader,
};
use oxygpt_inference::{DEFAULT_MAX_NEW_TOKENS, GenerateOptions, load_bundle};
use oxygpt_shards::{ShardSet, Split};

use crate::train_bench::{TrainBenchRequest, run_train_bench};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Backend {
    Cpu,
    #[cfg(feature = "gpu")]
    Gpu,
}

fn device_for(backend: Backend) -> Device {
    match backend {
        Backend::Cpu => Device::flex(),
        #[cfg(feature = "gpu")]
        Backend::Gpu => Device::wgpu(burn::tensor::DeviceKind::DiscreteGpu(0)),
    }
}

fn device_label(backend: Backend) -> &'static str {
    match backend {
        Backend::Cpu => "cpu",
        #[cfg(feature = "gpu")]
        Backend::Gpu => "gpu",
    }
}

#[derive(Debug, Args)]
struct OutputArgs {
    /// Write the JSON report to this file; stdout is used when omitted.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Overwrite an existing output file or summary artifact.
    #[arg(long)]
    force: bool,
}

#[derive(Debug, Args)]
struct SamplingArgs {
    /// Maximum number of new tokens generated per prompt.
    #[arg(long, default_value_t = DEFAULT_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
    /// Seed enabling deterministic categorical sampling; omit for greedy decoding.
    #[arg(long)]
    seed: Option<u64>,
    /// Sampling temperature in logit space (finite and strictly positive).
    #[arg(long, default_value_t = 1.0)]
    temperature: f64,
    /// Optional top-k filter applied before top-p (at least 1).
    #[arg(long)]
    top_k: Option<usize>,
    /// Optional top-p nucleus threshold in (0, 1].
    #[arg(long)]
    top_p: Option<f64>,
    /// Optional EOS token ID override; defaults to the bundle tokenizer's <eos>.
    #[arg(long)]
    eos_token: Option<u32>,
}

impl SamplingArgs {
    fn settings(&self, default_eos: u32) -> Result<(GenerateOptions, SamplingSettings)> {
        let options = GenerateOptions {
            max_new_tokens: self.max_new_tokens,
            seed: self.seed,
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            eos_token: Some(self.eos_token.unwrap_or(default_eos)),
        };
        let settings = SamplingSettings::from_options(&options)?;
        Ok((options, settings))
    }
}

#[derive(Debug, Args)]
struct HeldoutArgs {
    /// Portable bundle directory with model, tokenizer, metadata, and checksums.
    #[arg(long)]
    bundle: PathBuf,
    /// Processed shard directory containing manifest.json and validated shards.
    #[arg(long)]
    shards: PathBuf,
    /// Exact number of deterministic fixed validation windows to evaluate.
    #[arg(long, default_value_t = 16)]
    windows: usize,
    /// Context length T per window; defaults to the model context.
    #[arg(long)]
    context_length: Option<usize>,
    /// Number of windows passed through one model forward call.
    #[arg(long, default_value_t = 4)]
    batch_size: usize,
    /// Computation backend.
    #[arg(long, value_enum, default_value = "cpu")]
    device: Backend,
    #[command(flatten)]
    output: OutputArgs,
}

#[derive(Debug, Args)]
struct PromptArgs {
    /// Portable bundle directory with model, tokenizer, metadata, and checksums.
    #[arg(long)]
    bundle: PathBuf,
    /// Versioned fixed prompt suite JSON file.
    #[arg(long)]
    prompts: PathBuf,
    /// Optional external subjective assessment JSON file.
    #[arg(long)]
    assessment: Option<PathBuf>,
    #[command(flatten)]
    sampling: SamplingArgs,
    /// Computation backend.
    #[arg(long, value_enum, default_value = "cpu")]
    device: Backend,
    #[command(flatten)]
    output: OutputArgs,
}

#[derive(Debug, Args)]
struct BenchInferenceArgs {
    /// Portable bundle directory with model, tokenizer, metadata, and checksums.
    #[arg(long)]
    bundle: PathBuf,
    /// Fixed prompt text used for every repetition.
    #[arg(long)]
    prompt: String,
    /// Untimed warmup generations before measured repetitions.
    #[arg(long, default_value_t = 1)]
    warmup: usize,
    /// Number of measured generation repetitions.
    #[arg(long, default_value_t = 3)]
    repetitions: usize,
    #[command(flatten)]
    sampling: SamplingArgs,
    /// Computation backend.
    #[arg(long, value_enum, default_value = "cpu")]
    device: Backend,
    #[command(flatten)]
    output: OutputArgs,
}

#[derive(Debug, Args)]
struct BenchTrainArgs {
    /// Effective training TOML configuration.
    #[arg(long)]
    config: PathBuf,
    /// Processed shard directory used for training windows.
    #[arg(long)]
    shards: PathBuf,
    /// Number of optimizer updates to measure (bounded to 1..=20).
    #[arg(long, default_value_t = 1)]
    steps: usize,
    /// Computation backend.
    #[arg(long, value_enum, default_value = "cpu")]
    device: Backend,
    #[command(flatten)]
    output: OutputArgs,
}

#[derive(Debug, Args)]
struct SummarizeArgs {
    /// Evaluation or benchmark report JSON files to summarize.
    #[arg(long, required = true)]
    input: Vec<PathBuf>,
    /// Directory for summary.json, summary.md, and SVG plots.
    #[arg(long)]
    output_dir: PathBuf,
    /// Overwrite existing summary artifacts.
    #[arg(long)]
    force: bool,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Deterministic held-out loss, perplexity, and bits-per-byte.
    Heldout(HeldoutArgs),
    /// Run the fixed prompt suite and record optional subjective assessments.
    Prompts(PromptArgs),
    /// Measure deterministic inference latency, throughput, and memory.
    BenchInference(BenchInferenceArgs),
    /// Measure bounded training update throughput and memory.
    BenchTrain(BenchTrainArgs),
    /// Combine reports into a summary document and deterministic SVG plots.
    Summarize(SummarizeArgs),
}

#[derive(Debug, Parser)]
#[command(
    name = "tiny-eval",
    version,
    about = "Reproducible evaluation and reporting for OxyGPT decoder bundles"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Heldout(args) => heldout(args),
        Command::Prompts(args) => prompts(args),
        Command::BenchInference(args) => bench_inference(args),
        Command::BenchTrain(args) => bench_train(args),
        Command::Summarize(args) => summarize(args),
    }
}

fn write_json_report<T: serde::Serialize>(
    value: &T,
    output: Option<&Path>,
    force: bool,
) -> Result<()> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    match output {
        None => {
            io::stdout().write_all(&bytes)?;
        }
        Some(path) => {
            if path.exists() && !force {
                bail!(
                    "output file already exists: {} (pass --force to overwrite)",
                    path.display()
                );
            }
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)
                    .with_context(|| format!("creating output directory {}", parent.display()))?;
            }
            fs::write(path, bytes).with_context(|| format!("writing report {}", path.display()))?;
        }
    }
    Ok(())
}

fn heldout(args: HeldoutArgs) -> Result<()> {
    let device = device_for(args.device);
    let load_started = Instant::now();
    let bundle = load_bundle(&args.bundle, &device)
        .with_context(|| format!("loading bundle {}", args.bundle.display()))?;
    let load_seconds = load_started.elapsed().as_secs_f64();
    let shards_started = Instant::now();
    let shards = ShardSet::open(&args.shards)
        .with_context(|| format!("opening shards {}", args.shards.display()))?;
    validate_bundle_dataset_tokenizer(&bundle, &shards)?;
    let dataset_open_seconds = shards_started.elapsed().as_secs_f64();
    let bundle_identity = BundleIdentity::from_bundle(&args.bundle, &bundle)?;
    let dataset =
        DatasetIdentity::from_manifest(&args.shards, shards.manifest(), Split::Validation)?;
    let identity_checks = IdentityChecks::compare(&bundle_identity, &dataset);
    ensure!(
        identity_checks.tokenizer_compatible(),
        "bundle and dataset tokenizer identity mismatch"
    );
    let context_length = args.context_length.unwrap_or(bundle.model.config().context);
    let options = HeldoutOptions {
        context_length,
        windows: args.windows,
        batch_size: args.batch_size,
    };
    let reader = validation_reader(&shards);
    let evaluate_started = Instant::now();
    let result = evaluate_heldout(&bundle.model, &bundle.tokenizer, &reader, &options)?;
    let evaluate_seconds = evaluate_started.elapsed().as_secs_f64();
    let memory = MemoryInfo::capture(
        Some(bundle_identity.model_file_bytes),
        Some(bundle.metadata.tokenizer.bytes),
    );
    let report = HeldoutReport::new(
        bundle_identity,
        dataset,
        identity_checks,
        result,
        HardwareInfo::detect(),
        BackendInfo::for_device(device_label(args.device))?,
        load_seconds,
        dataset_open_seconds,
        evaluate_seconds,
        memory,
    );
    write_json_report(&report, args.output.output.as_deref(), args.output.force)
}

fn prompts(args: PromptArgs) -> Result<()> {
    let device = device_for(args.device);
    let load_started = Instant::now();
    let bundle = load_bundle(&args.bundle, &device)
        .with_context(|| format!("loading bundle {}", args.bundle.display()))?;
    let load_seconds = load_started.elapsed().as_secs_f64();
    let suite = PromptSuite::from_file(&args.prompts)?;
    let suite_identity = SuiteIdentity::from_file(&args.prompts, &suite)?;
    let (options, settings) = args.sampling.settings(bundle.tokenizer.eos_token_id())?;
    let results = run_prompt_suite(&bundle.model, &bundle.tokenizer, &suite, &options)?;
    let qualitative = if let Some(assessment_path) = &args.assessment {
        let assessment = AssessmentFile::from_file(assessment_path)?;
        let identity = AssessmentIdentity::from_file(assessment_path)?;
        build_qualitative_report(&suite, Some(identity), Some(&assessment))?
    } else {
        build_qualitative_report(&suite, None, None)?
    };
    let bundle_identity = BundleIdentity::from_bundle(&args.bundle, &bundle)?;
    let memory = MemoryInfo::capture(
        Some(bundle_identity.model_file_bytes),
        Some(bundle.metadata.tokenizer.bytes),
    );
    let report = PromptSuiteReport::new(
        bundle_identity,
        suite_identity,
        settings,
        HardwareInfo::detect(),
        BackendInfo::for_device(device_label(args.device))?,
        load_seconds,
        results,
        qualitative,
        memory,
    )?;
    write_json_report(&report, args.output.output.as_deref(), args.output.force)
}

fn bench_inference(args: BenchInferenceArgs) -> Result<()> {
    let device = device_for(args.device);
    let load_started = Instant::now();
    let bundle = load_bundle(&args.bundle, &device)
        .with_context(|| format!("loading bundle {}", args.bundle.display()))?;
    let load_seconds = load_started.elapsed().as_secs_f64();
    let (options, settings) = args.sampling.settings(bundle.tokenizer.eos_token_id())?;
    let benchmark = benchmark_inference(
        &bundle.model,
        &bundle.tokenizer,
        &InferenceBenchOptions {
            prompt: args.prompt,
            generate: options,
            warmup: args.warmup,
            repetitions: args.repetitions,
        },
    )?;
    let bundle_identity = BundleIdentity::from_bundle(&args.bundle, &bundle)?;
    let memory = MemoryInfo::capture(
        Some(bundle_identity.model_file_bytes),
        Some(bundle.metadata.tokenizer.bytes),
    );
    let report = InferenceBenchReport::new(
        bundle_identity,
        settings,
        HardwareInfo::detect(),
        BackendInfo::for_device(device_label(args.device))?,
        load_seconds,
        benchmark,
        memory,
    );
    write_json_report(&report, args.output.output.as_deref(), args.output.force)
}

fn bench_train(args: BenchTrainArgs) -> Result<()> {
    let device = device_for(args.device);
    let request = TrainBenchRequest {
        config_path: args.config,
        shards_path: args.shards,
        steps: args.steps,
    };
    let report = run_train_bench(&request, device_label(args.device), &device)?;
    write_json_report(&report, args.output.output.as_deref(), args.output.force)
}

fn summarize(args: SummarizeArgs) -> Result<()> {
    let mut inputs = Vec::with_capacity(args.input.len());
    for path in &args.input {
        let bytes =
            fs::read(path).with_context(|| format!("reading input report {}", path.display()))?;
        let sha256 = oxygpt_evaluation::sha256_hex(&bytes);
        let value: serde_json::Value = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing input report {}", path.display()))?;
        inputs.push(SummaryInput {
            path: path.to_string_lossy().to_string(),
            sha256,
            value,
        });
    }
    let artifacts = build_summary(&inputs)?;
    let mut targets = vec![
        ("summary.json".to_string(), artifacts.summary_json.clone()),
        ("summary.md".to_string(), artifacts.summary_markdown.clone()),
    ];
    for (name, svg) in &artifacts.plots {
        targets.push((name.clone(), svg.clone()));
    }
    for (name, _) in &targets {
        let path = args.output_dir.join(name);
        if path.exists() && !args.force {
            bail!(
                "summary artifact already exists: {} (pass --force to overwrite)",
                path.display()
            );
        }
    }
    if args.output_dir.exists() && !args.output_dir.is_dir() {
        bail!(
            "summary output path is not a directory: {}",
            args.output_dir.display()
        );
    }
    fs::create_dir_all(&args.output_dir).with_context(|| {
        format!(
            "creating summary output directory {}",
            args.output_dir.display()
        )
    })?;
    for (name, content) in targets {
        let path = args.output_dir.join(&name);
        fs::write(&path, content)
            .with_context(|| format!("writing summary artifact {}", path.display()))?;
    }
    println!(
        "summary artifacts written to {} ({} models, {} plots)",
        args.output_dir.display(),
        artifacts.document.models.len(),
        artifacts.plots.len()
    );
    Ok(())
}
