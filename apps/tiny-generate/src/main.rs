//! Streaming CLI for generation with a validated portable decoder bundle.

use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use burn::tensor::Device;
use clap::{Parser, ValueEnum};
use oxygpt_inference::{
    DEFAULT_MAX_NEW_TOKENS, GenerateOptions, generate_with_cache, load_bundle,
};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Backend {
    Cpu,
    #[cfg(feature = "gpu")]
    Gpu,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum OutputFormat {
    /// Stream the generated continuation text to stdout.
    Text,
    /// Print a complete JSON report after generation.
    Json,
}

#[derive(Debug, Parser)]
#[command(
    name = "tiny-generate",
    version,
    about = "Generate text from a portable OxyGPT decoder bundle with greedy or seeded sampling"
)]
struct Args {
    /// Recompute the full prefix at each step.
    #[arg(long)]
    no_cache: bool,
    /// Portable bundle directory with model, tokenizer, metadata, and checksums.
    #[arg(long)]
    bundle: PathBuf,
    /// Prompt text encoded with the bundle tokenizer.
    #[arg(long)]
    prompt: String,
    /// Maximum number of new tokens to generate.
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
    /// Optional EOS token ID override; defaults to the tokenizer's <eos>.
    #[arg(long)]
    eos_token: Option<u32>,
    /// Streaming text output or a final JSON report.
    #[arg(long, value_enum, default_value = "text")]
    format: OutputFormat,
    /// Computation backend.
    #[arg(long, value_enum, default_value = "cpu")]
    device: Backend,
}

fn main() -> Result<()> {
    run(Args::parse())
}

fn run(args: Args) -> Result<()> {
    let device = match args.device {
        Backend::Cpu => Device::flex(),
        #[cfg(feature = "gpu")]
        Backend::Gpu => Device::wgpu(burn::tensor::DeviceKind::DiscreteGpu(0)),
    };
    let load_started = Instant::now();
    let bundle = load_bundle(&args.bundle, &device)
        .with_context(|| format!("loading bundle {}", args.bundle.display()))?;
    let load_seconds = load_started.elapsed().as_secs_f64();

    let prompt_token_ids = bundle
        .tokenizer
        .encode_ids(&args.prompt)
        .context("tokenizing prompt with bundle tokenizer")?;
    let eos_token_id = args.eos_token.unwrap_or(bundle.tokenizer.eos_token_id());
    let options = GenerateOptions {
        max_new_tokens: args.max_new_tokens,
        seed: args.seed,
        temperature: args.temperature,
        top_k: args.top_k,
        top_p: args.top_p,
        eos_token: Some(eos_token_id),
    };
    options.validate()?;

    match args.format {
        OutputFormat::Text => {
            let stdout = io::stdout();
            let mut output = stdout.lock();
            let mut emitted = String::new();
            let generation = {
                let mut decoder = bundle.tokenizer.decode_stream(true);
                generate_with_cache(
                    &bundle.model,
                    &prompt_token_ids,
                    &options,
                    !args.no_cache,
                    |token| {
                        if let Some(chunk) = decoder.step(token)? {
                            output.write_all(chunk.as_bytes())?;
                            output.flush()?;
                            emitted.push_str(&chunk);
                        }
                        Ok(())
                    },
                )?
            };
            let full_text = bundle
                .tokenizer
                .decode(&generation.generated_token_ids, true)?;
            ensure!(
                full_text.starts_with(&emitted),
                "streaming decoder prefix mismatch"
            );
            let pending = &full_text[emitted.len()..];
            if !pending.is_empty() {
                output.write_all(pending.as_bytes())?;
            }
            output.write_all(b"\n")?;
            output.flush()?;
        }
        OutputFormat::Json => {
            let generate_started = Instant::now();
            let generation = generate_with_cache(
                &bundle.model,
                &prompt_token_ids,
                &options,
                !args.no_cache,
                |_| Ok(()),
            )?;
            let generate_seconds = generate_started.elapsed().as_secs_f64();
            let generated_text = bundle
                .tokenizer
                .decode(&generation.generated_token_ids, true)?;
            let text = bundle.tokenizer.decode(&generation.token_ids(), true)?;
            let tokens_per_second = if generate_seconds > 0.0 {
                generation.generated_token_ids.len() as f64 / generate_seconds
            } else {
                0.0
            };
            let report = serde_json::json!({
                "format_version": 1,
                "tool": "orvaxis-tiny-generate",
                "operation": "generate", "kv_cache":!args.no_cache,
                "bundle": {
                    "path": args.bundle.to_string_lossy(),
                    "model_sha256": &bundle.model_sha256,
                    "step": bundle.metadata.step,
                    "architecture": &bundle.metadata.architecture,
                    "parameters": bundle.metadata.parameters,
                    "dtype": &bundle.metadata.dtype,
                    "tokenizer_sha256": &bundle.metadata.tokenizer.sha256,
                },
                "mode": if options.seed.is_some() { "sampled" } else { "greedy" },
                "seed": options.seed,
                "temperature": options.temperature,
                "top_k": options.top_k,
                "top_p": options.top_p,
                "eos_token_id": eos_token_id,
                "max_new_tokens": options.max_new_tokens,
                "context": bundle.model.config().context,
                "prompt_token_ids": &generation.prompt_token_ids,
                "generated_token_ids": &generation.generated_token_ids,
                "token_ids": generation.token_ids(),
                "generated_token_count": generation.generated_token_ids.len(),
                "stop_reason": generation.stop_reason.as_str(),
                "generated_text": generated_text,
                "text": text,
                "load_seconds": load_seconds,
                "generate_seconds": generate_seconds,
                "tokens_per_second": tokens_per_second,
            });
            write_pretty_json_stdout(&report)?;
        }
    }
    Ok(())
}

fn write_pretty_json_stdout(value: &serde_json::Value) -> Result<()> {
    let mut json = serde_json::to_vec_pretty(value)?;
    json.push(b'\n');
    io::stdout().write_all(&json)?;
    Ok(())
}
