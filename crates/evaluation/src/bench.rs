//! Bounded inference and training throughput/latency measurement reports.

use std::time::Instant;

use anyhow::{Context, Result, ensure};
use oxygpt_inference::{GenerateOptions, generate_with_cache};
use oxygpt_model::Decoder;
use oxygpt_tokenizer::LoadedTokenizer;
use serde::{Deserialize, Serialize};

use crate::context::{BackendInfo, HardwareInfo, MemoryInfo};
use crate::heldout::{EVALUATION_TOOL, HELDOUT_REPORT_FORMAT_VERSION};
use crate::identity::{BundleIdentity, DatasetIdentity};
use crate::prompts::SamplingSettings;

/// Options for repeated deterministic generation timing on one prompt.
#[derive(Clone, Debug, PartialEq)]
pub struct InferenceBenchOptions {
    /// Prompt text encoded with the bundle tokenizer.
    pub prompt: String,
    /// Validated greedy or seeded generation settings.
    pub generate: GenerateOptions,
    /// Untimed warmup generations before measured repetitions.
    pub warmup: usize,
    /// Number of measured repetitions; must be at least 1.
    pub repetitions: usize,
}

/// Timing and token counts for one measured generation repetition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InferenceBenchRun {
    /// One-based measured repetition index (warmups are not included).
    pub repetition: usize,
    /// Seconds from generation start until the first token, when one was generated.
    pub time_to_first_token_seconds: Option<f64>,
    /// Seconds spent inside the generation call.
    pub generation_seconds: f64,
    /// Number of generated tokens in this repetition.
    pub generated_tokens: usize,
    /// Generated tokens divided by `generation_seconds` (0 when no tokens).
    pub tokens_per_second: f64,
    /// Stop reason reported by generation.
    pub stop_reason: String,
}

/// Summary statistics across measured generation repetitions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InferenceBenchSummary {
    /// Median time to first token, or `null` when no repetition generated a token.
    pub median_time_to_first_token_seconds: Option<f64>,
    /// Median total generation seconds.
    pub median_generation_seconds: f64,
    /// Median end-to-end generated tokens per second.
    pub median_tokens_per_second: f64,
    /// Arithmetic mean end-to-end generated tokens per second.
    pub mean_tokens_per_second: f64,
    /// Minimum measured tokens per second.
    pub min_tokens_per_second: f64,
    /// Maximum measured tokens per second.
    pub max_tokens_per_second: f64,
    /// Median average seconds per generated token, when tokens were generated.
    pub median_token_latency_seconds: Option<f64>,
}

/// Deterministic inference benchmark result for one prompt and settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InferenceBenchmark {
    /// Prompt text.
    pub prompt: String,
    /// Prompt token IDs.
    pub prompt_token_ids: Vec<u32>,
    /// Reference generated token IDs shared by every repetition.
    pub generated_token_ids: Vec<u32>,
    /// Reference decoded generated text.
    pub generated_text: String,
    /// Reference decoded full prompt plus generated text.
    pub full_text: String,
    /// Reference stop reason.
    pub stop_reason: String,
    /// Number of untimed warmup repetitions.
    pub warmup_runs: usize,
    /// Measured repetitions in order.
    pub runs: Vec<InferenceBenchRun>,
    /// Aggregate timing statistics over measured repetitions.
    pub summary: InferenceBenchSummary,
    /// Whether every warmup and measured run produced identical token IDs.
    pub repeat_tokens_identical: bool,
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    } else {
        sorted[middle]
    }
}

fn summarize_runs(runs: &[InferenceBenchRun]) -> Result<InferenceBenchSummary> {
    ensure!(
        !runs.is_empty(),
        "benchmark requires at least one measured run"
    );
    let generation: Vec<f64> = runs.iter().map(|run| run.generation_seconds).collect();
    let throughput: Vec<f64> = runs.iter().map(|run| run.tokens_per_second).collect();
    let ttft: Option<Vec<f64>> = runs
        .iter()
        .map(|run| run.time_to_first_token_seconds)
        .collect();
    let latencies: Option<Vec<f64>> = runs
        .iter()
        .map(|run| {
            (run.generated_tokens > 0 && run.generation_seconds > 0.0)
                .then(|| run.generation_seconds / run.generated_tokens as f64)
        })
        .collect();
    Ok(InferenceBenchSummary {
        median_time_to_first_token_seconds: ttft.as_deref().map(median),
        median_generation_seconds: median(&generation),
        median_tokens_per_second: median(&throughput),
        mean_tokens_per_second: throughput.iter().sum::<f64>() / throughput.len() as f64,
        min_tokens_per_second: throughput.iter().copied().fold(f64::INFINITY, f64::min),
        max_tokens_per_second: throughput.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        median_token_latency_seconds: latencies.as_deref().map(median),
    })
}

/// Measure deterministic generation repeatedly, validating identical token output.
///
/// Times include full-context recomputation used by the Phase 11 inference path.
/// Throughput is newly generated tokens divided by end-to-end generation seconds.
pub fn benchmark_inference(
    model: &Decoder,
    tokenizer: &LoadedTokenizer,
    options: &InferenceBenchOptions,
) -> Result<InferenceBenchmark> {
    options.generate.validate()?;
    ensure!(options.repetitions > 0, "repetitions must be at least 1");
    let prompt_token_ids = tokenizer
        .encode_ids(&options.prompt)
        .context("encoding benchmark prompt")?;
    let mut reference_ids: Option<Vec<u32>> = None;
    let mut reference_stop: Option<String> = None;
    let mut runs = Vec::with_capacity(options.repetitions);

    for index in 0..options.warmup + options.repetitions {
        let measured = index >= options.warmup;
        let started = Instant::now();
        let mut first_token_seconds = None;
        let generation =
            generate_with_cache(model, &prompt_token_ids, &options.generate, false, |_| {
                if first_token_seconds.is_none() {
                    first_token_seconds = Some(started.elapsed().as_secs_f64());
                }
                Ok(())
            })
            .with_context(|| {
                format!(
                    "benchmark generation attempt {} of {}",
                    index + 1,
                    options.warmup + options.repetitions
                )
            })?;
        let generation_seconds = started.elapsed().as_secs_f64();
        match &reference_ids {
            None => {
                reference_ids = Some(generation.generated_token_ids.clone());
                reference_stop = Some(generation.stop_reason.as_str().to_string());
            }
            Some(expected) => ensure!(
                expected == &generation.generated_token_ids,
                "generation token IDs changed across repeats; expected {expected:?}, got {:?}",
                generation.generated_token_ids
            ),
        }
        if measured {
            let generated_tokens = generation.generated_token_ids.len();
            let tokens_per_second = if generation_seconds > 0.0 {
                generated_tokens as f64 / generation_seconds
            } else {
                0.0
            };
            runs.push(InferenceBenchRun {
                repetition: runs.len() + 1,
                time_to_first_token_seconds: first_token_seconds,
                generation_seconds,
                generated_tokens,
                tokens_per_second,
                stop_reason: generation.stop_reason.as_str().to_string(),
            });
        }
    }
    let generated_token_ids = reference_ids.context("benchmark did not record a reference")?;
    let generated_text = tokenizer.decode(&generated_token_ids, true)?;
    let mut all_ids = prompt_token_ids.clone();
    all_ids.extend_from_slice(&generated_token_ids);
    let full_text = tokenizer.decode(&all_ids, true)?;
    let summary = summarize_runs(&runs)?;
    Ok(InferenceBenchmark {
        prompt: options.prompt.clone(),
        prompt_token_ids,
        generated_token_ids,
        generated_text,
        full_text,
        stop_reason: reference_stop.context("benchmark did not record a stop reason")?,
        warmup_runs: options.warmup,
        runs,
        summary,
        repeat_tokens_identical: true,
    })
}

/// Timing metadata for an inference benchmark report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InferenceBenchTiming {
    /// Wall seconds spent loading and validating the bundle.
    pub load_seconds: f64,
    /// Sum of measured generation seconds across measured repetitions.
    pub measured_seconds_sum: f64,
}

/// Complete versioned inference benchmark report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InferenceBenchReport {
    /// Report schema version.
    pub format_version: u32,
    /// Producing tool identifier.
    pub tool: String,
    /// Operation name.
    pub operation: String,
    /// Loaded bundle identity.
    pub bundle: BundleIdentity,
    /// Sampling settings used for every repetition.
    pub settings: SamplingSettings,
    /// Host hardware information.
    pub hardware: HardwareInfo,
    /// Selected backend and precision.
    pub backend: BackendInfo,
    /// Measured timing metadata.
    pub timing: InferenceBenchTiming,
    /// Measured process and artifact memory values.
    pub memory: MemoryInfo,
    /// Benchmark output and timing details.
    #[serde(flatten)]
    pub benchmark: InferenceBenchmark,
}

impl InferenceBenchReport {
    /// Assemble a versioned inference benchmark report.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        bundle: BundleIdentity,
        settings: SamplingSettings,
        hardware: HardwareInfo,
        backend: BackendInfo,
        load_seconds: f64,
        benchmark: InferenceBenchmark,
        memory: MemoryInfo,
    ) -> Self {
        let measured_seconds_sum = benchmark
            .runs
            .iter()
            .map(|run| run.generation_seconds)
            .sum::<f64>();
        Self {
            format_version: HELDOUT_REPORT_FORMAT_VERSION,
            tool: EVALUATION_TOOL.to_string(),
            operation: "inference_benchmark".to_string(),
            bundle,
            settings,
            hardware,
            backend,
            timing: InferenceBenchTiming {
                load_seconds,
                measured_seconds_sum,
            },
            memory,
            benchmark,
        }
    }
}

/// One measured training optimizer update in a bounded benchmark.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainBenchUpdate {
    /// One-based optimizer update within the benchmark.
    pub update: usize,
    /// Training token positions consumed by this update.
    pub tokens: usize,
    /// Token-weighted mean training loss for this update.
    pub loss: f64,
    /// Global gradient norm before clipping.
    pub gradient_norm: f32,
    /// Learning rate used for this update.
    pub learning_rate: f64,
    /// Wall seconds for this update including clipping and optimizer step.
    pub seconds: f64,
    /// Consumed target tokens divided by `seconds`.
    pub tokens_per_second: f64,
}

/// Aggregate timing across bounded training benchmark updates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainBenchSummary {
    /// Number of measured optimizer updates.
    pub updates: usize,
    /// Total training token positions consumed.
    pub tokens: u64,
    /// Sum of measured update seconds.
    pub total_update_seconds: f64,
    /// Median update wall seconds.
    pub median_update_seconds: f64,
    /// Mean update wall seconds.
    pub mean_update_seconds: f64,
    /// Median update throughput in tokens per second.
    pub median_tokens_per_second: f64,
    /// Mean update throughput in tokens per second (tokens sum / time sum).
    pub mean_tokens_per_second: f64,
    /// Minimum update throughput.
    pub min_tokens_per_second: f64,
    /// Maximum update throughput.
    pub max_tokens_per_second: f64,
}

impl TrainBenchSummary {
    /// Compute summary statistics from measured updates.
    pub fn from_updates(updates: &[TrainBenchUpdate]) -> Result<Self> {
        ensure!(
            !updates.is_empty(),
            "training benchmark requires at least one update"
        );
        let tokens: u64 = updates.iter().map(|update| update.tokens as u64).sum();
        let seconds = updates.iter().map(|update| update.seconds).sum::<f64>();
        let throughput: Vec<f64> = updates
            .iter()
            .map(|update| update.tokens_per_second)
            .collect();
        let seconds_list: Vec<f64> = updates.iter().map(|update| update.seconds).collect();
        Ok(Self {
            updates: updates.len(),
            tokens,
            total_update_seconds: seconds,
            median_update_seconds: median(&seconds_list),
            mean_update_seconds: seconds / updates.len() as f64,
            median_tokens_per_second: median(&throughput),
            mean_tokens_per_second: if seconds > 0.0 {
                tokens as f64 / seconds
            } else {
                0.0
            },
            min_tokens_per_second: throughput.iter().copied().fold(f64::INFINITY, f64::min),
            max_tokens_per_second: throughput.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        })
    }
}

/// Timing metadata for a bounded training benchmark.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainBenchTiming {
    /// Wall seconds spent opening shards, creating the model, and building the optimizer.
    pub setup_seconds: f64,
    /// Sum of measured update seconds.
    pub update_seconds_sum: f64,
}

/// Complete versioned bounded training benchmark report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainingBenchReport {
    /// Report schema version.
    pub format_version: u32,
    /// Producing tool identifier.
    pub tool: String,
    /// Operation name.
    pub operation: String,
    /// Explicit scope label warning that this is a bounded benchmark.
    pub measurement_scope: String,
    /// Path to the effective configuration TOML.
    pub config_path: String,
    /// SHA-256 of the configuration file bytes.
    pub config_sha256: String,
    /// Effective serialized configuration used for the benchmark.
    pub config: serde_json::Value,
    /// Instantiated model parameter count.
    pub parameters: usize,
    /// Shard dataset identity.
    pub dataset: DatasetIdentity,
    /// Host hardware information.
    pub hardware: HardwareInfo,
    /// Selected backend and precision.
    pub backend: BackendInfo,
    /// Measured setup and update timing.
    pub timing: TrainBenchTiming,
    /// Measured process and artifact memory values.
    pub memory: MemoryInfo,
    /// Measured update records in execution order.
    pub updates: Vec<TrainBenchUpdate>,
    /// Aggregate update timing summary.
    pub summary: TrainBenchSummary,
}

impl TrainingBenchReport {
    /// Assemble a versioned bounded training benchmark report.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config_path: String,
        config_sha256: String,
        config: serde_json::Value,
        parameters: usize,
        dataset: DatasetIdentity,
        hardware: HardwareInfo,
        backend: BackendInfo,
        setup_seconds: f64,
        updates: Vec<TrainBenchUpdate>,
        memory: MemoryInfo,
    ) -> Result<Self> {
        let summary = TrainBenchSummary::from_updates(&updates)?;
        Ok(Self {
            format_version: HELDOUT_REPORT_FORMAT_VERSION,
            tool: EVALUATION_TOOL.to_string(),
            operation: "training_benchmark".to_string(),
            measurement_scope:
                "bounded single-process training throughput check; not a convergence or full-run result"
                    .to_string(),
            config_path,
            config_sha256,
            config,
            parameters,
            dataset,
            hardware,
            backend,
            timing: TrainBenchTiming {
                setup_seconds,
                update_seconds_sum: summary.total_update_seconds,
            },
            memory,
            updates,
            summary,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_and_summary_statistics_are_deterministic() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), 2.5);
        let runs = vec![
            InferenceBenchRun {
                repetition: 1,
                time_to_first_token_seconds: Some(0.2),
                generation_seconds: 1.0,
                generated_tokens: 10,
                tokens_per_second: 10.0,
                stop_reason: "max_new_tokens".into(),
            },
            InferenceBenchRun {
                repetition: 2,
                time_to_first_token_seconds: Some(0.4),
                generation_seconds: 2.0,
                generated_tokens: 10,
                tokens_per_second: 5.0,
                stop_reason: "max_new_tokens".into(),
            },
        ];
        let summary = summarize_runs(&runs).unwrap();
        let close = |a: f64, b: f64| (a - b).abs() < 1e-12;
        assert!(close(
            summary.median_time_to_first_token_seconds.unwrap(),
            0.3
        ));
        assert!(close(summary.median_generation_seconds, 1.5));
        assert!(close(summary.median_tokens_per_second, 7.5));
        assert!(close(summary.mean_tokens_per_second, 7.5));
        assert!(close(summary.min_tokens_per_second, 5.0));
        assert!(close(summary.max_tokens_per_second, 10.0));
        assert!(close(summary.median_token_latency_seconds.unwrap(), 0.15));
        assert!(summarize_runs(&[]).is_err());
    }

    #[test]
    fn train_bench_summary_uses_token_weighted_mean() {
        let updates = vec![
            TrainBenchUpdate {
                update: 1,
                tokens: 100,
                loss: 2.0,
                gradient_norm: 1.0,
                learning_rate: 0.001,
                seconds: 1.0,
                tokens_per_second: 100.0,
            },
            TrainBenchUpdate {
                update: 2,
                tokens: 100,
                loss: 1.0,
                gradient_norm: 0.5,
                learning_rate: 0.001,
                seconds: 4.0,
                tokens_per_second: 25.0,
            },
        ];
        let summary = TrainBenchSummary::from_updates(&updates).unwrap();
        assert_eq!(summary.updates, 2);
        assert_eq!(summary.tokens, 200);
        assert_eq!(summary.total_update_seconds, 5.0);
        assert_eq!(summary.median_update_seconds, 2.5);
        assert_eq!(summary.median_tokens_per_second, 62.5);
        assert_eq!(summary.mean_tokens_per_second, 40.0);
        assert!(TrainBenchSummary::from_updates(&[]).is_err());
    }
}
