//! Bounded training throughput benchmark used by `tiny-eval bench-train`.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use burn::module::Module;
use burn::tensor::Device;
use oxygpt_evaluation::{
    BackendInfo, DatasetIdentity, HardwareInfo, MemoryInfo, TrainBenchUpdate, TrainingBenchReport,
    sha256_file,
};
use oxygpt_shards::{ShardSet, Split, TrainingSampler};
use oxygpt_training::{EffectiveConfig as Run, Trainer};

/// Hard limit preventing accidental unbounded training benchmarks.
pub const MAX_TRAINING_BENCH_STEPS: usize = 20;

/// Parameters for one bounded training benchmark run.
#[derive(Clone, Debug)]
pub struct TrainBenchRequest {
    /// Effective TOML configuration path.
    pub config_path: PathBuf,
    /// Processed shard directory path.
    pub shards_path: PathBuf,
    /// Number of optimizer updates to execute (bounded).
    pub steps: usize,
}

/// Run a bounded training benchmark on the selected device.
pub fn run_train_bench(
    request: &TrainBenchRequest,
    device_label: &str,
    device: &Device,
) -> Result<TrainingBenchReport> {
    ensure!(
        request.steps >= 1 && request.steps <= MAX_TRAINING_BENCH_STEPS,
        "training benchmark steps must be in 1..={MAX_TRAINING_BENCH_STEPS}, got {}",
        request.steps
    );
    let setup_started = Instant::now();
    let config_bytes = fs::read(&request.config_path)
        .with_context(|| format!("reading config {}", request.config_path.display()))?;
    let config_sha256 = sha256_file(&request.config_path).context("hashing benchmark config")?;
    let run: Run = toml::from_str(
        std::str::from_utf8(&config_bytes)
            .with_context(|| format!("config {} is not UTF-8", request.config_path.display()))?,
    )
    .with_context(|| format!("parsing config {}", request.config_path.display()))?;
    run.validate()?;
    ensure!(
        request.steps <= run.training.steps,
        "requested {} benchmark steps exceeds configured step budget {}",
        request.steps,
        run.training.steps
    );
    let shards = ShardSet::open(&request.shards_path)?;
    ensure!(
        run.model.vocab_size == shards.manifest().tokenizer.vocab_size,
        "config vocabulary {} differs from shard tokenizer vocabulary {}",
        run.model.vocab_size,
        shards.manifest().tokenizer.vocab_size
    );
    let dataset =
        DatasetIdentity::from_manifest(&request.shards_path, shards.manifest(), Split::Train)?;
    let hardware = HardwareInfo::detect();
    let backend = BackendInfo::for_device(device_label)?;
    let train = shards.train();
    let (mut trainer, mut sampler) = (
        Trainer::new(run.model, run.training.clone(), device, run.seed)?,
        TrainingSampler::new(&train, run.model.context, run.seed)?,
    );
    let parameters = trainer.model().num_params();
    let config_value = serde_json::to_value(&run).context("serializing effective config")?;
    let setup_seconds = setup_started.elapsed().as_secs_f64();

    let mut updates = Vec::with_capacity(request.steps);
    for _ in 0..request.steps {
        let batches = (0..run.accumulation)
            .map(|_| sampler.next_batch(&train, run.batch_size))
            .collect::<Result<Vec<_>, _>>()?;
        let m = trainer.update(&batches)?;
        ensure!(
            m.seconds > 0.0 && m.seconds.is_finite(),
            "invalid update duration {}",
            m.seconds
        );
        updates.push(TrainBenchUpdate {
            update: m.step,
            tokens: m.tokens,
            loss: m.loss,
            gradient_norm: m.norm,
            learning_rate: m.lr,
            seconds: m.seconds,
            tokens_per_second: m.tokens as f64 / m.seconds,
        });
    }
    let tokenizer_bytes = shards.manifest().tokenizer.bytes;
    let memory = MemoryInfo::capture(None, Some(tokenizer_bytes));
    TrainingBenchReport::new(
        request.config_path.to_string_lossy().to_string(),
        config_sha256,
        config_value,
        parameters,
        dataset,
        hardware,
        backend,
        setup_seconds,
        updates,
        memory,
    )
    .with_context(|| {
        format!(
            "finalizing training benchmark for {}",
            Path::new(&request.shards_path).display()
        )
    })
}
