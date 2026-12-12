//! Token-weighted native decoder training on packed (unpadded) shard batches.
pub mod bundle;
pub mod checkpoint;

use anyhow::{Context, Result, ensure};
use burn::lr_scheduler::{
    cosine::CosineAnnealingLrSchedulerConfig, module_lr_scheduler::ModuleLrScheduler,
};
use burn::module::{Module, ModuleVisitor, Param, ParamGroup};
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{AdamWConfig, GradientsAccumulator, GradientsParams, ModuleOptimizer};
use burn::tensor::{Device, Tensor, TensorData};
use oxygpt_model::{Config, Decoder, Precision};
use oxygpt_shards::Batch;
use serde::{Deserialize, Serialize};

use std::time::Instant;

/// Optimizer schedule in units of complete updates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    #[serde(default)]
    pub precision: Precision,
    pub steps: usize,
    pub warmup: usize,
    pub learning_rate: f64,
    pub min_lr: f64,
    pub weight_decay: f32,
    pub clip: f32,
}

/// Complete effective training configuration saved with checkpoints and bundles.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EffectiveConfig {
    pub model: Config,
    pub training: Settings,
    pub batch_size: usize,
    pub accumulation: usize,
    pub seed: u64,
    pub eval_windows: usize,
}

impl EffectiveConfig {
    /// Validate dimensions, batch counts, and optimizer settings before use.
    pub fn validate(&self) -> Result<()> {
        self.model.validate()?;
        ensure!(
            self.batch_size > 0 && self.accumulation > 0 && self.eval_windows > 0,
            "batch, accumulation and evaluation counts must be positive"
        );
        validate_settings(self.model, &self.training)
    }
}

fn validate_settings(model: Config, settings: &Settings) -> Result<()> {
    ensure!(
        model.kv_heads.is_none() || settings.precision == Precision::Fp32,
        "Llama requires FP32"
    );
    ensure!(
        settings.steps > 0 && settings.warmup < settings.steps,
        "warmup must be shorter than the positive step budget"
    );
    ensure!(
        settings.clip.is_finite()
            && settings.clip > 0.
            && settings.weight_decay.is_finite()
            && settings.weight_decay >= 0.,
        "invalid clip or decay"
    );
    ensure!(
        settings.learning_rate.is_finite() && settings.min_lr.is_finite(),
        "nonfinite learning rate"
    );
    Ok(())
}

/// Metrics for one completed update. Norm is measured before global clipping.
#[derive(Debug)]
pub struct Metrics {
    pub step: usize,
    pub tokens: usize,
    pub loss: f64,
    pub lr: f64,
    pub norm: f32,
    pub seconds: f64,
}

fn objective(model: &Decoder, b: &Batch, precision: Precision) -> Result<Tensor<1>> {
    ensure!(b.inputs.len() == b.targets.len(), "target length mismatch");
    let ids = b.inputs.iter().copied().map(i32::from).collect::<Vec<_>>();
    let logits = model.forward_with_precision(&ids, b.batch_size, b.context_length, precision)?;
    let vocab = logits.dims()[2];
    ensure!(
        b.targets.iter().all(|&id| usize::from(id) < vocab),
        "target outside vocabulary"
    );
    let device = logits.device();
    let targets = b.targets.iter().copied().map(i32::from).collect::<Vec<_>>();
    Ok(CrossEntropyLossConfig::new().init(&device).forward(
        logits.reshape([ids.len(), vocab]),
        Tensor::from_data(TensorData::new(targets, [ids.len()]), &device),
    ))
}

#[derive(Default)]
struct Biases(Vec<burn::module::ParamId>);
impl ModuleVisitor for Biases {
    fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
        if D == 1 {
            self.0.push(p.id);
        }
    }
}

struct GradientNorm<'a> {
    gradients: &'a mut GradientsParams,
    squares: Option<Tensor<1>>,
    scale: Option<f32>,
    missing: bool,
}
impl ModuleVisitor for GradientNorm<'_> {
    fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
        let Some(g) = self.gradients.get::<D>(p.id) else {
            self.missing = true;
            return;
        };
        if let Some(scale) = self.scale {
            self.gradients.register(p.id, g * scale);
        } else {
            let sum = g.square().sum();
            self.squares = Some(match self.squares.take() {
                Some(total) => total + sum,
                None => sum,
            });
        }
    }
}

fn clip_global(model: &Decoder, grads: &mut GradientsParams, limit: f32) -> Result<f32> {
    let mut visit = GradientNorm {
        gradients: grads,
        squares: None,
        scale: None,
        missing: false,
    };
    model.visit(&mut visit);
    ensure!(!visit.missing, "missing parameter gradient");
    let norm = visit
        .squares
        .take()
        .context("empty gradients")?
        .sqrt()
        .into_scalar::<f32>();
    ensure!(
        norm.is_finite(),
        "nonfinite accumulated gradient norm {norm}"
    );
    if norm > limit {
        visit.scale = Some(limit / norm);
        model.visit(&mut visit);
    }
    Ok(norm)
}

fn build_optimizer(model: &Decoder, settings: &Settings) -> ModuleOptimizer {
    let mut no_decay = Biases::default();
    model.visit(&mut no_decay);
    let adam = AdamWConfig::new().with_beta_2(0.95).with_epsilon(1e-8);
    adam.clone()
        .with_weight_decay(settings.weight_decay)
        .init()
        .with_group(
            ParamGroup::from_ids(no_decay.0),
            adam.with_weight_decay(0.).build(),
            None,
        )
}

/// Training model, AdamW state and update-based scheduler.
pub struct Trainer {
    model: Decoder,
    device: Device,
    optimizer: ModuleOptimizer,
    cosine: ModuleLrScheduler,
    settings: Settings,
    step: usize,
    tokens: u64,
}

impl Trainer {
    /// Initialize random FP32 weights on an autodiff device with a reproducible seed.
    pub fn new(cfg: Config, settings: Settings, device: &Device, seed: u64) -> Result<Self> {
        validate_settings(cfg, &settings)?;
        let intervals = (settings.steps - settings.warmup).saturating_sub(1).max(1);
        let cosine = CosineAnnealingLrSchedulerConfig::new(settings.learning_rate, intervals)
            .with_min_lr(settings.min_lr)
            .init()
            .map_err(anyhow::Error::msg)?;
        let device = device.clone().autodiff();
        device.seed(seed);
        let model = Decoder::new(cfg, &device)?;
        let optimizer = build_optimizer(&model, &settings);
        Ok(Self {
            model,
            device,
            optimizer,
            cosine,
            settings,
            step: 0,
            tokens: 0,
        })
    }

    /// Completed optimizer updates.
    pub fn step(&self) -> usize {
        self.step
    }

    /// Total target token positions consumed by completed updates.
    pub fn consumed_tokens(&self) -> u64 {
        self.tokens
    }

    /// Model parameters currently held by the trainer.
    pub fn model(&self) -> &Decoder {
        &self.model
    }

    /// Effective training settings used by this trainer.
    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// Evaluate raw FP32 logits in evaluation mode for row-major token IDs.
    pub fn logits(&self, ids: &[i32], batch: usize, time: usize) -> Result<Vec<f32>> {
        let model = self.model.valid();
        let logits = model.forward(ids, batch, time)?;
        let values = logits
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|error| anyhow::anyhow!("logits conversion failed: {error:?}"))?;
        ensure!(
            values.iter().all(|value| value.is_finite()),
            "nonfinite evaluation logits"
        );
        Ok(values)
    }

    /// Evaluate raw FP32 logits for a loaded batch's input IDs.
    pub fn evaluate_logits(&self, batch: &Batch) -> Result<Vec<f32>> {
        ensure!(
            batch.batch_size > 0
                && batch.context_length > 0
                && batch.batch_size.checked_mul(batch.context_length) == Some(batch.inputs.len()),
            "invalid evaluation batch shape"
        );
        let ids = batch
            .inputs
            .iter()
            .copied()
            .map(i32::from)
            .collect::<Vec<_>>();
        self.logits(&ids, batch.batch_size, batch.context_length)
    }

    /// Mean cross-entropy in evaluation mode, weighted by valid target count.
    pub fn evaluate(&self, batches: &[Batch]) -> Result<f64> {
        let model = self.model.valid();
        let mut sum = 0.;
        let mut tokens = 0;
        for b in batches {
            let value = objective(&model, b, Precision::Fp32)?.into_scalar::<f32>();
            ensure!(value.is_finite(), "nonfinite evaluation loss {value}");
            sum += f64::from(value) * b.targets.len() as f64;
            tokens += b.targets.len();
        }
        ensure!(tokens > 0, "empty evaluation");
        Ok(sum / tokens as f64)
    }

    /// Accumulate one gradient per microbatch, clip globally, then perform one update.
    pub fn update(&mut self, batches: &[Batch]) -> Result<Metrics> {
        let start = Instant::now();
        let step = self.step + 1;
        ensure!(step <= self.settings.steps, "step budget exhausted");
        let tokens = batches.iter().map(|b| b.targets.len()).sum::<usize>();
        ensure!(tokens > 0, "empty update");
        let mut acc = GradientsAccumulator::new();
        let mut loss = 0.;
        for (i, b) in batches.iter().enumerate() {
            let value = objective(&self.model, b, self.settings.precision)
                .with_context(|| format!("step {step} microbatch {i}"))?;
            let scalar = value.clone().into_scalar::<f32>();
            ensure!(
                scalar.is_finite(),
                "step {step} microbatch {i}: nonfinite loss {scalar}"
            );
            let weight = b.targets.len() as f64 / tokens as f64;
            loss += f64::from(scalar) * weight;
            let grads = GradientsParams::from_grads((value * weight).backward(), &self.model);
            acc.accumulate(&self.model, grads);
        }
        let mut grads = acc.grads();
        let norm = clip_global(&self.model, &mut grads, self.settings.clip)
            .with_context(|| format!("step {step}"))?;
        let lr = if step <= self.settings.warmup {
            self.settings.learning_rate * step as f64 / self.settings.warmup as f64
        } else {
            self.cosine.step().base()
        };
        self.model = self.optimizer.step(lr, self.model.clone(), grads);
        self.step = step;
        self.tokens = self
            .tokens
            .checked_add(tokens as u64)
            .context("consumed token counter overflow")?;
        self.device
            .sync()
            .map_err(|err| anyhow::anyhow!("step {step} device synchronization: {err:?}"))?;
        Ok(Metrics {
            step,
            tokens,
            loss,
            lr,
            norm,
            seconds: start.elapsed().as_secs_f64(),
        })
    }
}

#[cfg(test)]
mod tests;
