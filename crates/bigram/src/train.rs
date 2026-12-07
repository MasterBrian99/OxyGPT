//! Training and fixed-window evaluation over Phase 3 token shards.
//!
//! Training reuses the deterministic `TrainingSampler` from `oxygpt-shards`,
//! so each step consumes seeded, shard-local `T + 1` windows whose inputs and
//! targets are shifted by exactly one token. Evaluation uses fixed windows and
//! aggregates negative log-likelihood by valid token count.

use oxygpt_shards::{SplitReader, TrainingSampler};

use crate::error::BigramError;
use crate::model::{BigramModel, validate_learning_rate};

/// Training hyperparameters for a bounded bigram run.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainOptions {
    /// Number of optimizer steps.
    pub steps: u64,
    /// Number of windows per batch.
    pub batch_size: usize,
    /// Context length `T`; each window contributes `T` shifted token pairs.
    pub context_length: usize,
    /// SGD learning rate, finite and positive.
    pub learning_rate: f64,
    /// Seed for deterministic training-window sampling.
    pub seed: u64,
}

/// Observed losses and token budget from a completed training run.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainReport {
    /// Number of optimizer steps performed.
    pub steps: u64,
    /// Windows per batch.
    pub batch_size: usize,
    /// Context length `T`.
    pub context_length: usize,
    /// Total shifted token positions consumed (`steps * batch_size * context_length`).
    pub tokens_seen: u64,
    /// Pre-update loss on the first batch.
    pub initial_loss: f64,
    /// Pre-update loss on the final batch.
    pub final_loss: f64,
    /// Mean pre-update loss over all steps.
    pub mean_loss: f64,
}

/// Options for deterministic fixed-window evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvalOptions {
    /// Number of windows per evaluation batch.
    pub batch_size: usize,
    /// Context length `T`.
    pub context_length: usize,
    /// Maximum number of batches to evaluate.
    pub max_batches: usize,
}

/// Aggregated fixed-window evaluation metrics.
#[derive(Debug, Clone, PartialEq)]
pub struct EvalReport {
    /// Number of evaluation batches completed.
    pub batches: usize,
    /// Number of fixed windows evaluated.
    pub windows: usize,
    /// Total shifted token positions evaluated.
    pub tokens: u64,
    /// Token-weighted mean negative log-likelihood.
    pub loss: f64,
    /// `exp(loss)`.
    pub perplexity: f64,
}

/// Train `model` in place on deterministic seeded windows from `reader`.
pub fn train_on_reader(
    model: &mut BigramModel,
    reader: &SplitReader<'_>,
    options: &TrainOptions,
) -> Result<TrainReport, BigramError> {
    if options.steps == 0 {
        return Err(BigramError::InvalidArgument(
            "steps must be at least 1".to_string(),
        ));
    }
    if options.batch_size == 0 {
        return Err(BigramError::InvalidArgument(
            "batch_size must be at least 1".to_string(),
        ));
    }
    if options.context_length == 0 {
        return Err(BigramError::InvalidArgument(
            "context_length must be at least 1".to_string(),
        ));
    }
    validate_learning_rate(options.learning_rate)?;
    let tokens_per_step = (options.batch_size as u64)
        .checked_mul(options.context_length as u64)
        .ok_or_else(|| BigramError::InvalidArgument("tokens per step overflows u64".to_string()))?;
    let tokens_seen = options.steps.checked_mul(tokens_per_step).ok_or_else(|| {
        BigramError::InvalidArgument("total training token count overflows u64".to_string())
    })?;

    let mut sampler = TrainingSampler::new(reader, options.context_length, options.seed)?;
    let mut total_loss = 0.0;
    let mut initial_loss = 0.0;
    let mut final_loss = 0.0;
    for step in 0..options.steps {
        let batch = sampler.next_batch(reader, options.batch_size)?;
        let loss = model.train_step(&batch.inputs, &batch.targets, options.learning_rate)?;
        if !loss.is_finite() {
            return Err(BigramError::NonFinite(format!(
                "training loss at step {step} is {loss}"
            )));
        }
        if step == 0 {
            initial_loss = loss;
        }
        final_loss = loss;
        total_loss += loss;
    }
    Ok(TrainReport {
        steps: options.steps,
        batch_size: options.batch_size,
        context_length: options.context_length,
        tokens_seen,
        initial_loss,
        final_loss,
        mean_loss: total_loss / options.steps as f64,
    })
}

/// Evaluate `model` on deterministic fixed windows from `reader`.
pub fn evaluate_fixed_windows(
    model: &BigramModel,
    reader: &SplitReader<'_>,
    options: &EvalOptions,
) -> Result<EvalReport, BigramError> {
    if options.batch_size == 0 {
        return Err(BigramError::InvalidArgument(
            "batch_size must be at least 1".to_string(),
        ));
    }
    if options.context_length == 0 {
        return Err(BigramError::InvalidArgument(
            "context_length must be at least 1".to_string(),
        ));
    }
    if options.max_batches == 0 {
        return Err(BigramError::InvalidArgument(
            "max_batches must be at least 1".to_string(),
        ));
    }
    let mut fixed = reader.fixed_windows(options.context_length)?;
    let mut batches = 0usize;
    let mut windows = 0usize;
    let mut tokens = 0u64;
    let mut total_nll = 0.0;
    while batches < options.max_batches {
        let mut batch_windows = Vec::with_capacity(options.batch_size);
        for _ in 0..options.batch_size {
            match fixed.next() {
                Some(window) => batch_windows.push(window),
                None => break,
            }
        }
        if batch_windows.is_empty() {
            break;
        }
        let batch = reader.batch(&batch_windows, options.context_length)?;
        let (nll, count) = model.nll_sum(&batch.inputs, &batch.targets)?;
        total_nll += nll;
        tokens += count as u64;
        windows += batch_windows.len();
        batches += 1;
    }
    if batches == 0 {
        return Err(BigramError::InvalidArgument(format!(
            "no eligible fixed windows for context length {}",
            options.context_length
        )));
    }
    let loss = total_nll / tokens as f64;
    Ok(EvalReport {
        batches,
        windows,
        tokens,
        loss,
        perplexity: loss.exp(),
    })
}
