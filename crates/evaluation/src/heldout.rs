//! Deterministic held-out cross-entropy, perplexity, and bits-per-byte evaluation.

use anyhow::{Context, Result, ensure};
use oxygpt_model::Decoder;
use oxygpt_shards::{ShardSet, Split, SplitReader, Window};
use oxygpt_tokenizer::LoadedTokenizer;
use serde::{Deserialize, Serialize};

use crate::context::{BackendInfo, HardwareInfo, MemoryInfo};
use crate::identity::{BundleIdentity, DatasetIdentity, IdentityChecks};
use crate::metrics::{LossMetrics, cross_entropy_sum};

/// Version of the held-out evaluation report schema.
pub const HELDOUT_REPORT_FORMAT_VERSION: u32 = 1;
/// Tool identifier recorded in reports.
pub const EVALUATION_TOOL: &str = "orvaxis-tiny-eval";

/// One fixed held-out window selected from a shard.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowSpec {
    /// Zero-based shard index within the split.
    pub shard: usize,
    /// Zero-based start token index within the shard.
    pub start: u64,
}

impl From<Window> for WindowSpec {
    fn from(window: Window) -> Self {
        Self {
            shard: window.shard,
            start: window.start,
        }
    }
}

/// Options controlling deterministic held-out evaluation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeldoutOptions {
    /// Context length `T` used for every fixed window (`T <= model.context`).
    pub context_length: usize,
    /// Exact number of fixed validation windows to evaluate.
    pub windows: usize,
    /// Number of windows sent through one model forward call.
    pub batch_size: usize,
}

/// Deterministic metrics and selected windows from a held-out run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeldoutResult {
    /// Aggregated loss, perplexity, and bits-per-byte metrics.
    pub metrics: LossMetrics,
    /// Exact fixed windows evaluated in deterministic order.
    pub window_specs: Vec<WindowSpec>,
    /// Number of forward batches used.
    pub batches: usize,
    /// Context length used for each window.
    pub context_length: usize,
    /// Batch size used for forward calls.
    pub batch_size: usize,
}

/// Select the first `windows` deterministic fixed windows for `context_length`.
pub fn select_fixed_windows(
    reader: &SplitReader<'_>,
    context_length: usize,
    windows: usize,
) -> Result<Vec<WindowSpec>> {
    ensure!(context_length > 0, "context_length must be at least 1");
    ensure!(windows > 0, "windows must be at least 1");
    ensure!(
        context_length <= i32::MAX as usize,
        "context_length exceeds supported range"
    );
    let selected = reader
        .fixed_windows(context_length)
        .context("selecting deterministic fixed windows")?
        .take(windows)
        .map(WindowSpec::from)
        .collect::<Vec<_>>();
    ensure!(
        selected.len() == windows,
        "requested {windows} fixed windows at context length {context_length}, \
         but only {} are available",
        selected.len()
    );
    Ok(selected)
}

/// Evaluate exact token-weighted negative log-likelihood on deterministic fixed windows.
///
/// Every target token in every selected window is valid; no padding or truncation
/// is applied, and the reporter records the exact window specifications and token
/// count. Logits are converted from float32 to float64 for max-subtracted
/// log-sum-exp cross-entropy. Bits per byte divides total NLL in bits by the sum
/// of raw UTF-8 byte lengths of the predicted target tokens (special tokens 0).
pub fn evaluate_heldout(
    model: &Decoder,
    tokenizer: &LoadedTokenizer,
    reader: &SplitReader<'_>,
    options: &HeldoutOptions,
) -> Result<HeldoutResult> {
    let cfg = model.config();
    ensure!(
        options.context_length > 0 && options.context_length <= cfg.context,
        "context_length {} must be in 1..={} (model context)",
        options.context_length,
        cfg.context
    );
    ensure!(options.batch_size > 0, "batch_size must be at least 1");
    ensure!(
        reader.manifest().token_count > 0,
        "selected split contains no tokens"
    );
    ensure!(
        tokenizer.vocab_size() == cfg.vocab_size,
        "tokenizer vocabulary {} differs from model vocabulary {}",
        tokenizer.vocab_size(),
        cfg.vocab_size
    );
    let window_specs = select_fixed_windows(reader, options.context_length, options.windows)?;

    let mut nll_nats = 0.0f64;
    let mut valid_tokens = 0u64;
    let mut text_bytes = 0u64;
    let mut batches = 0usize;
    for chunk in window_specs.chunks(options.batch_size) {
        let windows = chunk
            .iter()
            .map(|spec| Window {
                shard: spec.shard,
                start: spec.start,
            })
            .collect::<Vec<_>>();
        let batch = reader
            .batch(&windows, options.context_length)
            .context("loading fixed evaluation batch")?;
        let inputs = batch
            .inputs
            .iter()
            .map(|&id| i32::from(id))
            .collect::<Vec<_>>();
        ensure!(
            inputs.len() == batch.batch_size * batch.context_length,
            "invalid batch input shape"
        );
        ensure!(
            batch.targets.len() == batch.inputs.len(),
            "invalid batch target shape"
        );
        let logits = model
            .forward(&inputs, batch.batch_size, batch.context_length)
            .context("forward pass for held-out evaluation")?;
        let logits = logits
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|error| anyhow::anyhow!("evaluation logits conversion failed: {error:?}"))?;
        let expected = batch
            .targets
            .len()
            .checked_mul(cfg.vocab_size)
            .ok_or_else(|| anyhow::anyhow!("evaluation logit size overflow"))?;
        ensure!(
            logits.len() == expected,
            "unexpected logits length {}, expected {expected}",
            logits.len()
        );
        nll_nats += cross_entropy_sum(&logits, &batch.targets, cfg.vocab_size)?;
        for &target in &batch.targets {
            let bytes = tokenizer
                .token_byte_len(u32::from(target))
                .with_context(|| format!("measuring bytes for target token {target}"))?;
            text_bytes = text_bytes
                .checked_add(bytes as u64)
                .ok_or_else(|| anyhow::anyhow!("text byte count overflow"))?;
        }
        valid_tokens = valid_tokens
            .checked_add(batch.targets.len() as u64)
            .ok_or_else(|| anyhow::anyhow!("valid token count overflow"))?;
        batches += 1;
    }
    let metrics = LossMetrics::from_totals(window_specs.len(), valid_tokens, text_bytes, nll_nats)?;
    Ok(HeldoutResult {
        metrics,
        window_specs,
        batches,
        context_length: options.context_length,
        batch_size: options.batch_size,
    })
}

/// Settings recorded for a held-out evaluation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeldoutSettings {
    /// Requested context length.
    pub context_length: usize,
    /// Requested exact window count.
    pub windows: usize,
    /// Requested batch size.
    pub batch_size: usize,
    /// Fixed windows evaluated in order.
    pub window_specs: Vec<WindowSpec>,
    /// Number of forward batches executed.
    pub batches: usize,
}

/// Wall-time measurements for a held-out evaluation report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeldoutTiming {
    /// Wall seconds spent loading and validating the bundle.
    pub load_seconds: f64,
    /// Wall seconds spent opening and validating shard files.
    pub dataset_open_seconds: f64,
    /// Wall seconds spent in the held-out evaluation loop.
    pub evaluate_seconds: f64,
    /// Valid target tokens evaluated per wall second in the evaluation loop.
    pub tokens_per_second: f64,
}

/// Complete versioned held-out evaluation report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeldoutReport {
    /// Report schema version.
    pub format_version: u32,
    /// Producing tool identifier.
    pub tool: String,
    /// Operation name.
    pub operation: String,
    /// Loaded bundle identity.
    pub bundle: BundleIdentity,
    /// Shard dataset and split identity.
    pub dataset: DatasetIdentity,
    /// Consistency checks between bundle and dataset identities.
    pub identity_checks: IdentityChecks,
    /// Evaluation settings and selected windows.
    pub settings: HeldoutSettings,
    /// Aggregated held-out metrics.
    pub metrics: LossMetrics,
    /// Host hardware information.
    pub hardware: HardwareInfo,
    /// Selected backend and precision.
    pub backend: BackendInfo,
    /// Measured timing values.
    pub timing: HeldoutTiming,
    /// Measured process and artifact memory values.
    pub memory: MemoryInfo,
}

impl HeldoutReport {
    /// Assemble a versioned report from evaluation parts.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        bundle: BundleIdentity,
        dataset: DatasetIdentity,
        identity_checks: IdentityChecks,
        result: HeldoutResult,
        hardware: HardwareInfo,
        backend: BackendInfo,
        load_seconds: f64,
        dataset_open_seconds: f64,
        evaluate_seconds: f64,
        memory: MemoryInfo,
    ) -> Self {
        let tokens_per_second = if evaluate_seconds > 0.0 {
            result.metrics.valid_tokens as f64 / evaluate_seconds
        } else {
            0.0
        };
        let settings = HeldoutSettings {
            context_length: result.context_length,
            windows: result.window_specs.len(),
            batch_size: result.batch_size,
            window_specs: result.window_specs,
            batches: result.batches,
        };
        Self {
            format_version: HELDOUT_REPORT_FORMAT_VERSION,
            tool: EVALUATION_TOOL.to_string(),
            operation: "heldout_evaluation".to_string(),
            bundle,
            dataset,
            identity_checks,
            settings,
            metrics: result.metrics,
            hardware,
            backend,
            timing: HeldoutTiming {
                load_seconds,
                dataset_open_seconds,
                evaluate_seconds,
                tokens_per_second,
            },
            memory,
        }
    }
}

/// Validate tokenizer compatibility between a loaded bundle and shard dataset.
pub fn validate_bundle_dataset_tokenizer(
    bundle: &oxygpt_inference::LoadedBundle,
    shards: &ShardSet,
) -> Result<()> {
    let manifest = shards.manifest();
    let meta_tok = &bundle.metadata.tokenizer;
    ensure!(
        meta_tok.sha256 == manifest.tokenizer.sha256,
        "bundle tokenizer SHA-256 {} does not match shard manifest {}",
        meta_tok.sha256,
        manifest.tokenizer.sha256
    );
    ensure!(
        meta_tok.vocab_size == manifest.tokenizer.vocab_size
            && meta_tok.special_tokens == manifest.tokenizer.special_tokens
            && meta_tok.eos_token_id == manifest.tokenizer.eos_token_id,
        "bundle tokenizer contract does not match shard manifest"
    );
    ensure!(
        bundle.tokenizer.vocab_size() == manifest.tokenizer.vocab_size
            && bundle.tokenizer.special_tokens() == &manifest.tokenizer.special_tokens,
        "loaded tokenizer differs from shard manifest tokenizer contract"
    );
    ensure!(
        bundle.model.config().vocab_size == manifest.tokenizer.vocab_size,
        "model vocabulary {} differs from shard manifest vocabulary {}",
        bundle.model.config().vocab_size,
        manifest.tokenizer.vocab_size
    );
    Ok(())
}

/// Convenience helper used by tests and callers that only need the split reader.
pub fn validation_reader(shards: &ShardSet) -> SplitReader<'_> {
    shards.split(Split::Validation)
}
