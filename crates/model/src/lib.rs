//! FP32 decoders matching the GPT and Llama PyTorch references.
mod cache;
pub mod llama;
#[cfg(test)]
mod parity;
pub mod quant;
mod weights;
use cache::Attention;
pub use cache::KvCache;

// The ordinary forward path uses a statically dispatched no-op observer.
trait Trace {
    fn record<const D: usize>(&mut self, _name: &str, _value: &Tensor<D>) {}
}
impl Trace for () {}

use anyhow::{Result, ensure};
use burn::module::{Module, Param};
use burn::nn::{LayerNorm, Linear};
use burn::tensor::{Bool, Device, FloatDType, Int, Tensor, TensorData, activation, module};
use serde::Deserialize;
use weights::Weights;

/// Training precision for the vocabulary projection. Master weights and logits stay FP32.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
    #[default]
    Fp32,
    Bf16Head,
}

/// Architecture dimensions in the Python SafeTensors metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub vocab_size: usize,
    pub context: usize,
    pub width: usize,
    pub layers: usize,
    pub heads: usize,
    pub ffn: usize,
    /// Absent for GPT. Llama shares each KV head across heads / kv_heads queries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_heads: Option<usize>,
}

impl Config {
    /// Reject zero/overflowing dimensions and head counts that do not divide width.
    pub fn validate(self) -> Result<()> {
        let Self {
            vocab_size,
            context,
            width,
            layers,
            heads,
            ffn,
            kv_heads,
        } = self;
        for n in [vocab_size, context, width, layers, heads, ffn] {
            ensure!(
                n > 0 && n <= i32::MAX as usize,
                "dimension outside positive i32 range"
            );
        }
        ensure!(width.is_multiple_of(heads), "heads must divide width");
        if let Some(kv) = kv_heads {
            ensure!(
                kv > 0 && heads.is_multiple_of(kv),
                "KV heads must divide query heads"
            );
            ensure!(
                (width / heads).is_multiple_of(2),
                "RoPE needs even head depth"
            );
            let w = width as u128;
            let count = w
                * (vocab_size as u128
                    + 1
                    + layers as u128
                        * (2 + 2 * w + 2 * (w / heads as u128) * kv as u128 + 3 * ffn as u128));
            ensure!(count <= isize::MAX as u128 / 4, "FP32 model size overflow");
            return Ok(());
        }
        let w = width as u128;
        let f = ffn as u128;
        let count = (vocab_size as u128 + context as u128 + 2) * w
            + layers as u128 * (4 * w * w + 2 * w * f + 9 * w + f);
        ensure!(count <= isize::MAX as u128 / 4, "FP32 model size overflow");
        Ok(())
    }
}

#[derive(Module, Debug)]
struct Block {
    norm1: LayerNorm,
    qkv: Linear,
    proj: Linear,
    norm2: LayerNorm,
    up: Linear,
    down: Linear,
    heads: usize,
}

impl Block {
    fn forward(&self, x: Tensor<3>, mut state: Attention<'_>, trace: &mut impl Trace) -> Tensor<3> {
        let [batch, time, width] = x.dims();
        let depth = width / self.heads;
        let norm = self.norm1.forward(x.clone());
        trace.record("norm1", &norm);
        let packed = self.qkv.forward(norm);
        let heads = |offset| {
            packed
                .clone()
                .narrow(2, offset, width)
                .reshape([batch, time, self.heads, depth])
                .swap_dims(1, 2)
        };
        let (q, k, v) = (heads(0), heads(width), heads(2 * width));
        trace.record("q", &q);
        trace.record("k", &k);
        trace.record("v", &v);
        let (k, v) = state.extend(k, v);
        let scores = q.matmul(k.transpose()) / (depth as f32).sqrt();
        let probs = activation::softmax(
            match state.mask {
                Some(mask) => scores.mask_fill(mask, f32::NEG_INFINITY),
                None => scores,
            },
            3,
        );
        let merged = probs
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([batch, time, width]);
        let attention = self.proj.forward(merged);
        trace.record("attention", &attention);
        let x = x + attention;
        let norm = self.norm2.forward(x.clone());
        trace.record("norm2", &norm);
        let ffn = self.down.forward(activation::gelu(self.up.forward(norm)));
        trace.record("ffn", &ffn);
        x + ffn
    }
}

/// Learned token and position tables, decoder blocks and final normalization.
/// The vocabulary projection reads the token table parameter directly.
#[derive(Module, Debug)]
pub struct Gpt {
    token: Param<Tensor<2>>,
    position: Param<Tensor<2>>,
    blocks: Vec<Block>,
    norm: LayerNorm,
}

impl Gpt {
    /// Initialize normal(0, 0.02) weights, zero biases and unit LayerNorm scales.
    pub fn new(cfg: Config, device: &Device) -> Result<Self> {
        cfg.validate()?;
        Self::build(cfg, &Weights::random(device))
    }

    /// Load a complete orvaxis-gpt-v1 Python SafeTensors export from bytes.
    pub fn load(bytes: &[u8], device: &Device) -> Result<Self> {
        let (cfg, weights) = Weights::open(bytes, device)?;
        Self::build(cfg, &weights)
    }

    /// Effective architecture dimensions represented by this model's parameters.
    pub fn config(&self) -> Config {
        let [vocab_size, width] = self.token.shape().dims();
        let [context, _] = self.position.shape().dims();
        let first = &self.blocks[0];
        Config {
            vocab_size,
            context,
            width,
            layers: self.blocks.len(),
            heads: first.heads,
            kv_heads: None,
            ffn: first.up.weight.shape().dims::<2>()[1],
        }
    }

    fn build(c: Config, weights: &Weights) -> Result<Self> {
        ensure!(c.kv_heads.is_none(), "expected GPT config");
        let token = weights.matrix("token.weight", [c.vocab_size, c.width])?;
        let position = weights.matrix("position.weight", [c.context, c.width])?;
        let mut blocks = Vec::new();
        for i in 0..c.layers {
            let prefix = format!("blocks.{i}");
            blocks.push(Block {
                norm1: weights.norm(&format!("{prefix}.norm1"), c.width)?,
                qkv: weights.linear(&format!("{prefix}.qkv"), c.width, 3 * c.width)?,
                proj: weights.linear(&format!("{prefix}.proj"), c.width, c.width)?,
                norm2: weights.norm(&format!("{prefix}.norm2"), c.width)?,
                up: weights.linear(&format!("{prefix}.up"), c.width, c.ffn)?,
                down: weights.linear(&format!("{prefix}.down"), c.ffn, c.width)?,
                heads: c.heads,
            });
        }
        Ok(Self {
            token: Param::from_tensor(token),
            position: Param::from_tensor(position),
            blocks,
            norm: weights.norm("norm", c.width)?,
        })
    }

    /// Map row-major token IDs [batch,time] to raw logits [batch,time,vocabulary].
    pub fn forward(&self, ids: &[i32], batch: usize, time: usize) -> Result<Tensor<3>> {
        self.forward_with_precision(ids, batch, time, Precision::Fp32)
    }

    /// Run the decoder with a selectable compute dtype for its tied output head.
    pub fn forward_with_precision(
        &self,
        ids: &[i32],
        batch: usize,
        time: usize,
        precision: Precision,
    ) -> Result<Tensor<3>> {
        self.forward_traced(ids, batch, time, precision, &mut ())
    }

    fn forward_traced(
        &self,
        ids: &[i32],
        batch: usize,
        time: usize,
        precision: Precision,
        trace: &mut impl Trace,
    ) -> Result<Tensor<3>> {
        self.run(ids, batch, time, precision, trace, (None, false))
    }
    fn run(
        &self,
        ids: &[i32],
        batch: usize,
        time: usize,
        precision: Precision,
        trace: &mut impl Trace,
        (mut cached, last): (Option<&mut KvCache<'_>>, bool),
    ) -> Result<Tensor<3>> {
        let offset = cached.as_ref().map_or(0, |c| c.offset);
        let total = offset + time;

        let [vocab, _] = self.token.shape().dims();
        let [context, width] = self.position.shape().dims();
        ensure!(
            batch > 0 && time > 0 && time <= context && batch.checked_mul(time) == Some(ids.len()),
            "invalid batch or context shape"
        );
        ensure!(
            ids.iter().all(|&id| id >= 0 && (id as usize) < vocab),
            "token outside vocabulary"
        );
        let max_axis = vocab
            .max(3 * width)
            .max(self.blocks[0].up.weight.shape().dims::<2>()[1])
            .max(self.blocks[0].heads * total);
        ensure!(
            (ids.len() as u128) * (max_axis as u128) <= isize::MAX as u128 / 4,
            "activation size overflow"
        );
        let token = self.token.val();
        let device = token.device();
        let indices =
            Tensor::<2, Int>::from_data(TensorData::new(ids.to_vec(), [batch, time]), &device);
        let positions = self.position.val().narrow(0, offset, time).unsqueeze_dim(0);
        let embedded = module::embedding(token.clone(), indices);
        trace.record("token", &embedded);
        trace.record("position", &positions);
        let mut x = embedded + positions;
        let mask = (time > 1).then(|| {
            Tensor::<2, Bool>::tril_mask([time, total], offset as i64, &device)
                .reshape([1, 1, time, total])
        });
        for (i, block) in self.blocks.iter().enumerate() {
            let state = Attention {
                offset,
                mask: mask.clone(),
                layer: cached.as_mut().map(|c| &mut c.layers[i]),
            };
            x = block.forward(x, state, trace);
            trace.record("block", &x);
        }
        if last {
            x = x.narrow(1, time - 1, 1);
        }
        let norm = self.norm.forward(x);
        trace.record("final_norm", &norm);
        Ok(match precision {
            Precision::Fp32 => module::linear(norm, token.transpose(), None),
            Precision::Bf16Head => {
                ensure!(
                    device.supports_dtype(FloatDType::BF16),
                    "device lacks BF16 support"
                );
                module::linear(
                    norm.cast(FloatDType::BF16),
                    token.transpose().cast(FloatDType::BF16),
                    None,
                )
                .cast(FloatDType::F32)
            }
        })
    }
}

impl Config {
    /// SafeTensors format identifier stored in both model and bundle metadata.
    pub fn format(self) -> &'static str {
        if self.kv_heads.is_some() {
            "orvaxis-llama-v1"
        } else {
            "orvaxis-gpt-v1"
        }
    }
}

/// Architecture dispatch shared by training, checkpointing and inference.
#[derive(Module, Debug)]
pub enum Decoder {
    Gpt(Gpt),
    Llama(llama::Llama),
}

impl Decoder {
    /// Initialize the selected architecture from scratch.
    pub fn new(cfg: Config, device: &Device) -> Result<Self> {
        cfg.validate()?;
        Self::build(cfg, &Weights::random(device))
    }
    fn build(c: Config, w: &Weights) -> Result<Self> {
        Ok(if c.kv_heads.is_some() {
            Self::Llama(llama::Llama::build(c, w)?)
        } else {
            Self::Gpt(Gpt::build(c, w)?)
        })
    }
    /// Load either versioned artifact after validating its metadata.
    pub fn load(bytes: &[u8], device: &Device) -> Result<Self> {
        let (c, w) = Weights::open(bytes, device)?;
        Self::build(c, &w)
    }
    /// Export the architecture-specific SafeTensors payload.
    pub fn export(&self) -> Result<Vec<u8>> {
        match self {
            Self::Gpt(m) => m.export(),
            Self::Llama(m) => m.export(),
        }
    }
    /// Return the effective architecture and dimensions.
    pub fn config(&self) -> Config {
        match self {
            Self::Gpt(m) => m.config(),
            Self::Llama(m) => m.config(),
        }
    }
    /// Return FP32 logits [batch,time,vocabulary].
    pub fn forward(&self, ids: &[i32], batch: usize, time: usize) -> Result<Tensor<3>> {
        self.forward_with_precision(ids, batch, time, Precision::Fp32)
    }
    /// Recompute the full prefix without a cache, returning FP32 logits
    /// [batch, 1, vocabulary] for its final position only.
    pub fn forward_last(&self, ids: &[i32], batch: usize, time: usize) -> Result<Tensor<3>> {
        match self {
            Self::Gpt(m) => m.run(ids, batch, time, Precision::Fp32, &mut (), (None, true)),
            Self::Llama(m) => m.run(ids, batch, time, &mut (), (None, true)),
        }
    }

    /// Llama currently supports FP32 only.
    pub fn forward_with_precision(
        &self,
        ids: &[i32],
        batch: usize,
        time: usize,
        p: Precision,
    ) -> Result<Tensor<3>> {
        match self {
            Self::Gpt(m) => m.forward_with_precision(ids, batch, time, p),
            Self::Llama(m) => {
                ensure!(p == Precision::Fp32, "Llama requires FP32");
                m.forward(ids, batch, time)
            }
        }
    }
}
