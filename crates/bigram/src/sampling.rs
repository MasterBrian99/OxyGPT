//! Deterministic greedy and seeded sampling from bigram distributions.
//!
//! Seeded sampling uses an explicit SplitMix64 stream and float64 inverse-CDF
//! arithmetic in ascending vocabulary order so Rust and Python reproduce the
//! same tokens for identical weights and seeds.

use crate::error::BigramError;
use crate::model::BigramModel;

const SPLITMIX_INCREMENT: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_MULTIPLIER_1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_MULTIPLIER_2: u64 = 0x94D0_49BB_1331_11EB;
const TWO_POW_53: f64 = 9_007_199_254_740_992.0;

/// Deterministic SplitMix64 generator shared with the shard sampler contract.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Create a generator from an unsigned 64-bit seed.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Draw the next 64-bit value.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(SPLITMIX_INCREMENT);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_MULTIPLIER_1);
        value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_MULTIPLIER_2);
        value ^ (value >> 31)
    }
}

/// Options for bigram autoregressive generation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GenerateOptions {
    /// Number of new tokens to generate (stopping early on EOS when configured).
    pub max_new_tokens: usize,
    /// Seed for categorical sampling; `None` selects greedy argmax.
    pub seed: Option<u64>,
    /// Sampling temperature in logit space, finite and strictly positive.
    pub temperature: f64,
    /// Optional EOS token ID that ends generation after being emitted.
    pub eos_token: Option<u16>,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: 32,
            seed: None,
            temperature: 1.0,
            eos_token: None,
        }
    }
}

/// Generate `max_new_tokens` tokens after `start_token`.
///
/// The returned sequence contains only newly generated tokens, not the start
/// token. With `seed = None` the highest-logit token is chosen at each step
/// (ties resolve to the lowest token ID). With a seed, the next token is drawn
/// from `softmax(logits / temperature)` using SplitMix64 and float64 inverse
/// CDF. If `eos_token` is emitted it is included as the final token.
pub fn generate(
    model: &BigramModel,
    start_token: u16,
    options: &GenerateOptions,
) -> Result<Vec<u16>, BigramError> {
    model.validate_token(start_token, "start", 0)?;
    if options.max_new_tokens == 0 {
        return Err(BigramError::InvalidArgument(
            "max_new_tokens must be at least 1".to_string(),
        ));
    }
    if !options.temperature.is_finite() || options.temperature <= 0.0 {
        return Err(BigramError::InvalidArgument(format!(
            "temperature must be finite and positive, got {}",
            options.temperature
        )));
    }
    if let Some(eos_token) = options.eos_token {
        model.validate_token(eos_token, "eos", 0)?;
    }

    let mut rng = options.seed.map(SplitMix64::new);
    let mut generated = Vec::with_capacity(options.max_new_tokens);
    let mut current = start_token;
    for _ in 0..options.max_new_tokens {
        let logits = model.logits(current)?;
        let next = match rng.as_mut() {
            Some(rng) => sample_categorical(logits, rng, options.temperature),
            None => greedy(logits),
        };
        generated.push(next);
        if options.eos_token == Some(next) {
            break;
        }
        current = next;
    }
    Ok(generated)
}

fn greedy(logits: &[f32]) -> u16 {
    let mut best_index = 0usize;
    let mut best_value = logits[0];
    for (index, &value) in logits.iter().enumerate().skip(1) {
        if value > best_value {
            best_value = value;
            best_index = index;
        }
    }
    u16::try_from(best_index).unwrap_or(u16::MAX)
}

fn sample_categorical(logits: &[f32], rng: &mut SplitMix64, temperature: f64) -> u16 {
    let mut max_scaled = f64::NEG_INFINITY;
    for &weight in logits {
        let scaled = f64::from(weight) / temperature;
        if scaled > max_scaled {
            max_scaled = scaled;
        }
    }
    let mut exp_values = Vec::with_capacity(logits.len());
    let mut sum_exp = 0.0;
    for &weight in logits {
        let value = (f64::from(weight) / temperature - max_scaled).exp();
        exp_values.push(value);
        sum_exp += value;
    }
    let unit = ((rng.next_u64() >> 11) as f64) * (1.0 / TWO_POW_53);
    let target = unit * sum_exp;
    let mut cumulative = 0.0;
    for (index, &value) in exp_values.iter().enumerate() {
        cumulative += value;
        if cumulative > target {
            return u16::try_from(index).unwrap_or(u16::MAX);
        }
    }
    u16::try_from(logits.len() - 1).unwrap_or(u16::MAX)
}
