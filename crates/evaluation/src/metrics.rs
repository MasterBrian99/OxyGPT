//! Numerically stable token-weighted cross-entropy and normalized metrics.

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

/// Natural logarithm of two, used to convert NLL nats to bits.
pub const LN_2: f64 = std::f64::consts::LN_2;

/// Deterministic token-level negative log-likelihood metrics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LossMetrics {
    /// Number of fixed windows evaluated.
    pub windows: usize,
    /// Total valid target token positions counted across all windows.
    pub valid_tokens: u64,
    /// Total raw text bytes represented by the valid target tokens.
    pub text_bytes: u64,
    /// Total negative log-likelihood in natural-log units (nats).
    pub nll_nats: f64,
    /// Total negative log-likelihood in bits (`nll_nats / ln(2)`).
    pub nll_bits: f64,
    /// Mean negative log-likelihood per valid token (`nll_nats / valid_tokens`).
    pub loss: f64,
    /// Exponentiated mean negative log-likelihood per valid token.
    pub perplexity: f64,
    /// Bits per raw UTF-8 text byte, or `null` when no text bytes were counted.
    pub bits_per_byte: Option<f64>,
}

impl LossMetrics {
    /// Derive mean loss, perplexity, and bits per byte from exact totals.
    pub fn from_totals(
        windows: usize,
        valid_tokens: u64,
        text_bytes: u64,
        nll_nats: f64,
    ) -> Result<Self> {
        ensure!(windows > 0, "evaluation requires at least one window");
        ensure!(
            valid_tokens > 0,
            "evaluation requires at least one valid token"
        );
        ensure!(
            nll_nats.is_finite() && nll_nats >= 0.0,
            "invalid total negative log-likelihood {nll_nats}"
        );
        let loss = nll_nats / valid_tokens as f64;
        ensure!(loss.is_finite(), "nonfinite evaluation loss {loss}");
        let perplexity = loss.exp();
        ensure!(
            perplexity.is_finite(),
            "evaluation perplexity overflowed for loss {loss}"
        );
        let nll_bits = nll_nats / LN_2;
        let bits_per_byte = if text_bytes > 0 {
            let value = nll_bits / text_bytes as f64;
            ensure!(value.is_finite(), "nonfinite bits per byte for loss {loss}");
            Some(value)
        } else {
            None
        };
        Ok(Self {
            windows,
            valid_tokens,
            text_bytes,
            nll_nats,
            nll_bits,
            loss,
            perplexity,
            bits_per_byte,
        })
    }
}

/// Sum per-token negative log-likelihood in float64 from row-major float32 logits.
///
/// `logits` has shape `[targets.len(), vocab_size]`. Each row is reduced with a
/// max-subtracted log-sum-exp in float64 for numerical stability. Targets must
/// be valid token IDs and every logit must be finite.
pub fn cross_entropy_sum(logits: &[f32], targets: &[u16], vocab_size: usize) -> Result<f64> {
    ensure!(vocab_size > 0, "vocabulary size must be positive");
    ensure!(
        !targets.is_empty(),
        "cross entropy requires at least one target"
    );
    let expected = targets
        .len()
        .checked_mul(vocab_size)
        .ok_or_else(|| anyhow::anyhow!("logit tensor size overflow"))?;
    ensure!(
        logits.len() == expected,
        "logits length {} does not match {} targets x {} vocabulary",
        logits.len(),
        targets.len(),
        vocab_size
    );
    let mut total = 0.0f64;
    for (row, &target) in targets.iter().enumerate() {
        let target_index = usize::from(target);
        ensure!(
            target_index < vocab_size,
            "target {target} at position {row} is outside vocabulary size {vocab_size}"
        );
        let values = &logits[row * vocab_size..(row + 1) * vocab_size];
        ensure!(
            values.iter().all(|value| value.is_finite()),
            "nonfinite model logits at position {row}"
        );
        let maximum = values
            .iter()
            .map(|&value| f64::from(value))
            .fold(f64::NEG_INFINITY, f64::max);
        let mut sum_exp = 0.0f64;
        for &value in values {
            sum_exp += (f64::from(value) - maximum).exp();
        }
        ensure!(
            sum_exp.is_finite() && sum_exp > 0.0,
            "invalid softmax denominator at position {row}"
        );
        let log_sum_exp = maximum + sum_exp.ln();
        let nll = log_sum_exp - f64::from(values[target_index]);
        ensure!(
            nll.is_finite() && nll >= -1e-9,
            "invalid negative log-likelihood {nll} at position {row}"
        );
        total += nll.max(0.0);
    }
    ensure!(total.is_finite(), "nonfinite cross-entropy total {total}");
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_cross_entropy_matches_hand_values() {
        let logits = [0.0f32, 0.0];
        let nll = cross_entropy_sum(&logits, &[0], 2).unwrap();
        assert!((nll - 2.0f64.ln()).abs() < 1e-12);

        let logits = [1000.0f32, 999.0, -1000.0];
        let nll = cross_entropy_sum(&logits, &[0], 3).unwrap();
        let expected = (1.0 + (-1.0f64).exp() + (-2000.0f64).exp()).ln();
        assert!((nll - expected).abs() < 1e-12);

        let nll = cross_entropy_sum(&[1.0, 2.0, 3.0, 4.0], &[0, 1], 2).unwrap();
        let first = 1.0 + (1.0 + (-1.0f64).exp()).ln();
        let second = (1.0 + (-1.0f64).exp()).ln();
        assert!((nll - first - second).abs() < 1e-12);
    }

    #[test]
    fn rejects_malformed_logits_targets_and_nonfinite_values() {
        assert!(cross_entropy_sum(&[], &[], 2).is_err());
        assert!(cross_entropy_sum(&[0.0], &[0], 0).is_err());
        assert!(cross_entropy_sum(&[0.0], &[0, 1], 2).is_err());
        assert!(cross_entropy_sum(&[0.0, 0.0], &[2], 2).is_err());
        assert!(cross_entropy_sum(&[f32::NAN, 0.0], &[0], 2).is_err());
        assert!(cross_entropy_sum(&[f32::INFINITY, 0.0], &[0], 2).is_err());
    }

    #[test]
    fn derives_loss_perplexity_and_bits_per_byte() {
        let metrics = LossMetrics::from_totals(2, 4, 16, 4.0 * 2.0f64.ln()).unwrap();
        assert_eq!(metrics.windows, 2);
        assert_eq!(metrics.valid_tokens, 4);
        assert_eq!(metrics.text_bytes, 16);
        assert!((metrics.loss - 2.0f64.ln()).abs() < 1e-12);
        assert!((metrics.perplexity - 2.0).abs() < 1e-12);
        let nll_bits = 4.0;
        assert!((metrics.nll_bits - nll_bits).abs() < 1e-12);
        assert!((metrics.bits_per_byte.unwrap() - 0.25).abs() < 1e-12);

        let no_bytes = LossMetrics::from_totals(1, 1, 0, 1.0).unwrap();
        assert_eq!(no_bytes.bits_per_byte, None);
        assert!(LossMetrics::from_totals(0, 1, 1, 1.0).is_err());
        assert!(LossMetrics::from_totals(1, 0, 1, 1.0).is_err());
        assert!(LossMetrics::from_totals(1, 1, 1, f64::NAN).is_err());
        assert!(LossMetrics::from_totals(1, 1, 1, -1.0).is_err());
        assert!(LossMetrics::from_totals(1, 1, 1, 1e9).is_err());
    }
}
