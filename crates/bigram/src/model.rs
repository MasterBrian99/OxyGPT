//! Trainable token-to-next-token bigram language model.
//!
//! The model has one logit vector per possible previous token: a dense
//! `[V, V]` float32 matrix `W` where `logits[x] = W[x]` and the next-token
//! distribution is `softmax(W[x])`. It is deliberately simple so the data
//! loading, shifted-target, loss, optimization, sampling, and checkpoint paths
//! can be verified before the transformer phases.

use crate::error::BigramError;

/// Minimum supported vocabulary size.
pub const MIN_VOCAB_SIZE: usize = 1;
/// Maximum supported vocabulary size (matches `uint16` token storage).
pub const MAX_VOCAB_SIZE: usize = 65_536;
/// Checkpoint architecture identifier.
pub const BIGRAM_ARCHITECTURE: &str = "bigram";

/// Dense bigram weights of shape `[vocab_size, vocab_size]` in row-major order.
#[derive(Debug, Clone, PartialEq)]
pub struct BigramModel {
    vocab_size: usize,
    weights: Vec<f32>,
}

impl BigramModel {
    /// Create a zero-initialized model.
    ///
    /// Zero initialization is deterministic and gives a uniform initial next
    /// token distribution with cross-entropy `ln(vocab_size)`. Each output
    /// column still receives a distinct gradient, so SGD breaks symmetry
    /// immediately.
    pub fn new(vocab_size: usize) -> Result<Self, BigramError> {
        validate_vocab_size(vocab_size)?;
        let parameter_count = parameter_count(vocab_size)?;
        Ok(Self {
            vocab_size,
            weights: vec![0.0; parameter_count],
        })
    }

    /// Construct a model from explicit row-major weights.
    pub fn from_weights(vocab_size: usize, weights: Vec<f32>) -> Result<Self, BigramError> {
        validate_vocab_size(vocab_size)?;
        let expected = parameter_count(vocab_size)?;
        if weights.len() != expected {
            return Err(BigramError::InvalidArgument(format!(
                "weights length {} does not match vocab_size^2 = {expected}",
                weights.len()
            )));
        }
        if let Some((position, &value)) = weights
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(BigramError::NonFinite(format!(
                "weight at flat index {position} is {value}"
            )));
        }
        Ok(Self {
            vocab_size,
            weights,
        })
    }

    /// Vocabulary size `V`.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Number of scalar parameters `V * V`.
    pub fn parameter_count(&self) -> usize {
        self.weights.len()
    }

    /// Read-only row-major weights of shape `[V, V]`.
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// Logits for the next token after `token_id`, with length `V`.
    pub fn logits(&self, token_id: u16) -> Result<&[f32], BigramError> {
        self.validate_token(token_id, "logits", 0)?;
        let start = usize::from(token_id) * self.vocab_size;
        Ok(&self.weights[start..start + self.vocab_size])
    }

    /// Sum of negative log-likelihoods and the number of token pairs.
    ///
    /// Inputs and targets must have equal positive length, every token must be
    /// within the vocabulary, and `targets[i]` is the next token after
    /// `inputs[i]`. Loss is computed in float64 from float32 weights with a
    /// numerically stable log-sum-exp per active input row.
    pub fn nll_sum(&self, inputs: &[u16], targets: &[u16]) -> Result<(f64, usize), BigramError> {
        validate_pairs(inputs, targets, self.vocab_size)?;
        let pairs = sorted_pairs(inputs, targets);
        let mut total_loss = 0.0;
        let mut index = 0;
        while index < pairs.len() {
            let row_token = pairs[index].0;
            let start = index;
            while index < pairs.len() && pairs[index].0 == row_token {
                index += 1;
            }
            let group = &pairs[start..index];
            let row = self.row(row_token);
            let max_logit = row
                .iter()
                .map(|&weight| f64::from(weight))
                .fold(f64::NEG_INFINITY, f64::max);
            let sum_exp: f64 = row
                .iter()
                .map(|&weight| (f64::from(weight) - max_logit).exp())
                .sum();
            let log_z = max_logit + sum_exp.ln();
            let mut target_logit = 0.0;
            let mut run_start = 0;
            while run_start < group.len() {
                let target = group[run_start].1;
                let mut run_end = run_start + 1;
                while run_end < group.len() && group[run_end].1 == target {
                    run_end += 1;
                }
                let count = (run_end - run_start) as f64;
                target_logit += count * f64::from(row[usize::from(target)]);
                run_start = run_end;
            }
            total_loss += (group.len() as f64) * log_z - target_logit;
        }
        Ok((total_loss, pairs.len()))
    }

    /// Mean cross-entropy loss over the supplied shifted token pairs.
    pub fn cross_entropy_loss(&self, inputs: &[u16], targets: &[u16]) -> Result<f64, BigramError> {
        let (sum, count) = self.nll_sum(inputs, targets)?;
        Ok(sum / count as f64)
    }

    /// Perform one SGD update on shifted input/target pairs and return the
    /// pre-update mean cross-entropy loss.
    ///
    /// For each active row `r`, with `n_r` occurrences and target counts
    /// `c_r[v]`, the loss contribution is
    /// `n_r * logsumexp(W[r]) - sum_v c_r[v] W[r][v]`, and the gradient is
    /// `(n_r * softmax(W[r]) - c_r) / N`. Only rows present in the batch are
    /// updated; inactive rows have zero gradient.
    pub fn train_step(
        &mut self,
        inputs: &[u16],
        targets: &[u16],
        learning_rate: f64,
    ) -> Result<f64, BigramError> {
        validate_learning_rate(learning_rate)?;
        validate_pairs(inputs, targets, self.vocab_size)?;
        let pairs = sorted_pairs(inputs, targets);
        let pair_count = pairs.len() as f64;
        let mut total_loss = 0.0;
        let mut exp_buffer = vec![0.0_f64; self.vocab_size];
        let mut updated_row = vec![0.0_f32; self.vocab_size];
        let mut target_runs: Vec<(usize, f64)> = Vec::new();
        let mut index = 0;
        while index < pairs.len() {
            let row_token = pairs[index].0;
            let start = index;
            while index < pairs.len() && pairs[index].0 == row_token {
                index += 1;
            }
            let group = &pairs[start..index];
            let row_offset = usize::from(row_token) * self.vocab_size;
            let row = &mut self.weights[row_offset..row_offset + self.vocab_size];

            let mut max_logit = f64::NEG_INFINITY;
            for &weight in row.iter() {
                let value = f64::from(weight);
                if value > max_logit {
                    max_logit = value;
                }
            }
            let mut sum_exp = 0.0;
            for (position, &weight) in row.iter().enumerate() {
                let value = (f64::from(weight) - max_logit).exp();
                exp_buffer[position] = value;
                sum_exp += value;
            }
            let log_z = max_logit + sum_exp.ln();

            target_runs.clear();
            let mut run_start = 0;
            while run_start < group.len() {
                let target = group[run_start].1;
                let mut run_end = run_start + 1;
                while run_end < group.len() && group[run_end].1 == target {
                    run_end += 1;
                }
                target_runs.push((usize::from(target), (run_end - run_start) as f64));
                run_start = run_end;
            }
            let mut target_logit = 0.0;
            for &(target, count) in &target_runs {
                target_logit += count * f64::from(row[target]);
            }
            let row_count = group.len() as f64;
            total_loss += row_count * log_z - target_logit;
            if !total_loss.is_finite() {
                return Err(BigramError::NonFinite(format!(
                    "cross-entropy loss became {total_loss}"
                )));
            }

            let factor = learning_rate * row_count / pair_count;
            let target_scale = learning_rate / pair_count;
            let mut run_index = 0;
            for position in 0..self.vocab_size {
                let old = f64::from(row[position]);
                let mut updated = old - factor * (exp_buffer[position] / sum_exp);
                if run_index < target_runs.len() && target_runs[run_index].0 == position {
                    updated += target_scale * target_runs[run_index].1;
                    run_index += 1;
                }
                let updated_f32 = updated as f32;
                if !updated.is_finite() || !updated_f32.is_finite() {
                    return Err(BigramError::NonFinite(format!(
                        "updated weight for row {row_token}, column {position} became {updated}"
                    )));
                }
                updated_row[position] = updated_f32;
            }
            row.copy_from_slice(&updated_row);
        }
        Ok(total_loss / pair_count)
    }

    pub(crate) fn validate_token(
        &self,
        token_id: u16,
        context: &str,
        position: usize,
    ) -> Result<(), BigramError> {
        if usize::from(token_id) >= self.vocab_size {
            return Err(BigramError::InvalidTokenId {
                context: context.to_string(),
                position,
                id: u32::from(token_id),
                vocab_size: self.vocab_size,
            });
        }
        Ok(())
    }

    fn row(&self, token_id: u16) -> &[f32] {
        let start = usize::from(token_id) * self.vocab_size;
        &self.weights[start..start + self.vocab_size]
    }
}

pub(crate) fn validate_vocab_size(vocab_size: usize) -> Result<(), BigramError> {
    if !(MIN_VOCAB_SIZE..=MAX_VOCAB_SIZE).contains(&vocab_size) {
        return Err(BigramError::InvalidArgument(format!(
            "vocab_size {vocab_size} is outside supported range {MIN_VOCAB_SIZE}..={MAX_VOCAB_SIZE}"
        )));
    }
    Ok(())
}

pub(crate) fn validate_learning_rate(learning_rate: f64) -> Result<(), BigramError> {
    if !learning_rate.is_finite() || learning_rate <= 0.0 {
        return Err(BigramError::InvalidArgument(format!(
            "learning_rate must be finite and positive, got {learning_rate}"
        )));
    }
    Ok(())
}

fn parameter_count(vocab_size: usize) -> Result<usize, BigramError> {
    vocab_size.checked_mul(vocab_size).ok_or_else(|| {
        BigramError::InvalidArgument(format!(
            "parameter count for vocab_size {vocab_size} overflows usize"
        ))
    })
}

fn validate_pairs(inputs: &[u16], targets: &[u16], vocab_size: usize) -> Result<(), BigramError> {
    if inputs.is_empty() {
        return Err(BigramError::InvalidArgument(
            "inputs must not be empty".to_string(),
        ));
    }
    if inputs.len() != targets.len() {
        return Err(BigramError::InvalidArgument(format!(
            "inputs length {} does not match targets length {}",
            inputs.len(),
            targets.len()
        )));
    }
    for (position, &token) in inputs.iter().enumerate() {
        if usize::from(token) >= vocab_size {
            return Err(BigramError::InvalidTokenId {
                context: "input".to_string(),
                position,
                id: u32::from(token),
                vocab_size,
            });
        }
    }
    for (position, &token) in targets.iter().enumerate() {
        if usize::from(token) >= vocab_size {
            return Err(BigramError::InvalidTokenId {
                context: "target".to_string(),
                position,
                id: u32::from(token),
                vocab_size,
            });
        }
    }
    Ok(())
}

fn sorted_pairs(inputs: &[u16], targets: &[u16]) -> Vec<(u16, u16)> {
    let mut pairs: Vec<(u16, u16)> = inputs
        .iter()
        .copied()
        .zip(targets.iter().copied())
        .collect();
    pairs.sort_unstable();
    pairs
}
