//! Deterministic seeded training-window sampling and fixed evaluation windows.
//!
//! The sampler uses an explicit SplitMix64 generator and unbiased rejection
//! sampling so the sequence is reproducible across platforms and languages.

use crate::error::ShardError;
use crate::reader::{Batch, Split, SplitReader, Window};

const SPLITMIX_INCREMENT: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_MULTIPLIER_1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_MULTIPLIER_2: u64 = 0x94D0_49BB_1331_11EB;

/// A deterministic SplitMix64 stream.
#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(SPLITMIX_INCREMENT);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_MULTIPLIER_1);
        value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_MULTIPLIER_2);
        value ^ (value >> 31)
    }

    fn uniform_below(&mut self, bound: u64) -> u64 {
        debug_assert!(bound > 0);
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let value = self.next_u64();
            if value >= threshold {
                return value % bound;
            }
        }
    }
}

/// Deterministic seeded sampler over uniform eligible training windows.
///
/// Each eligible start in every shard is equally likely. Sampling first chooses
/// a shard weighted by its eligible-window count, then chooses a starting token
/// uniformly inside that shard. Windows never cross shard boundaries.
#[derive(Debug, Clone)]
pub struct TrainingSampler {
    split: Split,
    context_length: usize,
    seed: u64,
    shard_tokens: Vec<u64>,
    window_counts: Vec<u64>,
    cumulative_windows: Vec<u64>,
    total_windows: u64,
    rng: SplitMix64,
}

impl TrainingSampler {
    /// Create a sampler for one split and context length.
    pub fn new(
        split: &SplitReader<'_>,
        context_length: usize,
        seed: u64,
    ) -> Result<Self, ShardError> {
        if context_length == 0 {
            return Err(ShardError::InvalidArgument(
                "context_length must be at least 1".to_string(),
            ));
        }
        let context = u64::try_from(context_length).map_err(|_| {
            ShardError::InvalidArgument(format!(
                "context_length {context_length} does not fit in u64"
            ))
        })?;
        let mut shard_tokens = Vec::with_capacity(split.shard_count());
        let mut window_counts = Vec::with_capacity(split.shard_count());
        let mut cumulative_windows = Vec::with_capacity(split.shard_count());
        let mut total_windows = 0u64;
        for entry in &split.manifest().shards {
            let count = entry.tokens.saturating_sub(context);
            shard_tokens.push(entry.tokens);
            window_counts.push(count);
            total_windows = total_windows.checked_add(count).ok_or_else(|| {
                ShardError::InvalidArgument("eligible window count overflows u64".to_string())
            })?;
            cumulative_windows.push(total_windows);
        }
        if total_windows == 0 {
            return Err(ShardError::NoEligibleWindows {
                split: split.split().as_str().to_string(),
                context_length,
            });
        }
        Ok(Self {
            split: split.split(),
            context_length,
            seed,
            shard_tokens,
            window_counts,
            cumulative_windows,
            total_windows,
            rng: SplitMix64::new(seed),
        })
    }

    /// Split this sampler draws from.
    pub fn split(&self) -> Split {
        self.split
    }

    /// Seed used to initialize the generator.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Current SplitMix64 state after all draws, including rejection sampling.
    pub fn rng_state(&self) -> u64 {
        self.rng.state
    }

    /// Resume sampling after validating the original manifest and context length.
    pub fn restore_rng_state(&mut self, state: u64) {
        self.rng.state = state;
    }

    /// Context length `T` for sampled windows.
    pub fn context_length(&self) -> usize {
        self.context_length
    }

    /// Total number of eligible training windows across the split.
    pub fn total_windows(&self) -> u64 {
        self.total_windows
    }

    /// Draw the next deterministic training window.
    pub fn next_window(&mut self) -> Window {
        let target = self.rng.uniform_below(self.total_windows);
        let shard = self
            .cumulative_windows
            .partition_point(|&cumulative| cumulative <= target);
        let count = self.window_counts[shard];
        let start = self.rng.uniform_below(count);
        Window { shard, start }
    }

    /// Draw and load a deterministic training batch of shape `[B, T]`.
    pub fn next_batch(
        &mut self,
        split: &SplitReader<'_>,
        batch_size: usize,
    ) -> Result<Batch, ShardError> {
        if batch_size == 0 {
            return Err(ShardError::InvalidArgument(
                "batch_size must be at least 1".to_string(),
            ));
        }
        if split.split() != self.split {
            return Err(ShardError::InvalidArgument(format!(
                "sampler was created for split {} but batch requested from {}",
                self.split.as_str(),
                split.split().as_str()
            )));
        }
        if split.shard_count() != self.shard_tokens.len()
            || split
                .manifest()
                .shards
                .iter()
                .zip(&self.shard_tokens)
                .any(|(entry, &tokens)| entry.tokens != tokens)
        {
            return Err(ShardError::InvalidArgument(
                "sampler layout does not match the supplied split".to_string(),
            ));
        }
        let mut windows = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            windows.push(self.next_window());
        }
        split.batch(&windows, self.context_length)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_matches_reference_sequence() {
        let mut rng = SplitMix64::new(0);
        assert_eq!(rng.next_u64(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(rng.next_u64(), 0x6E78_9E6A_A1B9_65F4);
        assert_eq!(rng.next_u64(), 0x06C4_5D18_8009_454F);
    }
}
