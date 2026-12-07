//! Trainable bigram language model, deterministic generation, and checkpoints.
//!
//! Phase 4 validates the end-to-end learning pipeline without transformer
//! complexity: the model maps each previous token to a `V`-way next-token logit
//! vector, trains with mean cross-entropy and plain SGD, generates greedy or
//! seeded samples, and saves versioned checkpoints with SHA-256 validation.

pub mod checkpoint;
pub mod error;
pub mod model;
pub mod sampling;
pub mod train;

pub use checkpoint::{
    CHECKPOINT_BYTE_ORDER, CHECKPOINT_DTYPE, CHECKPOINT_FORMAT_VERSION, CHECKPOINT_MAGIC,
    CHECKSUM_BYTES, CheckpointInfo, MAX_HEADER_BYTES, inspect_checkpoint, load_checkpoint,
    load_checkpoint_with_info, save_checkpoint,
};
pub use error::BigramError;
pub use model::{BIGRAM_ARCHITECTURE, BigramModel, MAX_VOCAB_SIZE, MIN_VOCAB_SIZE};
pub use sampling::{GenerateOptions, SplitMix64, generate};
pub use train::{
    EvalOptions, EvalReport, TrainOptions, TrainReport, evaluate_fixed_windows, train_on_reader,
};
