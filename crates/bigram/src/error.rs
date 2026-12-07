//! Typed errors for bigram modeling, training, generation, and checkpoints.

use std::io;
use std::path::PathBuf;

use oxygpt_shards::ShardError;

/// Error returned by bigram operations.
#[derive(Debug, thiserror::Error)]
pub enum BigramError {
    /// A filesystem operation failed at a specific path.
    #[error("I/O error at {path}: {source}")]
    Io {
        /// Path associated with the failed operation.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: io::Error,
    },
    /// A configuration, argument, or batch was invalid.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    /// An output checkpoint already exists and replacement was not requested.
    #[error("output file already exists: {path}")]
    OutputExists {
        /// Existing output path.
        path: PathBuf,
    },
    /// Writing or publishing a checkpoint failed.
    #[error("failed to write output {path}: {source}")]
    Output {
        /// Output path being written.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: io::Error,
    },
    /// A token ID passed to the model or generator is outside the vocabulary.
    #[error(
        "invalid {context} token id {id} at position {position} (vocabulary size {vocab_size})"
    )]
    InvalidTokenId {
        /// Which input (for example `input`, `target`, or `start`) was invalid.
        context: String,
        /// Position within the token sequence.
        position: usize,
        /// Invalid token ID.
        id: u32,
        /// Model vocabulary size.
        vocab_size: usize,
    },
    /// A computed loss, gradient update, or weight became non-finite.
    #[error("non-finite value encountered: {0}")]
    NonFinite(String),
    /// A checkpoint violated the versioned file contract.
    #[error("invalid bigram checkpoint {path}: {message}")]
    InvalidCheckpoint {
        /// Offending checkpoint path.
        path: PathBuf,
        /// Contract violation description.
        message: String,
    },
    /// A checkpoint's trailing SHA-256 digest did not match its contents.
    #[error("checksum mismatch for checkpoint {path}: expected {expected}, actual {actual}")]
    ChecksumMismatch {
        /// Checkpoint path.
        path: PathBuf,
        /// Digest stored in the checkpoint trailer.
        expected: String,
        /// Digest measured from the payload.
        actual: String,
    },
    /// The token shard library rejected a training or evaluation operation.
    #[error(transparent)]
    Shard(#[from] ShardError),
}
