//! Typed errors for token shard preparation, validation, loading, and sampling.

use std::io;
use std::path::PathBuf;

use oxygpt_tokenizer::TokenizerError;

/// Error returned by shard operations.
#[derive(Debug, thiserror::Error)]
pub enum ShardError {
    /// A filesystem operation failed at a specific path.
    #[error("I/O error at {path}: {source}")]
    Io {
        /// Path associated with the failed operation.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: io::Error,
    },
    /// A command-line or API argument was invalid.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    /// An output path already exists and replacement was not requested.
    #[error("output file already exists: {path}")]
    OutputExists {
        /// Existing output path.
        path: PathBuf,
    },
    /// Writing or publishing output failed.
    #[error("failed to write output {path}: {source}")]
    Output {
        /// Output path being written.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: io::Error,
    },
    /// A shard manifest failed schema or consistency validation.
    #[error("invalid shard manifest {path}: {message}")]
    InvalidManifest {
        /// Manifest path.
        path: PathBuf,
        /// Contract violation description.
        message: String,
    },
    /// A shard file failed size, naming, or content validation.
    #[error("invalid shard file {path}: {message}")]
    InvalidShard {
        /// Shard path.
        path: PathBuf,
        /// Contract violation description.
        message: String,
    },
    /// A shard file checksum did not match its manifest entry.
    #[error("checksum mismatch for shard {path}: manifest {expected}, actual {actual}")]
    ChecksumMismatch {
        /// Shard path.
        path: PathBuf,
        /// Checksum recorded in the manifest.
        expected: String,
        /// Checksum measured from the file.
        actual: String,
    },
    /// A token ID in a shard is outside the manifest vocabulary.
    #[error(
        "invalid token id {id} at token position {position} in shard {path} (vocabulary size {vocab_size})"
    )]
    InvalidTokenId {
        /// Shard path.
        path: PathBuf,
        /// Zero-based token position within the shard.
        position: u64,
        /// Invalid token ID.
        id: u32,
        /// Vocabulary size from the manifest.
        vocab_size: usize,
    },
    /// A shard index does not exist in the selected split.
    #[error("shard index {shard} is out of range for split {split} ({shard_count} shards)")]
    ShardIndexOutOfBounds {
        /// Split name.
        split: String,
        /// Requested shard index.
        shard: usize,
        /// Number of shards in the split.
        shard_count: usize,
    },
    /// A token range extends beyond the selected shard.
    #[error(
        "token range [{start}, {start}+{length}) is out of bounds for split {split} shard {shard} ({shard_tokens} tokens)"
    )]
    TokenRangeOutOfBounds {
        /// Split name.
        split: String,
        /// Shard index.
        shard: usize,
        /// Requested starting token index.
        start: u64,
        /// Requested token count.
        length: u64,
        /// Actual shard token count.
        shard_tokens: u64,
    },
    /// A training/evaluation window does not contain `T + 1` valid tokens.
    #[error(
        "window start {start} with context length {context_length} is out of bounds for split {split} shard {shard} ({shard_tokens} tokens)"
    )]
    WindowOutOfBounds {
        /// Split name.
        split: String,
        /// Shard index.
        shard: usize,
        /// Requested starting token index.
        start: u64,
        /// Context length `T`.
        context_length: usize,
        /// Actual shard token count.
        shard_tokens: u64,
    },
    /// A split has no window containing `T + 1` tokens.
    #[error("no eligible windows in split {split} for context length {context_length}")]
    NoEligibleWindows {
        /// Split name.
        split: String,
        /// Requested context length.
        context_length: usize,
    },
    /// A JSONL source contained no usable stories.
    #[error("source contains no stories: {path}")]
    EmptySource {
        /// Offending source path.
        path: PathBuf,
    },
    /// Serialization or parsing of manifest JSON failed.
    #[error("JSON error for {context}: {message}")]
    Json {
        /// What was being serialized or parsed.
        context: String,
        /// Parser/serializer diagnostic.
        message: String,
    },
    /// The tokenizer library rejected an operation during shard preparation.
    #[error(transparent)]
    Tokenizer(#[from] TokenizerError),
}
