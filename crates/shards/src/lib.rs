//! Versioned binary token shards, validated memory-mapped access, and samplers.
//!
//! Format version 1 stores little-endian unsigned 16-bit token IDs in separate
//! train and validation shards. Stories are terminated by `<eos>` and packed
//! contiguously; baseline cross-story attention is allowed. Every loader window
//! contains `T + 1` valid tokens and remains within one shard so inputs and
//! shifted targets are always well-defined.

pub mod error;
pub mod manifest;
pub mod reader;
pub mod sampler;
pub mod writer;

pub use error::ShardError;
pub use manifest::{
    EncodingDescriptor, REQUIRED_SPECIAL_TOKENS, SHARD_BOUNDARY_POLICY, SHARD_MANIFEST_FILE,
    SHARD_MANIFEST_FORMAT_VERSION, ShardEntry, ShardManifest, SourceIdentity, SplitManifest,
    Splits, TOKEN_BYTE_ORDER, TOKEN_BYTES_PER_ID, TOKEN_DTYPE, TokenizerIdentity,
};
pub use reader::{
    Batch, FixedWindows, OpenOptions, ShardSet, Split, SplitReader, Window, WindowSample,
    verify_processed_directory,
};
pub use sampler::TrainingSampler;
pub use writer::{DEFAULT_SHARD_TARGET_TOKENS, ShardOptions, write_shards};
