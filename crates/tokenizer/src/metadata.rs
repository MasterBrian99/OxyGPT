//! Versioned tokenizer metadata and shared tokenizer contract constants.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Version of the tokenizer metadata JSON schema.
pub const TOKENIZER_METADATA_FORMAT_VERSION: u32 = 1;

/// Initial vocabulary target from the roadmap.
pub const DEFAULT_VOCAB_SIZE: usize = 4096;

/// Minimum merge frequency used by the project tokenizer configuration.
pub const DEFAULT_MIN_FREQUENCY: u64 = 2;

/// Required special tokens, in trainer declaration order.
pub const SPECIAL_TOKENS: [&str; 4] = ["<pad>", "<unk>", "<bos>", "<eos>"];

/// Tokenizer library version pinned in both Rust and Python.
pub const TOKENIZERS_LIBRARY_VERSION: &str = "0.22.2";

/// Serializable metadata written beside `tokenizer.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TokenizerMetadata {
    /// Metadata schema version.
    pub format_version: u32,
    /// Producer identifier.
    pub tool: String,
    /// Operation that created the artifact.
    pub operation: String,
    /// Tokenizer artifact identity.
    pub tokenizer: TokenizerArtifactMetadata,
    /// Model and pipeline configuration.
    pub model: ModelMetadata,
    /// Actual special-token name to ID mapping loaded from the trained artifact.
    pub special_tokens: BTreeMap<String, u32>,
    /// Complete token-string to ID vocabulary mapping loaded from the artifact.
    pub vocabulary: BTreeMap<String, u32>,
    /// Byte-level fallback alphabet coverage.
    pub byte_alphabet: ByteAlphabetMetadata,
    /// Training corpus identity and counts.
    pub training: TrainingCorpusMetadata,
}

/// Identity of the saved `tokenizer.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TokenizerArtifactMetadata {
    /// Artifact file name relative to the metadata file.
    pub file: String,
    /// Version field embedded in tokenizer.json (for example `1.0`).
    pub schema_version: String,
    /// Serialized artifact size in bytes.
    pub bytes: u64,
    /// Lowercase hex SHA-256 of the complete serialized artifact.
    pub sha256: String,
}

/// Configuration of the trained tokenizer pipeline.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelMetadata {
    /// Model architecture name.
    pub algorithm: String,
    /// Pre-tokenizer name.
    pub pretokenizer: String,
    /// Normalizer name, or `none`.
    pub normalizer: String,
    /// Decoder name.
    pub decoder: String,
    /// Post-processor name, or `none`.
    pub post_processor: String,
    /// Whether ByteLevel inserts a prefix space.
    pub add_prefix_space: bool,
    /// Whether ByteLevel trims offsets.
    pub trim_offsets: bool,
    /// Whether ByteLevel applies the GPT-2 splitting regex.
    pub use_regex: bool,
    /// Whether BPE byte fallback is enabled (not needed with full byte alphabet).
    pub byte_fallback: bool,
    /// Configured BPE unknown-token entry.
    pub unk_token: String,
    /// Requested maximum vocabulary size.
    pub vocab_size_target: usize,
    /// Actual vocabulary size read back from the saved artifact.
    pub vocab_size_actual: usize,
    /// Minimum merge frequency.
    pub min_frequency: u64,
    /// Pinned Hugging Face Tokenizers library version.
    pub tokenizers_version: String,
}

/// Verification of the reversible full-byte alphabet.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ByteAlphabetMetadata {
    /// Number of single-byte symbols in the byte-level alphabet.
    pub size: usize,
    /// Every byte-level alphabet symbol exists as a single token in the vocabulary.
    pub all_single_byte_tokens_present: bool,
}

/// Training split provenance and counts.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrainingCorpusMetadata {
    /// Source path as supplied when training.
    pub source: String,
    /// Lowercase hex SHA-256 of the complete source file read.
    pub source_sha256: String,
    /// Raw source file bytes read.
    pub source_bytes: u64,
    /// Number of training stories fitted.
    pub records: u64,
    /// Total UTF-8 bytes of training story text.
    pub story_bytes: u64,
    /// Split usage statement.
    pub split_policy: String,
}

/// Compute lowercase hex SHA-256 of bytes.
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    hex::encode(Sha256::digest(bytes))
}
