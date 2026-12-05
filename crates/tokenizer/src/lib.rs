//! Byte-level BPE tokenizer training, artifact validation, encode/decode, and metrics.
//!
//! The crate uses Hugging Face Tokenizers with a pinned version matching the
//! Python package. Training streams normalized training-split JSONL records so
//! validation data is never required or read during fitting.

pub mod error;
pub mod jsonl;
pub mod measure;
pub mod metadata;
pub mod tokenizer;
pub mod train;

pub use error::TokenizerError;
pub use measure::{MEASUREMENT_FORMAT_VERSION, MeasureOptions, MeasurementReport, measure_source};
pub use metadata::{
    DEFAULT_MIN_FREQUENCY, DEFAULT_VOCAB_SIZE, SPECIAL_TOKENS, TOKENIZER_METADATA_FORMAT_VERSION,
    TOKENIZERS_LIBRARY_VERSION, TokenizerMetadata,
};
pub use tokenizer::{EncodeOptions, EncodedText, LoadedDecodeStream, LoadedTokenizer};
pub use train::{MINIMUM_VOCAB_SIZE, TrainOptions, train_from_jsonl};

/// Compute the lowercase hex SHA-256 of a complete file.
pub fn sha256_file(path: &std::path::Path) -> Result<String, TokenizerError> {
    let bytes = std::fs::read(path).map_err(|error| TokenizerError::Io {
        path: path.to_path_buf(),
        source: error,
    })?;
    Ok(metadata::sha256_hex(&bytes))
}
