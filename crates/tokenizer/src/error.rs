//! Typed errors for tokenizer training, loading, encoding, decoding, and measurement.

use std::io;
use std::path::PathBuf;

/// Error returned by tokenizer operations.
#[derive(Debug, thiserror::Error)]
pub enum TokenizerError {
    /// A filesystem operation failed at a specific path.
    #[error("I/O error at {path}: {source}")]
    Io {
        /// Path associated with the failed operation.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: io::Error,
    },
    /// A normalized story JSONL line was syntactically invalid.
    #[error("invalid JSON in training/measurement source {path} at line {line}: {message}")]
    InvalidJsonLine {
        /// Source file.
        path: PathBuf,
        /// One-based line number.
        line: u64,
        /// Parser diagnostic.
        message: String,
    },
    /// A parsed JSONL record did not match the normalized story format.
    #[error("invalid story record in {path} at line {line}: {message}")]
    InvalidRecord {
        /// Source file.
        path: PathBuf,
        /// One-based line number.
        line: u64,
        /// Why the record was rejected.
        message: String,
    },
    /// The input contained no usable stories.
    #[error("input source contains no stories: {path}")]
    EmptyCorpus {
        /// Empty or header-only input path.
        path: PathBuf,
    },
    /// A command-line or API argument was invalid.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    /// An output file already exists and replacement was not requested.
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
    /// Serialization or parsing of artifact JSON failed.
    #[error("JSON error for {context}: {message}")]
    Json {
        /// What was being serialized or parsed.
        context: String,
        /// Parser/serializer diagnostic.
        message: String,
    },
    /// The underlying Hugging Face tokenizers library rejected an operation.
    #[error("tokenizer library error during {context}: {message}")]
    Library {
        /// Operation that failed.
        context: String,
        /// Library diagnostic.
        message: String,
    },
    /// A tokenizer artifact violated the project tokenizer contract.
    #[error("invalid tokenizer artifact {path}: {message}")]
    InvalidTokenizer {
        /// Offending artifact path.
        path: PathBuf,
        /// Contract violation description.
        message: String,
    },
    /// A token ID passed to decode does not exist in the tokenizer vocabulary.
    #[error("invalid token id {id} at position {position} (vocabulary size {vocab_size})")]
    InvalidTokenId {
        /// Index in the input ID sequence.
        position: usize,
        /// Invalid token ID.
        id: u32,
        /// Actual vocabulary size including added tokens.
        vocab_size: usize,
    },
}
