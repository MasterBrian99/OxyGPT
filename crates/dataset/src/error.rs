//! Typed errors for dataset discovery, inspection, and normalization.

use std::io;
use std::path::PathBuf;

/// Error returned by the dataset inspector and normalizer.
#[derive(Debug, thiserror::Error)]
pub enum DatasetError {
    /// A filesystem operation failed at a specific path.
    #[error("I/O error at {path}: {source}")]
    Io {
        /// Path associated with the failed operation.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: io::Error,
    },
    /// The source path or its layout is not a supported dataset format.
    #[error("unsupported dataset input at {path}: {reason}")]
    Unsupported {
        /// Offending path.
        path: PathBuf,
        /// Why the input is not supported.
        reason: String,
    },
    /// A JSON file was syntactically invalid, truncated, or not a JSON array.
    #[error("invalid JSON dataset file {path}: {message}")]
    InvalidJson {
        /// Offending file.
        path: PathBuf,
        /// Parser diagnostic with line and column when available.
        message: String,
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
    /// Writing or publishing normalized output failed.
    #[error("failed to write output {path}: {source}")]
    Output {
        /// Output path being written.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: io::Error,
    },
    /// The requested output directory lies inside the read-only source.
    #[error("output path {output} must not be inside read-only source {source_path}")]
    OutputInsideSource {
        /// Requested output path.
        output: PathBuf,
        /// Protected source path.
        source_path: PathBuf,
    },
}
