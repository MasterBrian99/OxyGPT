//! Local TinyStories dataset discovery, streaming inspection, and normalization.
//!
//! The library never modifies raw source files. Inspection streams records one
//! at a time, hashes each complete source file, and returns a serializable
//! machine-readable report. Normalization performs a deterministic hash-based
//! story-level holdout and writes explicit exclusion accounting.

pub mod discover;
pub mod error;
pub mod inspect;
pub mod normalize;
pub mod stream;

pub use discover::{ArchiveInfo, SourceKind, SourceLayout, discover_source};
pub use error::DatasetError;
pub use inspect::{InspectionReport, inspect_source};
pub use normalize::{NormalizationReport, NormalizeOptions, normalize_source};
