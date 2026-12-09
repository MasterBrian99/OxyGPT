//! Dependency-light decoder inference: validated portable bundles and autoregressive
//! text generation with deterministic sampling.

pub mod bundle;
pub mod generation;

pub use bundle::{BundleMetadata, LoadedBundle, TokenizerIdentity, load_bundle};
pub use generation::{
    DEFAULT_MAX_NEW_TOKENS, GenerateOptions, Generation, SplitMix64, StopReason, generate,
    generate_streaming, generate_with_cache,
};
