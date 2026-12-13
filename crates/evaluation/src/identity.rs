//! Model, dataset, and tokenizer identity records embedded in reports.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use oxygpt_inference::{LoadedBundle, TokenizerIdentity};
use oxygpt_shards::ShardManifest;
use serde::{Deserialize, Serialize};

use crate::context::{sha256_file, sha256_hex};

/// Loaded portable bundle identity and provenance needed to repeat an evaluation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleIdentity {
    /// Bundle directory path as supplied.
    pub path: String,
    /// SHA-256 of `model.safetensors` as verified by the loader.
    pub model_sha256: String,
    /// Size of `model.safetensors` in bytes.
    pub model_file_bytes: u64,
    /// SHA-256 of the bundle `checksums.json` file bytes.
    pub checksums_sha256: String,
    /// Training/export step recorded in metadata.
    pub step: usize,
    /// Architecture identifier recorded in metadata.
    pub architecture: String,
    /// Parameter count recorded in metadata.
    pub parameters: usize,
    /// Weight dtype recorded in metadata.
    pub dtype: String,
    /// Training dataset manifest digest recorded in metadata.
    pub dataset_manifest_sha256: String,
    /// Training token count recorded in metadata.
    pub training_tokens: u64,
    /// Git revision recorded in metadata.
    pub git_revision: String,
    /// Burn version recorded in metadata.
    pub burn: String,
    /// SafeTensors crate version recorded in metadata.
    pub safetensors: String,
    /// Tokenizer identity recorded in metadata.
    pub tokenizer: TokenizerIdentity,
}

impl BundleIdentity {
    /// Build identity from an already validated bundle directory.
    pub fn from_bundle(path: &Path, bundle: &LoadedBundle) -> Result<Self> {
        let model_file_bytes = fs::metadata(path.join("model.safetensors"))
            .with_context(|| format!("reading model metadata in {}", path.display()))?
            .len();
        let checksums_sha256 = sha256_file(&path.join("checksums.json"))
            .with_context(|| format!("hashing {}/checksums.json", path.display()))?;
        ensure!(
            model_file_bytes > 0,
            "model file in {} is empty",
            path.display()
        );
        let meta = &bundle.metadata;
        Ok(Self {
            path: path.to_string_lossy().to_string(),
            model_sha256: bundle.model_sha256.clone(),
            model_file_bytes,
            checksums_sha256,
            step: meta.step,
            architecture: meta.architecture.clone(),
            parameters: meta.parameters,
            dtype: meta.dtype.clone(),
            dataset_manifest_sha256: meta.dataset_manifest_sha256.clone(),
            training_tokens: meta.training_tokens,
            git_revision: meta.git_revision.clone(),
            burn: meta.burn.clone(),
            safetensors: meta.safetensors.clone(),
            tokenizer: meta.tokenizer.clone(),
        })
    }
}

/// Identity of the normalized JSONL source recorded in the shard manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceIdentity {
    /// Source path recorded in the manifest.
    pub path: String,
    /// Complete source file size in bytes.
    pub bytes: u64,
    /// Lowercase hexadecimal SHA-256 of the source file.
    pub sha256: String,
    /// Number of normalized story records encoded.
    pub records: u64,
}

/// Identity of the shard data and fixed evaluation windows used by a report.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetIdentity {
    /// Processed shard directory path as supplied.
    pub path: String,
    /// SHA-256 of the raw `manifest.json` file bytes.
    pub manifest_file_sha256: String,
    /// SHA-256 of compact serde_json serialization of the parsed manifest.
    ///
    /// Portable bundle metadata records this same semantic digest.
    pub manifest_semantic_sha256: String,
    /// Manifest format version.
    pub format_version: u32,
    /// Split name evaluated (`validation` for held-out CLI runs).
    pub split: String,
    /// Source JSONL identity from the selected split.
    pub source: SourceIdentity,
    /// Total tokens stored across the selected split's shards.
    pub split_token_count: u64,
    /// Encoded `<unk>` token count recorded by the shard preparation.
    pub split_unknown_token_count: u64,
    /// Number of shards in the selected split.
    pub split_shard_count: usize,
    /// Tokenizer SHA-256 recorded by the shard manifest.
    pub tokenizer_sha256: String,
    /// Tokenizer vocabulary size recorded by the shard manifest.
    pub vocab_size: usize,
    /// Actual special-token mapping recorded by the shard manifest.
    pub special_tokens: std::collections::BTreeMap<String, u32>,
    /// Actual EOS token ID recorded by the shard manifest.
    pub eos_token_id: u32,
}

impl DatasetIdentity {
    /// Build dataset identity from a validated shard directory and manifest.
    pub fn from_manifest(
        directory: &Path,
        manifest: &ShardManifest,
        split: oxygpt_shards::Split,
    ) -> Result<Self> {
        let manifest_file_sha256 =
            sha256_file(&directory.join(oxygpt_shards::SHARD_MANIFEST_FILE))
                .with_context(|| format!("hashing {}/manifest.json", directory.display()))?;
        let manifest_semantic_sha256 =
            sha256_hex(&serde_json::to_vec(manifest).context("serializing shard manifest")?);
        let split_manifest = match split {
            oxygpt_shards::Split::Train => &manifest.splits.train,
            oxygpt_shards::Split::Validation => &manifest.splits.validation,
        };
        Ok(Self {
            path: directory.to_string_lossy().to_string(),
            manifest_file_sha256,
            manifest_semantic_sha256,
            format_version: manifest.format_version,
            split: split.as_str().to_string(),
            source: SourceIdentity {
                path: split_manifest.source.path.clone(),
                bytes: split_manifest.source.bytes,
                sha256: split_manifest.source.sha256.clone(),
                records: split_manifest.source.records,
            },
            split_token_count: split_manifest.token_count,
            split_unknown_token_count: split_manifest.unknown_token_count,
            split_shard_count: split_manifest.shard_count,
            tokenizer_sha256: manifest.tokenizer.sha256.clone(),
            vocab_size: manifest.tokenizer.vocab_size,
            special_tokens: manifest.tokenizer.special_tokens.clone(),
            eos_token_id: manifest.tokenizer.eos_token_id,
        })
    }
}

/// Consistency flags between the bundle, its tokenizer, and the evaluation data.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdentityChecks {
    /// Bundle tokenizer SHA-256 equals the shard manifest tokenizer SHA-256.
    pub tokenizer_sha256_matches_dataset: bool,
    /// Bundle tokenizer vocabulary, special IDs, and EOS match the dataset manifest.
    pub tokenizer_contract_matches_dataset: bool,
    /// Bundle's recorded training manifest semantic digest matches the evaluation manifest.
    pub bundle_dataset_manifest_matches: bool,
}

impl IdentityChecks {
    /// Compare bundle and dataset identities without silently dropping mismatches.
    pub fn compare(bundle: &BundleIdentity, dataset: &DatasetIdentity) -> Self {
        let tok = &bundle.tokenizer;
        Self {
            tokenizer_sha256_matches_dataset: tok.sha256 == dataset.tokenizer_sha256,
            tokenizer_contract_matches_dataset: tok.vocab_size == dataset.vocab_size
                && tok.special_tokens == dataset.special_tokens
                && tok.eos_token_id == dataset.eos_token_id,
            bundle_dataset_manifest_matches: bundle.dataset_manifest_sha256
                == dataset.manifest_semantic_sha256,
        }
    }

    /// Whether the bundle tokenizer and shard data contract are compatible.
    pub fn tokenizer_compatible(&self) -> bool {
        self.tokenizer_sha256_matches_dataset && self.tokenizer_contract_matches_dataset
    }
}
