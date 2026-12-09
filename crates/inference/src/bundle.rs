//! Validation and loading of the portable FP32 or INT8 inference bundle.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use burn::module::Module;
use burn::tensor::Device;
use oxygpt_model::{Config, Decoder};
use oxygpt_tokenizer::LoadedTokenizer;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Cross-framework FP32 probe tolerance: absolute floor plus relative scale.
const PROBE_ATOL: f32 = 2e-5;
const PROBE_RTOL: f32 = 1e-5;

/// Tokenizer identity recorded in bundle metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenizerIdentity {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
    pub vocab_size: usize,
    pub special_tokens: BTreeMap<String, u32>,
    pub eos_token_id: u32,
}

/// Version 1 portable bundle metadata, including the canonical CPU EOS probe.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleMetadata {
    pub version: u32,
    pub step: usize,
    pub architecture: String,
    pub parameters: usize,
    pub dtype: String,
    pub dataset_manifest_sha256: String,
    pub training_tokens: u64,
    pub git_revision: String,
    pub burn: String,
    pub safetensors: String,
    pub tokenizer: TokenizerIdentity,
    pub probe_id: i32,
    pub logits: Vec<f32>,
}

/// Validated model, tokenizer, and metadata loaded from a portable bundle.
pub struct LoadedBundle {
    pub model: Decoder,
    pub tokenizer: LoadedTokenizer,
    pub metadata: BundleMetadata,
    pub model_sha256: String,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

fn read_payload(root: &Path, name: &str) -> Result<Vec<u8>> {
    let path = root.join(name);
    fs::read(&path).with_context(|| format!("reading bundle file {}", path.display()))
}

fn probe_close(actual: f32, expected: f32) -> bool {
    actual.is_finite()
        && expected.is_finite()
        && (actual - expected).abs() <= PROBE_ATOL + PROBE_RTOL * expected.abs()
}

/// Validate a portable FP32 or INT8 inference bundle and load it on `device`.
///
/// All four payload checksums are verified before parsing. Architecture,
/// parameter count, tokenizer bytes/vocabulary/special IDs, and the recorded
/// EOS logit probe must agree with the loaded artifacts.
pub fn load_bundle(path: &Path, device: &Device) -> Result<LoadedBundle> {
    let expected: BTreeMap<String, String> =
        serde_json::from_slice(&read_payload(path, "checksums.json")?)
            .context("parsing bundle checksums.json")?;
    let config_bytes = read_payload(path, "config.json")?;
    let metadata_bytes = read_payload(path, "metadata.json")?;
    let model_bytes = read_payload(path, "model.safetensors")?;
    let tokenizer_bytes = read_payload(path, "tokenizer.json")?;
    let actual = BTreeMap::from([
        ("config.json".to_string(), sha256_hex(&config_bytes)),
        ("metadata.json".to_string(), sha256_hex(&metadata_bytes)),
        ("model.safetensors".to_string(), sha256_hex(&model_bytes)),
        ("tokenizer.json".to_string(), sha256_hex(&tokenizer_bytes)),
    ]);
    ensure!(actual == expected, "invalid bundle checksums");

    let meta: BundleMetadata =
        serde_json::from_slice(&metadata_bytes).context("parsing bundle metadata.json")?;
    let cfg: Config =
        serde_json::from_slice(&config_bytes).context("parsing bundle config.json")?;
    ensure!(
        meta.architecture == cfg.format()
            && matches!(
                (meta.version, meta.dtype.as_str()),
                (1, "F32") | (2, oxygpt_model::quant::SCHEME)
            ),
        "incompatible bundle metadata"
    );
    ensure!(
        meta.tokenizer.vocab_size == cfg.vocab_size,
        "tokenizer vocabulary does not match model config"
    );
    let tokenizer_sha = actual
        .get("tokenizer.json")
        .context("missing tokenizer checksum")?;
    ensure!(
        meta.tokenizer.sha256 == *tokenizer_sha
            && meta.tokenizer.bytes == tokenizer_bytes.len() as u64,
        "incompatible tokenizer identity"
    );

    let tokenizer = LoadedTokenizer::from_file(&path.join("tokenizer.json"))?;
    ensure!(
        tokenizer.vocab_size() == meta.tokenizer.vocab_size
            && tokenizer.vocab_size() == cfg.vocab_size
            && tokenizer.special_tokens() == &meta.tokenizer.special_tokens
            && tokenizer.eos_token_id() == meta.tokenizer.eos_token_id,
        "incompatible tokenizer contract"
    );
    ensure!(
        i32::try_from(tokenizer.eos_token_id()).ok() == Some(meta.probe_id),
        "bundle probe must use the tokenizer EOS token"
    );

    let model = if meta.version == 2 {
        Decoder::load_int8(&model_bytes, device)
    } else {
        Decoder::load(&model_bytes, device)
    }
    .context("loading bundle model")?;
    ensure!(
        model.config() == cfg && model.num_params() == meta.parameters,
        "incompatible architecture"
    );
    ensure!(
        meta.logits.len() == cfg.vocab_size,
        "invalid export probe logits length"
    );
    let logits = model
        .forward(&[meta.probe_id], 1, 1)?
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|error| anyhow::anyhow!("probe logits conversion failed: {error:?}"))?;
    ensure!(
        logits.len() == meta.logits.len(),
        "export logits length mismatch"
    );
    let max_error = logits
        .iter()
        .zip(&meta.logits)
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0f32, f32::max);
    ensure!(
        logits
            .iter()
            .zip(&meta.logits)
            .all(|(&actual, &expected)| probe_close(actual, expected)),
        "export logits mismatch (maximum absolute difference {max_error:e})"
    );
    let model_sha256 = actual
        .get("model.safetensors")
        .context("missing model checksum")?
        .clone();
    Ok(LoadedBundle {
        model,
        tokenizer,
        metadata: meta,
        model_sha256,
    })
}

/// Convert a validated FP32 directory into a fresh v2 bundle, publishing checksums last.
pub fn quantize(source: &Path, dest: &Path) -> Result<()> {
    let device = Device::flex();
    let bundle = load_bundle(source, &device)?;
    let mut meta = bundle.metadata;
    ensure!(meta.version == 1, "expected FP32 source");
    let bytes = bundle.model.export_int8()?;
    let model = Decoder::load_int8(&bytes, &device)?;
    meta.version = 2;
    meta.dtype = oxygpt_model::quant::SCHEME.into();
    meta.logits = model
        .forward(&[meta.probe_id], 1, 1)?
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    ensure!(
        meta.logits.iter().all(|x| x.is_finite()),
        "invalid INT8 probe"
    );
    fs::create_dir(dest)?;
    let mut hashes = BTreeMap::new();
    for (name, data) in [
        ("model.safetensors", bytes),
        ("metadata.json", serde_json::to_vec_pretty(&meta)?),
        ("config.json", read_payload(source, "config.json")?),
        ("tokenizer.json", read_payload(source, "tokenizer.json")?),
    ] {
        hashes.insert(name, sha256_hex(&data));
        fs::write(dest.join(name), data)?;
    }
    fs::write(
        dest.join("checksums.json"),
        serde_json::to_vec_pretty(&hashes)?,
    )?;
    load_bundle(dest, &device)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_tolerance_accepts_measured_error_and_rejects_divergence() {
        let expected = -11.722_914;
        assert!(probe_close(expected + 1.1444e-5, expected));
        assert!(!probe_close(expected + 1e-3, expected));
        assert!(!probe_close(f32::NAN, expected));
        assert!(!probe_close(f32::INFINITY, expected));
    }
}
