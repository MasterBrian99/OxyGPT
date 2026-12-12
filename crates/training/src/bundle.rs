//! Portable inference bundle export and Rust loader compatibility wrapper.
use super::*;
use crate::checkpoint::{hash, publish};
use oxygpt_shards::{ShardManifest, TokenizerIdentity};
use std::{fs, path::Path};

#[derive(Serialize)]
struct Metadata {
    version: u32,
    step: usize,
    architecture: String,
    parameters: usize,
    dtype: String,
    dataset_manifest_sha256: String,
    training_tokens: u64,
    git_revision: String,
    burn: String,
    safetensors: String,
    tokenizer: TokenizerIdentity,
    probe_id: i32,
    logits: Vec<f32>,
}

/// Check the actual tokenizer bytes and vocabulary against the shard identity.
pub fn verify_tokenizer(path: &Path, id: &TokenizerIdentity) -> Result<()> {
    ensure!(
        hash(&fs::read(path)?) == id.sha256,
        "tokenizer checksum mismatch"
    );
    let tok = oxygpt_tokenizer::LoadedTokenizer::from_file(path)?;
    ensure!(
        tok.vocab_size() == id.vocab_size && tok.special_tokens() == &id.special_tokens,
        "incompatible tokenizer"
    );
    Ok(())
}

/// Validate a portable directory and return its inference model.
///
/// Validation is implemented by [`oxygpt_inference::load_bundle`] so training
/// export and the inference CLI share one bundle contract.
pub fn load(path: &Path, device: &Device) -> Result<Decoder> {
    Ok(oxygpt_inference::load_bundle(path, device)?.model)
}

/// Publish only after verifying the EOS probe against canonical CPU logits.
pub fn export(
    path: &Path,
    t: &Trainer,
    tokenizer: &Path,
    manifest: &ShardManifest,
    git_revision: String,
) -> Result<()> {
    let id = &manifest.tokenizer;
    verify_tokenizer(tokenizer, id)?;
    publish(path, |dir| {
        let bytes = t.model.export()?;
        let probe_id = i32::try_from(id.eos_token_id)?;
        // Probe and bundle checks run on canonical CPU FP32 so a GPU-trained
        // model is not compared against a different device reduction order.
        let canonical = Decoder::load(&bytes, &Device::flex())?;
        ensure!(
            canonical.config() == t.model.config()
                && canonical.num_params() == t.model.num_params(),
            "export architecture mismatch"
        );
        let logits = canonical
            .forward(&[probe_id], 1, 1)?
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|error| anyhow::anyhow!("{error:?}"))?;
        ensure!(
            logits.iter().all(|value| value.is_finite()),
            "nonfinite export logits"
        );
        let meta = Metadata {
            version: 1,
            step: t.step,
            architecture: canonical.config().format().into(),
            parameters: t.model.num_params(),
            dtype: "F32".into(),
            dataset_manifest_sha256: hash(&serde_json::to_vec(manifest)?),
            training_tokens: t.tokens,
            git_revision,
            burn: "0.22.1".into(),
            safetensors: "0.8.0".into(),
            tokenizer: id.clone(),
            probe_id,
            logits,
        };
        fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&t.model.config())?,
        )?;
        fs::write(dir.join("metadata.json"), serde_json::to_vec_pretty(&meta)?)?;
        fs::write(dir.join("model.safetensors"), bytes)?;
        fs::copy(tokenizer, dir.join("tokenizer.json"))?;
        let mut checksums = std::collections::BTreeMap::new();
        for name in [
            "config.json",
            "metadata.json",
            "model.safetensors",
            "tokenizer.json",
        ] {
            checksums.insert(name, hash(&fs::read(dir.join(name))?));
        }
        fs::write(
            dir.join("checksums.json"),
            serde_json::to_vec_pretty(&checksums)?,
        )?;
        load(dir, &Device::flex())?;
        Ok(())
    })
}
