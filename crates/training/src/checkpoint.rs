//! Version 1 checkpoints for Burn 0.22.1. Single writer per run directory.
use super::*;
use burn::{
    module::{ModuleMapper, ParamId},
    optim::OptimizerRecord,
};
use oxygpt_shards::{ShardSet, TrainingSampler};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
};

pub(crate) fn hash(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

pub(crate) fn publish(path: &Path, write: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
    ensure!(
        !path.exists(),
        "destination already exists: {}",
        path.display()
    );
    let parent = path.parent().context("invalid destination")?;
    fs::create_dir_all(parent)?;
    let tmp = parent.join(format!(
        ".pending-{}-{}",
        std::process::id(),
        ParamId::new()
    ));
    fs::create_dir(&tmp)?;
    write(&tmp)?;
    fs::rename(tmp, path)?;
    Ok(())
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct State {
    version: u32,
    config: EffectiveConfig,
    manifest: String,
    step: usize,
    tokens: u64,
    rng: u64,
    validation: f64,
    ids: Vec<String>,
    weights: String,
    optimizer: String,
}
#[derive(Default)]
struct Ids(Vec<String>);
impl ModuleVisitor for Ids {
    fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
        self.0.push(p.id.to_string())
    }
}
struct Restore(std::vec::IntoIter<ParamId>);
impl ModuleMapper for Restore {
    fn map_float<const D: usize>(&mut self, mut p: Param<Tensor<D>>) -> Param<Tensor<D>> {
        if let Some(id) = self.0.next() {
            p.id = id;
        }
        p
    }
}

fn read(path: &Path) -> Result<State> {
    let bytes = fs::read(path.join("state.json"))?;
    ensure!(
        hash(&bytes) == fs::read_to_string(path.join("state.sha256"))?,
        "corrupt checkpoint metadata"
    );
    let s: State = serde_json::from_slice(&bytes)?;
    ensure!(
        s.version == 1 && s.step > 0 && s.step <= s.config.training.steps,
        "invalid checkpoint version or step"
    );
    let c = &s.config;
    let count = [s.step, c.batch_size, c.accumulation, c.model.context]
        .into_iter()
        .try_fold(1u64, |a, b| a.checked_mul(b as u64));
    ensure!(count == Some(s.tokens), "invalid token count");
    Ok(s)
}

fn read_optimizer(path: &Path, expected: &str) -> Result<OptimizerRecord> {
    // Burn's file loader defers tensor reads. GPU uploads can outlive the
    // staging directory, so keep the verified bytes independent of its name.
    let bytes = fs::read(path)?;
    ensure!(hash(&bytes) == expected, "corrupt checkpoint payload");
    Ok(OptimizerRecord::from_bytes(
        burn::tensor::Bytes::from_bytes_vec(bytes),
    )?)
}

/// Bind checkpoint operations to a validated training run and shard manifest.
pub struct Run<'a> {
    pub config: &'a EffectiveConfig,
    pub shards: &'a ShardSet,
}
impl Run<'_> {
    fn identity(&self) -> Result<String> {
        self.config.validate()?;
        ensure!(
            self.shards.manifest().tokenizer.vocab_size == self.config.model.vocab_size,
            "vocabulary mismatch"
        );
        Ok(hash(&serde_json::to_vec(self.shards.manifest())?))
    }
    /// Restore the model, AdamW moments, schedule and next sampler draw.
    pub fn resume(&self, path: &Path, device: &Device) -> Result<(Trainer, TrainingSampler)> {
        let s = read(path)?;
        let c = self.config;
        ensure!(
            s.config == *c && s.manifest == self.identity()?,
            "incompatible configuration or shard/tokenizer manifest"
        );
        let weights = fs::read(path.join("model.safetensors"))?;
        let opt = path.join("adam.bpk");
        ensure!(hash(&weights) == s.weights, "corrupt checkpoint payload");
        let record = read_optimizer(&opt, &s.optimizer)?;
        let mut t = Trainer::new(c.model, c.training.clone(), device, c.seed)?;
        let model = Decoder::load(&weights, &t.device)?;
        ensure!(model.config() == c.model, "architecture mismatch");
        let mut ids = Ids::default();
        model.visit(&mut ids);
        ensure!(
            ids.0.len() == s.ids.len() && record.len() == 2 * s.ids.len(),
            "incomplete AdamW state"
        );
        let parsed = s
            .ids
            .iter()
            .map(|id| id.parse::<ParamId>().map_err(anyhow::Error::msg))
            .collect::<Result<Vec<_>>>()?;
        t.model = model.map(&mut Restore(parsed.into_iter()));
        t.optimizer = build_optimizer(&t.model, &c.training).load_record(record);
        for _ in c.training.warmup..s.step {
            t.cosine.step();
        }
        t.step = s.step;
        t.tokens = s.tokens;
        let mut sampler = TrainingSampler::new(&self.shards.train(), c.model.context, c.seed)?;
        sampler.restore_rng_state(s.rng);
        Ok((t, sampler))
    }
    /// Publish a verified update and keep the lowest loss plus the newest keep updates.
    pub fn save(
        &self,
        root: &Path,
        t: &Trainer,
        sampler: &TrainingSampler,
        validation: f64,
        keep: usize,
    ) -> Result<PathBuf> {
        let manifest = self.identity()?;
        ensure!(
            keep > 0
                && validation.is_finite()
                && t.settings == self.config.training
                && t.model.config() == self.config.model
                && sampler.split() == oxygpt_shards::Split::Train
                && sampler.seed() == self.config.seed
                && sampler.context_length() == self.config.model.context,
            "invalid checkpoint arguments"
        );
        fs::create_dir_all(root)?;
        let mut history = Vec::new();
        for entry in fs::read_dir(root)? {
            let entry = entry?;
            if !entry.file_name().to_string_lossy().starts_with("step-") {
                continue;
            }
            ensure!(entry.file_type()?.is_dir(), "unexpected checkpoint entry");
            let s = read(&entry.path())?;
            ensure!(
                s.manifest == manifest
                    && s.config == *self.config
                    && s.step < t.step
                    && entry.path() == root.join(format!("step-{}", s.step)),
                "incompatible or newer checkpoint in run directory"
            );
            history.push((s.step, s.validation, entry.path()));
        }
        let path = root.join(format!("step-{}", t.step));
        publish(&path, |dir| {
            let mut ids = Ids::default();
            t.model.visit(&mut ids);
            let weights = t.model.export()?;
            fs::write(dir.join("model.safetensors"), &weights)?;
            let opt = dir.join("adam.bpk");
            t.optimizer.to_record().save(&opt)?;
            let state = State {
                version: 1,
                config: self.config.clone(),
                manifest,
                step: t.step,
                tokens: t.tokens,
                rng: sampler.rng_state(),
                validation,
                ids: ids.0,
                weights: hash(&weights),
                optimizer: hash(&fs::read(opt)?),
            };
            let bytes = serde_json::to_vec_pretty(&state)?;
            fs::write(dir.join("state.sha256"), hash(&bytes))?;
            fs::write(dir.join("state.json"), bytes)?;
            self.resume(dir, &t.device)?;
            Ok(())
        })?;
        history.push((t.step, validation, path.clone()));
        history.sort_by_key(|x| std::cmp::Reverse(x.0));
        let best = history
            .iter()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .context("missing checkpoint")?
            .0;
        for (step, _, old) in history.into_iter().skip(keep) {
            if step != best {
                let retired = root.join(format!(".retired-{}", ParamId::new()));
                fs::rename(old, &retired)?;
                for file in [
                    "state.json",
                    "state.sha256",
                    "adam.bpk",
                    "model.safetensors",
                ] {
                    fs::remove_file(retired.join(file))?;
                }
                fs::remove_dir(retired)?;
            }
        }
        Ok(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn failed_write_is_invisible_and_best_survives_rotation() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let dest = root.join("step-1");
        assert!(
            publish(&dest, |p| {
                fs::write(p.join("partial"), b"")?;
                anyhow::bail!("interrupted")
            })
            .is_err()
        );
        assert!(!dest.exists());
        let shards = ShardSet::open(Path::new("../../tests/fixtures/shards_mini"))?;
        let config = EffectiveConfig {
            model: Config {
                vocab_size: 320,
                context: 4,
                width: 8,
                heads: 2,
                layers: 1,
                ffn: 16,
                kv_heads: None,
            },
            training: Settings {
                precision: Precision::Fp32,
                steps: 3,
                warmup: 0,
                learning_rate: 0.003,
                min_lr: 0.0001,
                weight_decay: 0.1,
                clip: 1.,
            },
            batch_size: 1,
            accumulation: 1,
            seed: 12,
            eval_windows: 1,
        };
        let run = Run {
            config: &config,
            shards: &shards,
        };
        let device = Device::flex();
        let mut trainer =
            Trainer::new(config.model, config.training.clone(), &device, config.seed)?;
        let mut sampler = TrainingSampler::new(&shards.train(), 4, config.seed)?;
        for score in [1., 3., 2.] {
            trainer.update(&[sampler.next_batch(&shards.train(), 1)?])?;
            run.save(root, &trainer, &sampler, score, 1)?;
        }
        assert!(dest.exists() && !root.join("step-2").exists() && root.join("step-3").exists());
        let (restored, _) = run.resume(&dest, &device)?;
        assert_eq!(restored.consumed_tokens(), 4);
        assert_eq!(
            trainer.logits(&[1, 2], 1, 2)?,
            run.resume(&root.join("step-3"), &device)?
                .0
                .logits(&[1, 2], 1, 2)?
        );
        // A queued upload may first touch the optimizer after atomic publication.
        let record = read_optimizer(&dest.join("adam.bpk"), &read(&dest)?.optimizer)?;
        let moved = root.join("published");
        fs::rename(&dest, &moved)?;
        assert!(!record.into_bytes()?.is_empty());
        fs::rename(moved, &dest)?;
        fs::write(dest.join("adam.bpk"), b"bad")?;
        assert!(run.resume(&dest, &device).is_err());
        Ok(())
    }
}
