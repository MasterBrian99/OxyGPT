use anyhow::{Context, Result, ensure};
use burn::tensor::Device;
use clap::{Parser, ValueEnum};

use oxygpt_shards::{ShardSet, TrainingSampler};
use oxygpt_training::{EffectiveConfig as Run, Trainer, bundle, checkpoint};

use std::{fs, path::PathBuf};

#[derive(Clone, ValueEnum)]
enum Backend {
    Cpu,
    #[cfg(feature = "gpu")]
    Gpu,
}

#[derive(Parser)]
struct Args {
    #[arg(long)]
    config: PathBuf,
    #[arg(long)]
    shards: PathBuf,
    #[arg(long, value_enum, default_value = "cpu")]
    device: Backend,
    #[arg(long, requires = "tokenizer")]
    checkpoints: Option<PathBuf>,
    #[arg(long, requires = "tokenizer")]
    resume: Option<PathBuf>,
    #[arg(long, requires = "tokenizer")]
    export: Option<PathBuf>,
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    #[arg(long, default_value_t = 2)]
    keep: usize,
    #[arg(long, default_value_t = 100)]
    save_every: usize,
    #[arg(long, requires = "checkpoints")]
    stop_after: Option<usize>,
    /// Log fixed greedy continuations alongside each saved validation result.
    #[arg(long, requires = "checkpoints")]
    samples: bool,
    /// Explicitly permit a long run that does not save checkpoints, samples or a bundle.
    #[arg(long)]
    allow_unsaved: bool,
}

fn require_run_artifacts(
    steps: usize,
    checkpoints: Option<&std::path::Path>,
    samples: bool,
    export: Option<&std::path::Path>,
    allow_unsaved: bool,
) -> Result<()> {
    if steps <= 100 || allow_unsaved {
        return Ok(());
    }
    ensure!(
        checkpoints.is_some(),
        "training runs longer than 100 updates require --checkpoints (or --allow-unsaved)"
    );
    ensure!(
        samples,
        "training runs longer than 100 updates require --samples (or --allow-unsaved)"
    );
    ensure!(
        export.is_some(),
        "training runs longer than 100 updates require --export (or --allow-unsaved)"
    );
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let run: Run =
        toml::from_str(&fs::read_to_string(&args.config).context("read training configuration")?)?;
    ensure!(
        run.accumulation > 0 && run.batch_size > 0 && run.eval_windows > 0,
        "batch, accumulation and evaluation counts must be positive"
    );
    let steps = args.stop_after.unwrap_or(run.training.steps);
    ensure!(
        steps > 0 && steps <= run.training.steps && args.keep > 0 && args.save_every > 0,
        "invalid stop or retention settings"
    );
    require_run_artifacts(
        steps,
        args.checkpoints.as_deref(),
        args.samples,
        args.export.as_deref(),
        args.allow_unsaved,
    )?;
    if let Some(path) = &args.export {
        ensure!(
            !path.exists(),
            "export destination already exists: {}",
            path.display()
        );
    }
    let shards = ShardSet::open(&args.shards)?;
    ensure!(
        run.model.vocab_size == shards.manifest().tokenizer.vocab_size,
        "model vocabulary differs from shard tokenizer"
    );
    let tokenizer = if args.samples {
        Some(oxygpt_tokenizer::LoadedTokenizer::from_file(
            args.tokenizer.as_deref().context("missing tokenizer")?,
        )?)
    } else {
        None
    };
    let train = shards.train();
    let val = shards.validation();
    let store = checkpoint::Run {
        config: &run,
        shards: &shards,
    };
    let identity = &shards.manifest().tokenizer;
    if let Some(path) = &args.tokenizer {
        bundle::verify_tokenizer(path, identity)?;
    }
    let windows = val
        .fixed_windows(run.model.context)?
        .take(run.eval_windows)
        .collect::<Vec<_>>();
    ensure!(
        windows.len() == run.eval_windows,
        "insufficient validation windows"
    );
    let eval = val.batch(&windows, run.model.context)?;
    let device = match args.device {
        Backend::Cpu => Device::flex(),
        #[cfg(feature = "gpu")]
        Backend::Gpu => Device::wgpu(burn::tensor::DeviceKind::DiscreteGpu(0)),
    };
    let (mut trainer, mut sampler) = if let Some(path) = args.resume {
        store.resume(&path, &device)?
    } else {
        (
            Trainer::new(run.model, run.training.clone(), &device, run.seed)?,
            TrainingSampler::new(&train, run.model.context, run.seed)?,
        )
    };
    ensure!(trainer.step() <= steps, "checkpoint exceeds stop step");
    println!(
        "initial_validation_loss={:.6}",
        trainer.evaluate(std::slice::from_ref(&eval))?
    );
    for _ in trainer.step()..steps {
        let batches = (0..run.accumulation)
            .map(|_| sampler.next_batch(&train, run.batch_size))
            .collect::<Result<Vec<_>, _>>()?;
        let m = trainer.update(&batches)?;
        println!(
            "step={} tokens={} loss={:.6} lr={:.8} grad_norm={:.6} seconds={:.6} tokens_per_second={:.1}",
            m.step,
            m.tokens,
            m.loss,
            m.lr,
            m.norm,
            m.seconds,
            m.tokens as f64 / m.seconds
        );
        if let Some(root) = &args.checkpoints
            && (m.step % args.save_every == 0 || m.step == steps)
        {
            let loss = trainer.evaluate(std::slice::from_ref(&eval))?;
            let path = store.save(root, &trainer, &sampler, loss, args.keep)?;
            println!(
                "checkpoint={} validation_loss={loss:.6} perplexity={:.6}",
                path.display(),
                loss.exp()
            );
            if let Some(tok) = &tokenizer {
                for prompt in ["Once upon a time", "Lily found a little"] {
                    let sample = continuation(&trainer, tok, prompt, run.model.context)?;
                    println!("step={} prompt={prompt:?} continuation={sample:?}", m.step);
                }
            }
        }
    }
    if let Some(path) = args.export {
        bundle::export(
            &path,
            &trainer,
            args.tokenizer.as_deref().context("missing tokenizer")?,
            shards.manifest(),
            env!("OXYGPT_REVISION").to_string(),
        )?;
    }
    println!("final_validation_loss={:.6}", trainer.evaluate(&[eval])?);
    Ok(())
}

fn continuation(
    trainer: &Trainer,
    tok: &oxygpt_tokenizer::LoadedTokenizer,
    prompt: &str,
    context: usize,
) -> Result<String> {
    let mut ids = tok
        .encode_ids(prompt)?
        .into_iter()
        .map(i32::try_from)
        .collect::<Result<Vec<_>, _>>()?;
    ensure!(
        !ids.is_empty() && ids.len() < context,
        "prompt does not fit context"
    );
    let mut generated = Vec::new();
    for _ in 0..64.min(context - ids.len()) {
        let logits = trainer.logits(&ids, 1, ids.len())?;
        let last = &logits[logits.len() - tok.vocab_size()..];
        ensure!(
            last.iter().all(|x| x.is_finite()),
            "nonfinite sample logits"
        );
        let (next, _) = last
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .context("empty vocabulary")?;
        if next as u32 == tok.special_tokens()["<eos>"] {
            break;
        }
        ids.push(next as i32);
        generated.push(next as u32);
    }
    Ok(tok.decode(&generated, false)?)
}

#[test]
fn preview_respects_context_and_is_repeatable() -> Result<()> {
    let run: Run = toml::from_str(include_str!("../../../configs/train-fixture.toml"))?;
    let trainer = Trainer::new(run.model, run.training, &Device::flex(), run.seed)?;
    let tokenizer = oxygpt_tokenizer::LoadedTokenizer::from_file(std::path::Path::new(
        "../../tests/fixtures/tokenizer_mini/tokenizer.json",
    ))?;
    let prompt = "Lily";
    let length = tokenizer.encode_ids(prompt)?.len();
    assert!(continuation(&trainer, &tokenizer, prompt, length).is_err());
    let preview = continuation(&trainer, &tokenizer, prompt, length + 2)?;
    assert_eq!(
        preview,
        continuation(&trainer, &tokenizer, prompt, length + 2)?
    );
    Ok(())
}

#[test]
fn long_runs_require_artifacts() {
    let dir = std::path::Path::new("/tmp/out");
    assert!(require_run_artifacts(100, None, false, None, false).is_ok());
    for missing in [
        (None, true, Some(dir), "--checkpoints"),
        (Some(dir), false, Some(dir), "--samples"),
        (Some(dir), true, None, "--export"),
    ] {
        let err = require_run_artifacts(101, missing.0, missing.1, missing.2, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains(missing.3), "{err}");
    }
    assert!(require_run_artifacts(3052, Some(dir), true, Some(dir), false).is_ok());
    assert!(require_run_artifacts(3052, None, false, None, true).is_ok());
}
