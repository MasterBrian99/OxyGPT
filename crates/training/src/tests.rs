use super::*;

fn trainer() -> Trainer {
    Trainer::new(
        Config {
            vocab_size: 11,
            context: 4,
            width: 8,
            layers: 1,
            heads: 2,
            ffn: 16,
            kv_heads: None,
        },
        Settings {
            precision: Precision::Fp32,
            steps: 80,
            warmup: 2,
            learning_rate: 0.03,
            min_lr: 0.005,
            weight_decay: 0.1,
            clip: 0.25,
        },
        &Device::flex(),
        42,
    )
    .unwrap()
}
fn batch(rows: &[[u16; 5]]) -> Batch {
    Batch {
        batch_size: rows.len(),
        context_length: 4,
        inputs: rows.iter().flat_map(|r| r[..4].iter().copied()).collect(),
        targets: rows.iter().flat_map(|r| r[1..].iter().copied()).collect(),
    }
}

#[test]
fn overfit_and_eval_isolation() {
    let mut trainer = trainer();
    let fixture = [batch(&[[0, 1, 2, 3, 4]])];
    let initial = trainer.evaluate(&fixture).unwrap();
    let mut first = 0.;
    for i in 0..80 {
        let m = trainer.update(&fixture).unwrap();
        if i == 0 {
            first = m.loss;
        }
    }
    let end = trainer.evaluate(&fixture).unwrap();
    println!("controlled loss {initial:.6} -> {end:.6}");
    assert!((first - initial).abs() < 1e-5);
    assert!(end < 0.02);
    assert_eq!(trainer.evaluate(&fixture).unwrap(), end);
    assert!(trainer.update(&fixture).is_err());
}

#[test]
fn uneven_accumulation_matches_combined_batch_and_schedule() {
    let mut whole = trainer();
    let mut split = trainer();
    // Share explicit initial values independently of concurrent device seeding.
    split.model = whole.model.clone();
    let same_optimizer = AdamWConfig::new()
        .with_beta_2(0.95)
        .with_epsilon(1e-8)
        .with_weight_decay(0.);
    split.optimizer = same_optimizer.clone().init();
    whole.optimizer = same_optimizer.init();
    let rows = [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9], [2, 3, 4, 5, 6]];
    let combined = [batch(&rows)];
    let parts = [batch(&rows[..1]), batch(&rows[1..])];
    for expected_lr in [0.015, 0.03, 0.03] {
        let a = whole.update(&combined).unwrap();
        let b = split.update(&parts).unwrap();
        assert_eq!(b.tokens, 12);
        assert_eq!(a.lr, expected_lr);
        assert_eq!(a.lr, b.lr);
        assert!((a.loss - b.loss).abs() < 1e-5);
        assert!((a.norm - b.norm).abs() < 1e-5);
        assert!(
            (whole.evaluate(&combined).unwrap() - split.evaluate(&combined).unwrap()).abs() < 1e-5
        );
    }
}

#[test]
fn clip_global_bounds_norm_and_rejects_nonfinite_gradients() {
    let trainer = trainer();
    let b = batch(&[[0, 1, 2, 3, 4]]);
    let grads = objective(&trainer.model, &b, Precision::Fp32)
        .unwrap()
        .backward();
    let mut finite = GradientsParams::from_grads(grads, &trainer.model);
    assert!(clip_global(&trainer.model, &mut finite, 0.1).unwrap() > 0.1);
    let clipped = clip_global(&trainer.model, &mut finite, 1.).unwrap();
    assert!((clipped - 0.1).abs() < 1e-6);
    let mut invalid = GradientsParams::from_grads(
        (objective(&trainer.model, &b, Precision::Fp32).unwrap() * f32::NAN).backward(),
        &trainer.model,
    );
    assert!(
        clip_global(&trainer.model, &mut invalid, 1.)
            .unwrap_err()
            .to_string()
            .contains("nonfinite")
    );
}

#[test]
fn failed_update_preserves_step_and_weights() {
    let mut trainer = trainer();
    let good = batch(&[[0, 1, 2, 3, 4]]);
    let mut bad = good.clone();
    bad.targets[0] = 11;
    let before = trainer.evaluate(std::slice::from_ref(&good)).unwrap();
    let error = trainer.update(&[good.clone(), bad]).unwrap_err();
    assert!(format!("{error:#}").contains("step 1 microbatch 1"));
    assert_eq!(trainer.step, 0);
    assert_eq!(trainer.evaluate(&[good]).unwrap(), before);
}

#[test]
fn mixed_head_backward_and_fp32_eval() {
    let mut trainer = trainer();
    trainer.settings.precision = Precision::Bf16Head;
    let batch = [batch(&[[0, 1, 2, 3, 4]])];
    let initial = trainer.evaluate(&batch).unwrap();
    for _ in 0..8 {
        assert!(trainer.update(&batch).unwrap().norm.is_finite());
    }
    assert!(trainer.evaluate(&batch).unwrap() < initial);
}

#[test]
fn nonfinite_loss_stops_before_scheduling() {
    struct Poison;
    impl burn::module::ModuleMapper for Poison {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let value = param.val();
            Param::from_tensor(Tensor::full(value.dims(), f32::NAN, &value.device()))
        }
    }
    let mut trainer = trainer();
    trainer.model = trainer.model.map(&mut Poison);
    let err = trainer.update(&[batch(&[[0, 1, 2, 3, 4]])]).unwrap_err();
    assert!(
        err.to_string()
            .contains("step 1 microbatch 0: nonfinite loss")
    );
    assert_eq!(trainer.step, 0);
}

#[test]
fn llama_resume_export_and_generation() -> Result<()> {
    use oxygpt_inference::{GenerateOptions, generate};
    use oxygpt_shards::{ShardSet, TrainingSampler};
    use std::path::Path;

    let root = tempfile::tempdir()?;
    let shards = ShardSet::open(Path::new("../../tests/fixtures/shards_mini"))?;
    let config = EffectiveConfig {
        model: Config {
            vocab_size: 320,
            context: 4,
            width: 8,
            heads: 2,
            kv_heads: Some(1),
            layers: 1,
            ffn: 16,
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
        seed: 13,
        eval_windows: 1,
    };
    let device = Device::flex();
    let mut trainer = Trainer::new(config.model, config.training.clone(), &device, config.seed)?;
    let mut sampler = TrainingSampler::new(&shards.train(), 4, config.seed)?;
    let run = checkpoint::Run {
        config: &config,
        shards: &shards,
    };
    trainer.update(&[sampler.next_batch(&shards.train(), 1)?])?;
    let path = run.save(root.path(), &trainer, &sampler, 1., 1)?;
    let (mut resumed, mut restored) = run.resume(&path, &device)?;
    for _ in 1..3 {
        trainer.update(&[sampler.next_batch(&shards.train(), 1)?])?;
        resumed.update(&[restored.next_batch(&shards.train(), 1)?])?;
    }
    let ids = [1, 2, 3];
    let expected = trainer.logits(&ids, 1, 3)?;
    assert_eq!(resumed.logits(&ids, 1, 3)?, expected);
    let bundle = root.path().join("bundle");
    bundle::export(
        &bundle,
        &resumed,
        Path::new("../../tests/fixtures/tokenizer_mini/tokenizer.json"),
        shards.manifest(),
        "test".into(),
    )?;
    let loaded = bundle::load(&bundle, &device)?;
    assert_eq!(loaded.config(), config.model);
    assert_eq!(
        loaded
            .forward(&ids, 1, 3)?
            .into_data()
            .try_to_vec::<f32>()
            .unwrap(),
        expected
    );
    let generated = generate(&loaded, &[1, 2, 3], &GenerateOptions::default())?;
    let best = expected[640..]
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert_eq!(generated.generated_token_ids, vec![best as u32]);
    Ok(())
}
