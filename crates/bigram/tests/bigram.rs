use std::fs;
use std::path::{Path, PathBuf};

use oxygpt_bigram::{
    BigramError, BigramModel, EvalOptions, GenerateOptions, TrainOptions, evaluate_fixed_windows,
    generate, inspect_checkpoint, load_checkpoint, load_checkpoint_with_info, save_checkpoint,
    train_on_reader,
};
use oxygpt_shards::ShardSet;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tempfile::TempDir;

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(name)
}

#[derive(Debug, Deserialize)]
struct ParityFixture {
    format_version: u32,
    vocab_size: usize,
    learning_rate: f64,
    weights: Vec<Vec<f32>>,
    inputs: Vec<u16>,
    targets: Vec<u16>,
    expected_loss: f64,
    expected_nll_sum: f64,
    expected_pair_count: usize,
    expected_step_loss: f64,
    expected_updated_weights: Vec<Vec<f32>>,
    generation: GenerationFixture,
    checkpoint: CheckpointFixture,
}

#[derive(Debug, Deserialize)]
struct GenerationFixture {
    start_token: u16,
    greedy: GreedyCase,
    sampled: SampledCase,
    sampled_eos: EosCase,
    sampled_temperature: TemperatureCase,
}

#[derive(Debug, Deserialize)]
struct GreedyCase {
    max_new_tokens: usize,
    temperature: f64,
    tokens: Vec<u16>,
}

#[derive(Debug, Deserialize)]
struct SampledCase {
    max_new_tokens: usize,
    seed: u64,
    temperature: f64,
    tokens: Vec<u16>,
}

#[derive(Debug, Deserialize)]
struct EosCase {
    max_new_tokens: usize,
    seed: u64,
    temperature: f64,
    eos_token: u16,
    tokens: Vec<u16>,
}

#[derive(Debug, Deserialize)]
struct TemperatureCase {
    start_token: u16,
    max_new_tokens: usize,
    seed: u64,
    temperature: f64,
    tokens: Vec<u16>,
}

#[derive(Debug, Deserialize)]
struct CheckpointFixture {
    bytes: u64,
    sha256: String,
    payload_sha256: String,
    header_bytes: u64,
    weights_sha256: String,
    format_version: u32,
    architecture: String,
    vocab_size: usize,
    dtype: String,
    byte_order: String,
    shape: [usize; 2],
    parameter_count: usize,
}

fn load_parity_fixture() -> ParityFixture {
    let bytes = fs::read(fixture_path("bigram_mini/parity_cases.json")).expect("read fixture");
    serde_json::from_slice(&bytes).expect("parse fixture")
}

fn flat_weights(rows: &[Vec<f32>]) -> Vec<f32> {
    rows.iter().flat_map(|row| row.iter().copied()).collect()
}

fn model_from_fixture(fixture: &ParityFixture) -> BigramModel {
    BigramModel::from_weights(fixture.vocab_size, flat_weights(&fixture.weights))
        .expect("valid fixture weights")
}

fn max_abs_diff(left: &[f32], right: &[f32]) -> f32 {
    left.iter()
        .zip(right)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max)
}

fn build_checkpoint_bytes(header: &Value, weights: &[f32]) -> Vec<u8> {
    let header_bytes = serde_json::to_vec(header).expect("serialize header");
    let mut payload = Vec::new();
    payload.extend_from_slice(b"OXYGBG01");
    payload.extend_from_slice(&(header_bytes.len() as u32).to_le_bytes());
    payload.extend_from_slice(&header_bytes);
    for &weight in weights {
        payload.extend_from_slice(&weight.to_le_bytes());
    }
    let digest = Sha256::digest(&payload);
    payload.extend_from_slice(&digest);
    payload
}

fn valid_header() -> Value {
    json!({
        "format_version": 1,
        "architecture": "bigram",
        "vocab_size": 2,
        "dtype": "float32",
        "byte_order": "little",
        "shape": [2, 2],
    })
}

#[test]
fn parity_fixture_matches_loss_update_generation_and_checkpoint() {
    let fixture = load_parity_fixture();
    assert_eq!(fixture.format_version, 1);
    let model = model_from_fixture(&fixture);
    assert_eq!(model.vocab_size(), fixture.vocab_size);
    assert_eq!(
        model.parameter_count(),
        fixture.vocab_size * fixture.vocab_size
    );

    let (nll, count) = model
        .nll_sum(&fixture.inputs, &fixture.targets)
        .expect("nll");
    assert_eq!(count, fixture.expected_pair_count);
    assert!(
        (nll - fixture.expected_nll_sum).abs() <= 1e-10,
        "nll {nll} vs {}",
        fixture.expected_nll_sum
    );
    let loss = model
        .cross_entropy_loss(&fixture.inputs, &fixture.targets)
        .expect("loss");
    assert!(
        (loss - fixture.expected_loss).abs() <= 1e-10,
        "loss {loss} vs {}",
        fixture.expected_loss
    );

    let mut updated = model.clone();
    let step_loss = updated
        .train_step(&fixture.inputs, &fixture.targets, fixture.learning_rate)
        .expect("step");
    assert!(
        (step_loss - fixture.expected_step_loss).abs() <= 1e-10,
        "step loss {step_loss} vs {}",
        fixture.expected_step_loss
    );
    let expected_weights = flat_weights(&fixture.expected_updated_weights);
    let discrepancy = max_abs_diff(updated.weights(), &expected_weights);
    assert!(
        discrepancy <= 1e-6,
        "updated weight max abs discrepancy {discrepancy}"
    );

    let generation = &fixture.generation;
    let greedy = generate(
        &model,
        generation.start_token,
        &GenerateOptions {
            max_new_tokens: generation.greedy.max_new_tokens,
            seed: None,
            temperature: generation.greedy.temperature,
            eos_token: None,
        },
    )
    .expect("greedy");
    assert_eq!(greedy, generation.greedy.tokens);

    let sampled = generate(
        &model,
        generation.start_token,
        &GenerateOptions {
            max_new_tokens: generation.sampled.max_new_tokens,
            seed: Some(generation.sampled.seed),
            temperature: generation.sampled.temperature,
            eos_token: None,
        },
    )
    .expect("sampled");
    assert_eq!(sampled, generation.sampled.tokens);

    let sampled_eos = generate(
        &model,
        generation.start_token,
        &GenerateOptions {
            max_new_tokens: generation.sampled_eos.max_new_tokens,
            seed: Some(generation.sampled_eos.seed),
            temperature: generation.sampled_eos.temperature,
            eos_token: Some(generation.sampled_eos.eos_token),
        },
    )
    .expect("sampled eos");
    assert_eq!(sampled_eos, generation.sampled_eos.tokens);

    let sampled_temperature = generate(
        &model,
        generation.sampled_temperature.start_token,
        &GenerateOptions {
            max_new_tokens: generation.sampled_temperature.max_new_tokens,
            seed: Some(generation.sampled_temperature.seed),
            temperature: generation.sampled_temperature.temperature,
            eos_token: None,
        },
    )
    .expect("sampled temperature");
    assert_eq!(sampled_temperature, generation.sampled_temperature.tokens);

    let temp = tempfile::tempdir().expect("tempdir");
    let path = temp.path().join("fixture.bigram");
    let info = save_checkpoint(&model, &path, false).expect("save");
    let expected = &fixture.checkpoint;
    assert_eq!(info.bytes, expected.bytes);
    assert_eq!(info.sha256, expected.sha256);
    assert_eq!(info.payload_sha256, expected.payload_sha256);
    assert_eq!(info.header_bytes, expected.header_bytes);
    assert_eq!(info.weights_sha256, expected.weights_sha256);
    assert_eq!(info.format_version, expected.format_version);
    assert_eq!(info.architecture, expected.architecture);
    assert_eq!(info.vocab_size, expected.vocab_size);
    assert_eq!(info.dtype, expected.dtype);
    assert_eq!(info.byte_order, expected.byte_order);
    assert_eq!(info.shape, expected.shape);
    assert_eq!(info.parameter_count, expected.parameter_count);
    assert_eq!(
        hex::encode(Sha256::digest(fs::read(&path).expect("read checkpoint"))),
        expected.sha256
    );
    let loaded = load_checkpoint(&path).expect("load");
    assert_eq!(loaded.weights(), model.weights());
    let inspected = inspect_checkpoint(&path).expect("inspect");
    assert_eq!(inspected.sha256, expected.sha256);
    assert_eq!(inspected.weights_sha256, expected.weights_sha256);
}

#[test]
fn zero_initialized_loss_is_uniform_and_single_pair_update_is_exact() {
    let model = BigramModel::new(4).expect("model");
    let loss = model
        .cross_entropy_loss(&[0, 1, 2], &[1, 2, 3])
        .expect("loss");
    assert!((loss - 4.0_f64.ln()).abs() <= 1e-12);

    let mut model = BigramModel::new(2).expect("model");
    let loss = model.train_step(&[0], &[1], 1.0).expect("step");
    assert!((loss - 2.0_f64.ln()).abs() <= 1e-12);
    assert_eq!(model.weights(), &[-0.5, 0.5, 0.0, 0.0]);
    let logits = model.logits(0).expect("logits");
    assert_eq!(logits, &[-0.5, 0.5]);
}

#[test]
fn controlled_loss_decreases_and_tiny_cycle_corpus_overfits() {
    let inputs: Vec<u16> = (0..200).map(|index| (index % 4) as u16).collect();
    let targets: Vec<u16> = inputs.iter().map(|token| (token + 1) % 4).collect();
    let mut model = BigramModel::new(4).expect("model");
    let initial = model
        .cross_entropy_loss(&inputs, &targets)
        .expect("initial loss");
    let mut losses = Vec::new();
    for _ in 0..700 {
        losses.push(model.train_step(&inputs, &targets, 0.5).expect("step"));
    }
    let final_loss = model
        .cross_entropy_loss(&inputs, &targets)
        .expect("final loss");
    assert!(final_loss < initial, "loss {initial} -> {final_loss}");
    assert!(
        final_loss < 0.01,
        "expected overfit loss below 0.01, got {final_loss}"
    );
    assert!(losses.windows(2).all(|pair| pair[1] <= pair[0] + 1e-12));

    let generated = generate(
        &model,
        0,
        &GenerateOptions {
            max_new_tokens: 8,
            seed: None,
            temperature: 1.0,
            eos_token: None,
        },
    )
    .expect("generate");
    assert_eq!(generated, vec![1, 2, 3, 0, 1, 2, 3, 0]);
}

#[test]
fn invalid_tokens_arguments_and_configs_are_rejected() {
    assert!(matches!(
        BigramModel::new(0),
        Err(BigramError::InvalidArgument(_))
    ));
    assert!(matches!(
        BigramModel::new(65_537),
        Err(BigramError::InvalidArgument(_))
    ));
    assert!(matches!(
        BigramModel::from_weights(2, vec![0.0, 1.0]),
        Err(BigramError::InvalidArgument(_))
    ));
    assert!(matches!(
        BigramModel::from_weights(2, vec![0.0, f32::NAN, 0.0, 0.0]),
        Err(BigramError::NonFinite(_))
    ));

    let model = BigramModel::new(4).expect("model");
    assert!(matches!(
        model.nll_sum(&[], &[]),
        Err(BigramError::InvalidArgument(_))
    ));
    assert!(matches!(
        model.nll_sum(&[0], &[0, 1]),
        Err(BigramError::InvalidArgument(_))
    ));
    assert!(matches!(
        model.nll_sum(&[4], &[0]),
        Err(BigramError::InvalidTokenId { .. })
    ));
    assert!(matches!(
        model.nll_sum(&[0], &[4]),
        Err(BigramError::InvalidTokenId { .. })
    ));
    assert!(matches!(
        model.logits(4),
        Err(BigramError::InvalidTokenId { .. })
    ));
    let mut mutable = model.clone();
    assert!(matches!(
        mutable.train_step(&[0], &[1], 0.0),
        Err(BigramError::InvalidArgument(_))
    ));
    assert!(matches!(
        mutable.train_step(&[0], &[1], f64::NAN),
        Err(BigramError::InvalidArgument(_))
    ));
    assert!(matches!(
        generate(
            &model,
            0,
            &GenerateOptions {
                max_new_tokens: 0,
                seed: None,
                temperature: 1.0,
                eos_token: None,
            }
        ),
        Err(BigramError::InvalidArgument(_))
    ));
    assert!(matches!(
        generate(
            &model,
            0,
            &GenerateOptions {
                max_new_tokens: 1,
                seed: Some(0),
                temperature: 0.0,
                eos_token: None,
            }
        ),
        Err(BigramError::InvalidArgument(_))
    ));
    assert!(matches!(
        generate(
            &model,
            4,
            &GenerateOptions {
                max_new_tokens: 1,
                seed: None,
                temperature: 1.0,
                eos_token: None,
            }
        ),
        Err(BigramError::InvalidTokenId { .. })
    ));
    assert!(matches!(
        generate(
            &model,
            0,
            &GenerateOptions {
                max_new_tokens: 1,
                seed: None,
                temperature: 1.0,
                eos_token: Some(4),
            }
        ),
        Err(BigramError::InvalidTokenId { .. })
    ));
}

#[test]
fn checkpoints_round_trip_and_reject_corruption() {
    let temp = TempDir::new().expect("tempdir");
    let path = temp.path().join("model.bigram");
    let mut model = BigramModel::new(2).expect("model");
    model.train_step(&[0, 1], &[1, 0], 0.5).expect("step");
    let info = save_checkpoint(&model, &path, false).expect("save");
    assert_eq!(info.bytes, fs::metadata(&path).expect("metadata").len());
    let loaded = load_checkpoint(&path).expect("load");
    assert_eq!(loaded.weights(), model.weights());
    let (loaded_with_info, loaded_info) = load_checkpoint_with_info(&path).expect("load info");
    assert_eq!(loaded_with_info.weights(), model.weights());
    assert_eq!(loaded_info, info);

    assert!(matches!(
        save_checkpoint(&model, &path, false),
        Err(BigramError::OutputExists { .. })
    ));
    let overwritten = save_checkpoint(&model, &path, true).expect("force save");
    assert_eq!(overwritten.sha256, info.sha256);
    let entries: Vec<_> = fs::read_dir(temp.path())
        .expect("read temp dir")
        .map(|entry| entry.expect("entry").file_name())
        .collect();
    assert_eq!(entries, vec![PathBuf::from("model.bigram")]);

    let original = fs::read(&path).expect("read");
    let corrupt_path = temp.path().join("corrupt.bigram");
    let mut bad_checksum = original.clone();
    let last = bad_checksum.len() - 1;
    bad_checksum[last] ^= 0x01;
    fs::write(&corrupt_path, &bad_checksum).expect("write corrupt");
    assert!(matches!(
        load_checkpoint(&corrupt_path),
        Err(BigramError::ChecksumMismatch { .. })
    ));

    let mut truncated = original.clone();
    truncated.truncate(truncated.len() - 1);
    fs::write(&corrupt_path, &truncated).expect("write truncated");
    assert!(matches!(
        load_checkpoint(&corrupt_path),
        Err(BigramError::InvalidCheckpoint { .. })
    ));

    let mut trailing = original.clone();
    trailing.push(0);
    fs::write(&corrupt_path, &trailing).expect("write trailing");
    assert!(matches!(
        load_checkpoint(&corrupt_path),
        Err(BigramError::InvalidCheckpoint { .. })
    ));

    let mut bad_magic = original.clone();
    bad_magic[0] = b'X';
    fs::write(&corrupt_path, &bad_magic).expect("write magic");
    assert!(matches!(
        load_checkpoint(&corrupt_path),
        Err(BigramError::InvalidCheckpoint { .. })
    ));

    let mut bad_header = original.clone();
    let header_text =
        String::from_utf8_lossy(&bad_header[12..info.header_bytes as usize + 12]).to_string();
    assert!(header_text.contains("\"format_version\":1"));
    let replaced = header_text.replace("\"format_version\":1", "\"format_version\":2");
    bad_header[12..12 + replaced.len()].copy_from_slice(replaced.as_bytes());
    fs::write(&corrupt_path, &bad_header).expect("write version");
    assert!(matches!(
        load_checkpoint(&corrupt_path),
        Err(BigramError::InvalidCheckpoint { .. })
    ));

    let cases = [
        {
            let mut header = valid_header();
            header["architecture"] = json!("transformer");
            header
        },
        {
            let mut header = valid_header();
            header["vocab_size"] = json!(3);
            header
        },
        {
            let mut header = valid_header();
            header["dtype"] = json!("float64");
            header
        },
        {
            let mut header = valid_header();
            header["byte_order"] = json!("big");
            header
        },
        {
            let mut header = valid_header();
            header["shape"] = json!([2, 3]);
            header
        },
        {
            let mut header = valid_header();
            header["extra"] = json!(true);
            header
        },
        {
            let mut header = valid_header();
            header.as_object_mut().expect("object").remove("dtype");
            header
        },
    ];
    for (index, header) in cases.iter().enumerate() {
        let bytes = build_checkpoint_bytes(header, &[0.0, 0.0, 0.0, 0.0]);
        let case_path = temp.path().join(format!("case-{index}.bigram"));
        fs::write(&case_path, bytes).expect("write case");
        assert!(
            matches!(
                load_checkpoint(&case_path),
                Err(BigramError::InvalidCheckpoint { .. })
            ),
            "case {index} should be rejected"
        );
    }

    let non_finite = build_checkpoint_bytes(&valid_header(), &[0.0, f32::NAN, 0.0, 0.0]);
    fs::write(&corrupt_path, non_finite).expect("write non-finite");
    assert!(matches!(
        load_checkpoint(&corrupt_path),
        Err(BigramError::InvalidCheckpoint { .. })
    ));
}

#[test]
fn trains_on_fixture_shards_evaluates_and_reloads() {
    let processed = fixture_path("shards_mini");
    let set = ShardSet::open(&processed).expect("open fixture shards");
    let vocab_size = set.manifest().tokenizer.vocab_size;
    assert_eq!(vocab_size, 320);
    let mut model = BigramModel::new(vocab_size).expect("model");
    let options = TrainOptions {
        steps: 40,
        batch_size: 4,
        context_length: 8,
        learning_rate: 0.5,
        seed: 42,
    };
    let report = train_on_reader(&mut model, &set.train(), &options).expect("train");
    assert_eq!(report.steps, 40);
    assert_eq!(report.tokens_seen, 40 * 4 * 8);
    assert!((report.initial_loss - 320.0_f64.ln()).abs() <= 1e-10);
    assert!(
        report.final_loss < report.initial_loss,
        "loss {} -> {}",
        report.initial_loss,
        report.final_loss
    );
    assert!(report.mean_loss.is_finite());

    let evaluation = evaluate_fixed_windows(
        &model,
        &set.validation(),
        &EvalOptions {
            batch_size: 2,
            context_length: 8,
            max_batches: 2,
        },
    )
    .expect("evaluate");
    assert_eq!(evaluation.batches, 2);
    assert_eq!(evaluation.windows, 4);
    assert_eq!(evaluation.tokens, 2 * 2 * 8);
    assert!(evaluation.loss.is_finite());
    assert!(evaluation.perplexity.is_finite());

    let temp = TempDir::new().expect("tempdir");
    let path = temp.path().join("fixture.bigram");
    let info = save_checkpoint(&model, &path, false).expect("save");
    let loaded = load_checkpoint(&path).expect("load");
    assert_eq!(loaded.weights(), model.weights());
    let inspected = inspect_checkpoint(&path).expect("inspect");
    assert_eq!(inspected.sha256, info.sha256);
    assert_eq!(inspected.vocab_size, 320);
    let window = set.train().window(0, 0, 8).expect("fixture window");
    let original_loss = model
        .cross_entropy_loss(&window.inputs, &window.targets)
        .expect("loss");
    let loaded_loss = loaded
        .cross_entropy_loss(&window.inputs, &window.targets)
        .expect("loaded loss");
    assert_eq!(original_loss, loaded_loss);
    let greedy_original = generate(
        &model,
        0,
        &GenerateOptions {
            max_new_tokens: 8,
            seed: None,
            temperature: 1.0,
            eos_token: None,
        },
    )
    .expect("generate");
    let greedy_loaded = generate(
        &loaded,
        0,
        &GenerateOptions {
            max_new_tokens: 8,
            seed: None,
            temperature: 1.0,
            eos_token: None,
        },
    )
    .expect("generate loaded");
    assert_eq!(greedy_original, greedy_loaded);
}

#[test]
fn training_and_evaluation_options_are_validated() {
    let processed = fixture_path("shards_mini");
    let set = ShardSet::open(&processed).expect("open fixture shards");
    let mut model = BigramModel::new(320).expect("model");
    for options in [
        TrainOptions {
            steps: 0,
            batch_size: 4,
            context_length: 8,
            learning_rate: 0.5,
            seed: 42,
        },
        TrainOptions {
            steps: 1,
            batch_size: 0,
            context_length: 8,
            learning_rate: 0.5,
            seed: 42,
        },
        TrainOptions {
            steps: 1,
            batch_size: 4,
            context_length: 0,
            learning_rate: 0.5,
            seed: 42,
        },
        TrainOptions {
            steps: 1,
            batch_size: 4,
            context_length: 8,
            learning_rate: -0.5,
            seed: 42,
        },
    ] {
        assert!(matches!(
            train_on_reader(&mut model, &set.train(), &options),
            Err(BigramError::InvalidArgument(_))
        ));
    }
    for options in [
        EvalOptions {
            batch_size: 0,
            context_length: 8,
            max_batches: 1,
        },
        EvalOptions {
            batch_size: 2,
            context_length: 0,
            max_batches: 1,
        },
        EvalOptions {
            batch_size: 2,
            context_length: 8,
            max_batches: 0,
        },
    ] {
        assert!(matches!(
            evaluate_fixed_windows(&model, &set.validation(), &options),
            Err(BigramError::InvalidArgument(_))
        ));
    }
    let too_long = TrainOptions {
        steps: 1,
        batch_size: 1,
        context_length: 10_000,
        learning_rate: 0.5,
        seed: 42,
    };
    assert!(matches!(
        train_on_reader(&mut model, &set.train(), &too_long),
        Err(BigramError::Shard(_))
    ));
}
