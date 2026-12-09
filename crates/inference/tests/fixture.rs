use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use burn::module::Module;
use burn::tensor::Device;
use oxygpt_inference::{GenerateOptions, StopReason, generate, generate_streaming, load_bundle};
use serde::Deserialize;
use sha2::{Digest, Sha256};

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/generation_mini")
}

#[derive(Debug, Deserialize)]
struct ParityFixture {
    format_version: u32,
    context: usize,
    vocab_size: usize,
    eos_token_id: u32,
    model_sha256: String,
    tokenizer_sha256: String,
    cases: Vec<ParityCase>,
}

#[derive(Debug, Deserialize)]
struct ParityCase {
    name: String,
    prompt_text: String,
    prompt_token_ids: Vec<u32>,
    max_new_tokens: usize,
    seed: Option<u64>,
    temperature: f64,
    top_k: Option<usize>,
    top_p: Option<f64>,
    eos_token: Option<u32>,
    stop_reason: String,
    generated_token_ids: Vec<u32>,
    generated_text: String,
}

fn parity() -> ParityFixture {
    serde_json::from_slice(&fs::read(fixture_dir().join("parity_cases.json")).unwrap()).unwrap()
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

fn copy_fixture(target: &Path) {
    fs::create_dir_all(target).unwrap();
    for name in [
        "checksums.json",
        "config.json",
        "metadata.json",
        "model.safetensors",
        "tokenizer.json",
    ] {
        fs::copy(fixture_dir().join(name), target.join(name)).unwrap();
    }
}

fn refresh_checksums(root: &Path) {
    let names = [
        "config.json",
        "metadata.json",
        "model.safetensors",
        "tokenizer.json",
    ];
    let checksums: BTreeMap<_, _> = names
        .into_iter()
        .map(|name| {
            (
                name.to_string(),
                sha256_hex(&fs::read(root.join(name)).unwrap()),
            )
        })
        .collect();
    fs::write(
        root.join("checksums.json"),
        serde_json::to_vec_pretty(&checksums).unwrap(),
    )
    .unwrap();
}

#[test]
fn fixture_bundle_matches_python_reference_cases() {
    let fixture = parity();
    assert_eq!(fixture.format_version, 1);
    let device = Device::flex();
    let bundle = load_bundle(&fixture_dir(), &device).unwrap();
    assert_eq!(bundle.model.config().context, fixture.context);
    assert_eq!(bundle.model.config().vocab_size, fixture.vocab_size);
    assert_eq!(bundle.metadata.parameters, 7_632);
    assert_eq!(bundle.model.num_params(), bundle.metadata.parameters);
    assert_eq!(bundle.model_sha256, fixture.model_sha256);
    assert_eq!(bundle.metadata.tokenizer.sha256, fixture.tokenizer_sha256);
    assert_eq!(bundle.metadata.tokenizer.sha256, fixture.tokenizer_sha256);
    assert_eq!(bundle.tokenizer.eos_token_id(), fixture.eos_token_id);

    for case in &fixture.cases {
        assert_eq!(
            bundle.tokenizer.encode_ids(&case.prompt_text).unwrap(),
            case.prompt_token_ids,
            "prompt tokenization mismatch for {}",
            case.name
        );
        let options = GenerateOptions {
            max_new_tokens: case.max_new_tokens,
            seed: case.seed,
            temperature: case.temperature,
            top_k: case.top_k,
            top_p: case.top_p,
            eos_token: case.eos_token,
        };
        let generation = generate(&bundle.model, &case.prompt_token_ids, &options)
            .unwrap_or_else(|error| panic!("{}: {error:#}", case.name));
        assert_eq!(generation.prompt_token_ids, case.prompt_token_ids);
        assert_eq!(
            generation.generated_token_ids, case.generated_token_ids,
            "generated IDs mismatch for {}",
            case.name
        );
        assert_eq!(
            generation.stop_reason.as_str(),
            case.stop_reason,
            "stop reason mismatch for {}",
            case.name
        );
        let text = bundle
            .tokenizer
            .decode(&generation.generated_token_ids, true)
            .unwrap();
        assert_eq!(text, case.generated_text, "text mismatch for {}", case.name);

        let mut streamed = Vec::new();
        let repeated =
            generate_streaming(&bundle.model, &case.prompt_token_ids, &options, |token| {
                streamed.push(token);
                Ok(())
            })
            .unwrap();
        assert_eq!(repeated, generation, "repeat mismatch for {}", case.name);
        assert_eq!(streamed, case.generated_token_ids);
        if case.seed.is_some() {
            let again = generate(&bundle.model, &case.prompt_token_ids, &options).unwrap();
            assert_eq!(
                again, generation,
                "seeded repeat mismatch for {}",
                case.name
            );
        }
    }

    let eos_case = fixture
        .cases
        .iter()
        .find(|case| case.stop_reason == StopReason::Eos.as_str())
        .unwrap();
    assert_eq!(eos_case.generated_token_ids.len(), 1);
    assert_eq!(eos_case.generated_token_ids[0], eos_case.eos_token.unwrap());
}

#[test]
fn corrupt_or_incompatible_bundles_are_rejected() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("bundle");
    copy_fixture(&root);
    let device = Device::flex();
    assert!(load_bundle(&root, &device).is_ok());

    fs::write(root.join("config.json"), b"{}").unwrap();
    let error = load_bundle(&root, &device).err().unwrap().to_string();
    assert!(error.contains("invalid bundle checksums"), "{error}");
    fs::copy(fixture_dir().join("config.json"), root.join("config.json")).unwrap();

    let mut metadata: serde_json::Value =
        serde_json::from_slice(&fs::read(root.join("metadata.json")).unwrap()).unwrap();
    metadata["logits"][0] = serde_json::json!(metadata["logits"][0].as_f64().unwrap() + 0.01);
    fs::write(
        root.join("metadata.json"),
        serde_json::to_vec_pretty(&metadata).unwrap(),
    )
    .unwrap();
    refresh_checksums(&root);
    let error = load_bundle(&root, &device).err().unwrap().to_string();
    assert!(error.contains("export logits mismatch"), "{error}");

    fs::copy(
        fixture_dir().join("metadata.json"),
        root.join("metadata.json"),
    )
    .unwrap();
    fs::remove_file(root.join("tokenizer.json")).unwrap();
    let error = load_bundle(&root, &device).err().unwrap().to_string();
    assert!(error.contains("tokenizer.json"), "{error}");
}
