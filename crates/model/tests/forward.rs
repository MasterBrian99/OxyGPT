use burn::{module::Module, tensor::Device};
use oxygpt_model::{Config, Gpt};
use serde::Deserialize;

const FILE: &[u8] = include_bytes!("../../../tests/fixtures/gpt_mini/reference.safetensors");

fn tiny() -> Config {
    serde_json::from_str(include_str!("../../../tests/fixtures/gpt_mini/config.json")).unwrap()
}

#[derive(Deserialize)]
struct Example {
    ids: Vec<Vec<i32>>,
    logits: Vec<Vec<Vec<f32>>>,
}

#[test]
fn python_export_matches_cpu_logits() {
    let example: Example = serde_json::from_str(include_str!(
        "../../../tests/fixtures/gpt_mini/forward.json"
    ))
    .unwrap();
    let model = Gpt::load(FILE, &Device::flex()).unwrap();
    assert_eq!(model.num_params(), 752);
    let ids: Vec<_> = example.ids.into_iter().flatten().collect();
    let logits = model.forward(&ids, 2, 6).unwrap();
    assert_eq!(logits.dims(), [2, 6, 11]);
    let actual = logits.into_data().try_to_vec::<f32>().unwrap();
    let expected: Vec<_> = example.logits.into_iter().flatten().flatten().collect();
    assert_eq!(actual.len(), expected.len());
    assert!(actual.iter().all(|v| v.is_finite()));
    let error = actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f32::max);
    println!("maximum absolute logit difference {error:e}");
    assert!(error < 1e-6);
}

#[test]
fn causality_shapes_and_input_errors() {
    let model = Gpt::new(tiny(), &Device::flex()).unwrap();
    let run = |ids: &[i32]| {
        model
            .forward(ids, 1, ids.len())
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()
    };
    let before = run(&[0, 1, 2, 3, 4, 5]);
    let after = run(&[0, 1, 2, 6, 7, 8]);
    assert_eq!(&before[..33], &after[..33]);
    assert!(before.iter().all(|n| n.is_finite()));
    assert_eq!(run(&[10]).len(), 11);
    for (ids, b, t) in [
        (&[][..], 0, 1),
        (&[], 1, 0),
        (&[1], 2, 1),
        (&[0; 7], 1, 7),
        (&[-1], 1, 1),
        (&[11], 1, 1),
    ] {
        assert!(model.forward(ids, b, t).is_err());
    }
}

#[test]
fn config_and_nano_count() {
    let device = Device::flex();
    for cfg in [
        Config { heads: 0, ..tiny() },
        Config { heads: 3, ..tiny() },
        Config {
            layers: 0,
            ..tiny()
        },
        Config {
            ffn: usize::MAX,
            ..tiny()
        },
    ] {
        assert!(Gpt::new(cfg, &device).is_err());
    }
    let cfg = Config {
        vocab_size: 4096,
        kv_heads: None,
        context: 256,
        width: 128,
        layers: 4,
        heads: 4,
        ffn: 512,
    };
    let nano = Gpt::new(cfg, &device).unwrap();
    assert_eq!(nano.num_params(), 1_350_400);
    assert!(
        nano.forward(&[0, 4095], 1, 2)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );
}

#[test]
fn tiny_count_matches_config() {
    let cfg = Config {
        vocab_size: 4096,
        kv_heads: None,
        context: 256,
        width: 256,
        layers: 6,
        heads: 4,
        ffn: 1024,
    };
    let model = Gpt::new(cfg, &Device::flex()).unwrap();
    assert_eq!(model.num_params(), 5_853_184);
    assert_eq!(model.config(), cfg);
    assert!(
        model
            .forward(&[0, 4095], 1, 2)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );
}

#[test]
fn rejects_incompatible_or_corrupt_weights() {
    let mut bytes = FILE.to_vec();
    let offset = bytes
        .windows(14)
        .position(|s| s == b"orvaxis-gpt-v1")
        .unwrap();
    bytes[offset + 13] = b'2';
    assert!(Gpt::load(&bytes, &Device::flex()).is_err());
    assert!(Gpt::load(&FILE[..FILE.len() - 1], &Device::flex()).is_err());
    let mut bytes = FILE.to_vec();
    let end = bytes.len();
    bytes[end - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(Gpt::load(&bytes, &Device::flex()).is_err());
}

#[test]
fn modifying_an_unused_embedding_row_changes_its_output_column() {
    // The prompt never embeds token 10. Only the tied head can see this edit.
    let view = safetensors::SafeTensors::deserialize(FILE)
        .unwrap()
        .tensor("token.weight")
        .unwrap();
    let start = view.data().as_ptr() as usize - FILE.as_ptr() as usize + 10 * 8 * 4;
    let mut changed = FILE.to_vec();
    changed[start..start + 4].copy_from_slice(&10f32.to_le_bytes());
    let run = |bytes| {
        Gpt::load(bytes, &Device::flex())
            .unwrap()
            .forward(&[1], 1, 1)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()
    };
    let original = run(FILE);
    let updated = run(&changed);
    assert_eq!(&original[..10], &updated[..10]);
    assert!((original[10] - updated[10]).abs() > 1e-3);
}

#[test]
fn rust_export_preserves_every_python_weight() {
    use safetensors::SafeTensors;
    let bytes = Gpt::load(FILE, &Device::flex()).unwrap().export().unwrap();
    let output = SafeTensors::deserialize(&bytes).unwrap();
    let original = SafeTensors::deserialize(FILE).unwrap();
    assert_eq!(output.len(), original.len());
    for name in original.names() {
        let a = original.tensor(name).unwrap();
        let b = output.tensor(name).unwrap();
        assert_eq!(a.shape(), b.shape());
        assert_eq!(a.data(), b.data());
    }
    Gpt::load(&bytes, &Device::flex()).unwrap();
}
