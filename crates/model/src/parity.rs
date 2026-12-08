//! Differential tests against a frozen PyTorch run on the miniature GPT.
use super::*;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use safetensors::SafeTensors;
use std::collections::{BTreeMap, BTreeSet};

const WEIGHTS: &[u8] = include_bytes!("../../../tests/fixtures/gpt_mini/reference.safetensors");
const EXPECTED: &[u8] = include_bytes!("../../../tests/fixtures/gpt_mini/parity.safetensors");

#[derive(Deserialize)]
struct Cases {
    rows: Vec<Vec<i32>>,
    generation: Vec<Generation>,
}
#[derive(Deserialize)]
struct Generation {
    prompt: Vec<i32>,
    sequence: Vec<i32>,
}

pub(super) fn rows() -> Vec<Vec<i32>> {
    cases().rows
}
fn cases() -> Cases {
    serde_json::from_str(include_str!("../../../tests/fixtures/gpt_mini/parity.json")).unwrap()
}

pub(super) struct Comparison<'a> {
    pub(super) expected: SafeTensors<'a>,
    pub(super) seen: BTreeSet<String>,
    pub(super) maxima: BTreeMap<String, f32>,
}

impl Trace for Comparison<'_> {
    fn record<const D: usize>(&mut self, name: &str, value: &Tensor<D>) {
        assert!(self.seen.insert(name.into()), "duplicate {name}");
        let reference = self.expected.tensor(name).unwrap();
        assert_eq!(reference.shape(), value.dims(), "{name} shape");
        let data = value.to_data().try_to_vec::<f32>().unwrap();
        let category = name.split('.').next().unwrap();
        let maximum = self.maxima.entry(category.to_owned()).or_default();
        for (i, (&bytes, x)) in reference
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .zip(data)
            .enumerate()
        {
            let y = f32::from_le_bytes(bytes);
            let error = (x - y).abs();
            assert!(
                error <= 1e-5 + 1e-4 * y.abs(),
                "{name}[{i}]: {x} versus {y}"
            );
            *maximum = maximum.max(error);
        }
    }
}

impl Comparison<'_> {
    fn parameters(&mut self, model: &Gpt, gradients: Option<&GradientsParams>) {
        let prefix = if gradients.is_some() {
            "grad"
        } else {
            "updated"
        };
        macro_rules! check {
            ($name:expr,$param:expr $(,$transform:ident)?) => {{
                let param=&$param;
                let tensor=match gradients {
                    Some(grads)=>grads.get(param.id).unwrap(),
                    None=>param.val(),
                };
                self.record(&format!("{prefix}.{}",$name),&tensor$(.$transform())?);
            }};
        }
        check!("token.weight", model.token);
        check!("position.weight", model.position);
        for (i, block) in model.blocks.iter().enumerate() {
            for (name, linear) in [
                ("qkv", &block.qkv),
                ("proj", &block.proj),
                ("up", &block.up),
                ("down", &block.down),
            ] {
                check!(
                    format!("blocks.{i}.{name}.weight"),
                    linear.weight,
                    transpose
                );
                check!(
                    format!("blocks.{i}.{name}.bias"),
                    linear.bias.as_ref().unwrap()
                );
            }
            for (name, norm) in [("norm1", &block.norm1), ("norm2", &block.norm2)] {
                check!(format!("blocks.{i}.{name}.weight"), norm.gamma);
                check!(
                    format!("blocks.{i}.{name}.bias"),
                    norm.beta.as_ref().unwrap()
                );
            }
        }
        check!("norm.weight", model.norm.gamma);
        check!("norm.bias", model.norm.beta.as_ref().unwrap());
    }
}

#[test]
fn python_forward_backward_and_adamw() {
    let device = Device::flex().autodiff();
    let model = Gpt::load(WEIGHTS, &device).unwrap();
    let rows = cases().rows;
    let batch = rows.len();
    let time = rows[0].len() - 1;
    let ids = rows
        .iter()
        .flat_map(|r| r[..time].iter().copied())
        .collect::<Vec<_>>();
    let targets = rows
        .iter()
        .flat_map(|r| r[1..].iter().copied())
        .collect::<Vec<_>>();
    let mut compare = Comparison {
        expected: SafeTensors::deserialize(EXPECTED).unwrap(),
        seen: BTreeSet::new(),
        maxima: BTreeMap::new(),
    };
    let logits = model
        .forward_traced(&ids, batch, time, Precision::Fp32, &mut compare)
        .unwrap();
    compare.record("logits", &logits);
    let vocab = logits.dims()[2];
    let loss = CrossEntropyLossConfig::new().init(&device).forward(
        logits.reshape([batch * time, vocab]),
        Tensor::from_data(TensorData::new(targets, [batch * time]), &device),
    );
    compare.record("loss", &loss);
    let grads = GradientsParams::from_grads(loss.backward(), &model);
    compare.parameters(&model, Some(&grads));
    let mut optimizer = AdamWConfig::new()
        .with_epsilon(1e-8)
        .with_weight_decay(0.)
        .init();
    let updated = optimizer.step(0.001, model, grads);
    compare.parameters(&updated, None);
    assert_eq!(compare.seen.len(), compare.expected.len());
    println!("Maximum absolute differences: {:?}", compare.maxima);
}

#[test]
fn python_greedy_continuations() {
    let model = Gpt::load(WEIGHTS, &Device::flex()).unwrap();
    let [context, _] = model.position.shape().dims();
    for case in cases().generation {
        let mut ids = case.prompt;
        while ids.len() < case.sequence.len() {
            let window = &ids[ids.len().saturating_sub(context)..];
            let logits = model.forward(window, 1, window.len()).unwrap();
            let next = logits
                .narrow(1, window.len() - 1, 1)
                .argmax(2)
                .into_scalar::<i32>();
            ids.push(next);
        }
        assert_eq!(ids, case.sequence);
    }
}
