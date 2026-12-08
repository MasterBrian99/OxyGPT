//! Pre-normalized decoder with adjacent-pair rotary positions and tied logits.
use super::*;
use anyhow::Context;
use burn::nn::Initializer;

#[derive(Module, Debug)]
struct RmsNorm {
    scale: Param<Tensor<1>>,
}

impl RmsNorm {
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let rms = (x.clone().square().mean_dim(2) + 1e-5).sqrt();
        (x / rms)
            * self
                .scale
                .val()
                .reshape([1, 1, self.scale.shape().dims::<1>()[0]])
    }
}

struct Rotary {
    sin: Tensor<5>,
    cos: Tensor<5>,
}

impl Rotary {
    fn new(offset: usize, time: usize, depth: usize, device: &Device) -> Self {
        let mut angles = Vec::with_capacity(time * depth / 2);
        for t in offset..offset + time {
            for i in (0..depth).step_by(2) {
                angles.push(t as f32 * 10000_f32.powf(-(i as f32) / depth as f32));
            }
        }
        let theta = Tensor::from_data(TensorData::new(angles, [1, 1, time, depth / 2, 1]), device);
        Self {
            sin: theta.clone().sin(),
            cos: theta.cos(),
        }
    }

    // Rotate each adjacent pair of [batch,heads,time,depth] by its own angle.
    fn apply(&self, x: Tensor<4>) -> Tensor<4> {
        let [b, h, t, d] = x.dims();
        let pairs = x.reshape([b, h, t, d / 2, 2]);
        let a = pairs.clone().narrow(4, 0, 1);
        let b_part = pairs.narrow(4, 1, 1);
        Tensor::cat(
            vec![
                a.clone() * self.cos.clone() - b_part.clone() * self.sin.clone(),
                a * self.sin.clone() + b_part * self.cos.clone(),
            ],
            4,
        )
        .reshape([b, h, t, d])
    }
}

#[derive(Module, Debug)]
struct Layer {
    attention_norm: RmsNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    ffn_norm: RmsNorm,
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Layer {
    fn projections(&self) -> [(&'static str, &Linear); 7] {
        [
            ("q", &self.q),
            ("k", &self.k),
            ("v", &self.v),
            ("out", &self.out),
            ("gate", &self.gate),
            ("up", &self.up),
            ("down", &self.down),
        ]
    }
    fn forward(
        &self,
        x: Tensor<3>,
        heads: usize,
        kv: usize,
        rotary: &Rotary,
        mut state: Attention<'_>,
        trace: &mut impl Trace,
    ) -> Tensor<3> {
        let [b, t, w] = x.dims();
        let d = w / heads;
        let norm = self.attention_norm.forward(x.clone());
        trace.record("norm1", &norm);
        let project = |linear: &Linear, h| {
            linear
                .forward(norm.clone())
                .reshape([b, t, h, d])
                .swap_dims(1, 2)
        };
        // Repeat each KV head contiguously for its group of query heads.
        let total = state.offset + t;
        // Cached GQA folds each query group into the matmul row axis.
        let groups = if state.layer.is_some() { heads / kv } else { 1 };
        let rows = groups * t;
        let share = |z: Tensor<4>| {
            if kv == heads || groups > 1 {
                z
            } else {
                z.reshape([b, kv, 1, total, d])
                    .repeat_dim(2, heads / kv)
                    .reshape([b, heads, total, d])
            }
        };
        let q = rotary.apply(project(&self.q, heads));
        let (k, v) = state.extend(rotary.apply(project(&self.k, kv)), project(&self.v, kv));
        let (k, v) = (share(k), share(v));
        trace.record("q", &q);
        trace.record("k", &k);
        trace.record("v", &v);
        let scores = q
            .reshape([b, heads / groups, rows, d])
            .matmul(k.transpose())
            .reshape([b, heads, t, total])
            / (d as f32).sqrt();
        let probs = activation::softmax(
            match state.mask {
                Some(mask) => scores.mask_fill(mask, f32::NEG_INFINITY),
                None => scores,
            },
            3,
        );
        let attention = self.out.forward(
            probs
                .reshape([b, heads / groups, rows, total])
                .matmul(v)
                .reshape([b, heads, t, d])
                .swap_dims(1, 2)
                .reshape([b, t, w]),
        );
        trace.record("attention", &attention);
        let x = x + attention;
        let norm = self.ffn_norm.forward(x.clone());
        trace.record("norm2", &norm);
        let hidden = activation::silu(self.gate.forward(norm.clone())) * self.up.forward(norm);
        let ffn = self.down.forward(hidden);
        trace.record("ffn", &ffn);
        x + ffn
    }
}

/// Bias-free causal decoder. The output projection shares the token table.
#[derive(Module, Debug)]
pub struct Llama {
    token: Param<Tensor<2>>,
    layers: Vec<Layer>,
    norm: RmsNorm,
    context: usize,
    heads: usize,
    kv_heads: usize,
}

impl Llama {
    pub(super) fn device(&self) -> Device {
        self.token.val().device()
    }
    /// Initialize unit scales and independent normal weights with standard deviation 0.02.
    pub fn new(c: Config, device: &Device) -> Result<Self> {
        c.validate()?;
        Self::build(c, &Weights::random(device))
    }

    pub(super) fn build(c: Config, weights: &Weights) -> Result<Self> {
        let kv_heads = c.kv_heads.context("missing Llama KV heads")?;
        let w = c.width;
        let kv = w / c.heads * kv_heads;
        let norm = |name: &str| -> Result<RmsNorm> {
            Ok(RmsNorm {
                scale: Param::from_tensor(weights.tensor(name, [w], Initializer::Ones)?),
            })
        };
        let mut layers = Vec::new();
        for i in 0..c.layers {
            let linear = |name: &str, input, output| -> Result<Linear> {
                let weight =
                    weights.matrix(&format!("layers.{i}.{name}.weight"), [output, input])?;
                Ok(Linear {
                    weight: Param::from_tensor(weight.transpose().detach()),
                    bias: None,
                })
            };
            layers.push(Layer {
                attention_norm: norm(&format!("layers.{i}.attention_norm.weight"))?,
                q: linear("q", w, w)?,
                k: linear("k", w, kv)?,
                v: linear("v", w, kv)?,
                out: linear("out", w, w)?,
                ffn_norm: norm(&format!("layers.{i}.ffn_norm.weight"))?,
                gate: linear("gate", w, c.ffn)?,
                up: linear("up", w, c.ffn)?,
                down: linear("down", c.ffn, w)?,
            });
        }
        Ok(Self {
            token: Param::from_tensor(weights.matrix("token.weight", [c.vocab_size, w])?),
            layers,
            norm: norm("norm.weight")?,
            context: c.context,
            heads: c.heads,
            kv_heads,
        })
    }

    /// Reconstruct the portable configuration from the actual weights.
    pub fn config(&self) -> Config {
        let [vocab_size, width] = self.token.shape().dims();
        Config {
            vocab_size,
            width,
            context: self.context,
            heads: self.heads,
            kv_heads: Some(self.kv_heads),
            layers: self.layers.len(),
            ffn: self.layers[0].up.weight.shape().dims::<2>()[1],
        }
    }

    /// Serialize tied FP32 weights with linear matrices in [out,in] order.
    pub fn export(&self) -> Result<Vec<u8>> {
        use weights::entry;
        let mut data = vec![
            ("token.weight".into(), entry(self.token.val())?),
            ("norm.weight".into(), entry(self.norm.scale.val())?),
        ];
        for (i, l) in self.layers.iter().enumerate() {
            for (name, linear) in l.projections() {
                data.push((
                    format!("layers.{i}.{name}.weight"),
                    entry(linear.weight.val().transpose())?,
                ));
            }
            for (name, norm) in [
                ("attention_norm", &l.attention_norm),
                ("ffn_norm", &l.ffn_norm),
            ] {
                data.push((
                    format!("layers.{i}.{name}.weight"),
                    entry(norm.scale.val())?,
                ));
            }
        }
        weights::encode(self.config(), data)
    }

    /// Map row-major IDs [batch,time] to raw FP32 logits [batch,time,vocab].
    pub fn forward(&self, ids: &[i32], batch: usize, time: usize) -> Result<Tensor<3>> {
        self.forward_traced(ids, batch, time, &mut ())
    }

    fn forward_traced(
        &self,
        ids: &[i32],
        batch: usize,
        time: usize,
        trace: &mut impl Trace,
    ) -> Result<Tensor<3>> {
        self.run(ids, batch, time, trace, (None, false))
    }
    pub(super) fn run(
        &self,
        ids: &[i32],
        batch: usize,
        time: usize,
        trace: &mut impl Trace,
        (mut cached, last): (Option<&mut KvCache<'_>>, bool),
    ) -> Result<Tensor<3>> {
        let offset = cached.as_ref().map_or(0, |c| c.offset);
        let total = offset + time;

        let [vocab, w] = self.token.shape().dims();
        ensure!(
            batch > 0
                && time > 0
                && time <= self.context
                && batch.checked_mul(time) == Some(ids.len()),
            "invalid batch or context shape"
        );
        ensure!(
            ids.iter().all(|&id| id >= 0 && (id as usize) < vocab),
            "token outside vocabulary"
        );
        let axis = vocab
            .max(w)
            .max(self.layers[0].up.weight.shape().dims::<2>()[1]);
        ensure!(
            ids.len() as u128 * (axis as u128).max(self.heads as u128 * total as u128)
                <= isize::MAX as u128 / 4,
            "activation size overflow"
        );
        let token = self.token.val();
        let device = token.device();
        let indices =
            Tensor::<2, Int>::from_data(TensorData::new(ids.to_vec(), [batch, time]), &device);
        let mut x = module::embedding(token.clone(), indices);
        trace.record("token", &x);
        let rotary = Rotary::new(offset, time, w / self.heads, &device);
        let mask = (time > 1).then(|| {
            Tensor::<2, Bool>::tril_mask([time, total], offset as i64, &device)
                .reshape([1, 1, time, total])
        });
        for (i, layer) in self.layers.iter().enumerate() {
            let state = Attention {
                offset,
                mask: mask.clone(),
                layer: cached.as_mut().map(|c| &mut c.layers[i]),
            };
            x = layer.forward(x, self.heads, self.kv_heads, &rotary, state, trace);
            trace.record("block", &x);
        }
        if last {
            x = x.narrow(1, time - 1, 1);
        }
        let norm = self.norm.forward(x);
        trace.record("final_norm", &norm);
        Ok(module::linear(norm, token.transpose(), None))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::nn::loss::CrossEntropyLossConfig;
    use burn::optim::{AdamWConfig, GradientsParams};

    fn config(kv_heads: usize) -> Config {
        Config {
            vocab_size: 11,
            context: 4,
            width: 16,
            layers: 1,
            heads: 4,
            ffn: 24,
            kv_heads: Some(kv_heads),
        }
    }
    #[test]
    fn dimensions_and_positions() {
        for kv in [0, 3, 5] {
            assert!(config(kv).validate().is_err());
        }
        let mut odd = config(2);
        odd.width = 12;
        assert!(odd.validate().is_err());
        let device = Device::flex();
        let pairs = Tensor::from_data([[[[1., 0., 1., 0.], [1., 0., 1., 0.]]]], &device);
        let actual = Rotary::new(0, 2, 4, &device)
            .apply(pairs)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let expected = [
            1.,
            0.,
            1.,
            0.,
            1f32.cos(),
            1f32.sin(),
            0.01f32.cos(),
            0.01f32.sin(),
        ];
        for (a, b) in actual.iter().zip(expected) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn causal_tied_decoder() {
        for kv in [1, 2, 4] {
            let model = Llama::new(config(kv), &Device::flex()).unwrap();
            assert_eq!(model.num_params(), 16 * (11 + 3 + 32 + 8 * kv + 72));
            let run = |ids: &[i32]| {
                model
                    .forward(ids, 2, 4)
                    .unwrap()
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap()
            };
            let a = run(&[1, 2, 3, 4, 5, 6, 7, 8]);
            let b = run(&[1, 2, 9, 0, 5, 6, 1, 2]);
            assert_eq!(a.len(), 88);
            assert!(a.iter().all(|v| v.is_finite()));
            for start in [0, 44] {
                assert_eq!(a[start..start + 22], b[start..start + 22]);
            }
            assert!(model.forward(&[11], 1, 1).is_err());
            assert!(model.forward(&[0; 5], 1, 5).is_err());
            assert_eq!(model.forward(&[0], 1, 1).unwrap().dims(), [1, 1, 11]);
        }
    }

    #[test]
    fn grouped_attention_learns_shifted_tokens() {
        let device = Device::flex().autodiff();
        device.seed(13);
        let mut model = Llama::new(config(2), &device).unwrap();
        let mut optimizer = AdamWConfig::new().with_weight_decay(0.).init();
        let criterion = CrossEntropyLossConfig::new().init(&device);
        let loss = |m: &Llama| {
            criterion.forward(
                m.forward(&[1, 2, 3, 4], 1, 4).unwrap().reshape([4, 11]),
                Tensor::from_data([2, 3, 4, 5], &device),
            )
        };
        let before = loss(&model).into_data().try_to_vec::<f32>().unwrap()[0];
        for _ in 0..10 {
            let grads = GradientsParams::from_grads(loss(&model).backward(), &model);
            model = optimizer.step(0.01, model, grads);
        }
        let after = loss(&model).into_data().try_to_vec::<f32>().unwrap()[0];
        println!("shifted loss {before} -> {after}");
        assert!(after < before);
    }
    #[test]
    fn pytorch_parity() {
        use crate::parity::{Comparison, rows};
        use safetensors::SafeTensors;
        const SOURCE: &[u8] =
            include_bytes!("../../../tests/fixtures/llama_mini/reference.safetensors");
        const EXPECTED: &[u8] =
            include_bytes!("../../../tests/fixtures/llama_mini/parity.safetensors");
        let device = Device::flex().autodiff();
        assert!(Gpt::load(SOURCE, &device).is_err());
        assert!(Decoder::load(&SOURCE[..SOURCE.len() - 1], &device).is_err());
        let Decoder::Llama(model) = Decoder::load(SOURCE, &device).unwrap() else {
            panic!("wrong architecture")
        };
        let mut compare = Comparison {
            expected: SafeTensors::deserialize(EXPECTED).unwrap(),
            seen: Default::default(),
            maxima: Default::default(),
        };
        let rows = rows();
        let (b, t) = (rows.len(), rows[0].len() - 1);
        let ids: Vec<_> = rows.iter().flat_map(|r| r[..t].iter().copied()).collect();
        let targets: Vec<_> = rows.iter().flat_map(|r| r[1..].iter().copied()).collect();
        let logits = model.forward_traced(&ids, b, t, &mut compare).unwrap();
        compare.record("logits", &logits);
        let loss = CrossEntropyLossConfig::new().init(&device).forward(
            logits.reshape([b * t, model.config().vocab_size]),
            Tensor::from_data(TensorData::new(targets, [b * t]), &device),
        );
        compare.record("loss", &loss);
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        let mut optimizer = AdamWConfig::new()
            .with_epsilon(1e-8)
            .with_weight_decay(0.)
            .init();
        let mut compare_params = |prefix: &str, m: &Llama, gradients: Option<&GradientsParams>| {
            macro_rules! check {
                ($name:expr,$p:expr $(,$transform:ident)?) => {{
                    let param=&$p;
                    let value=if let Some(grads)=gradients{grads.get(param.id).unwrap()}else{param.val()};
                    compare.record(&format!("{prefix}.{}.weight",$name),&value$(.$transform())?);
                }}
            }
            check!("token", m.token);
            check!("norm", m.norm.scale);
            for (i, l) in m.layers.iter().enumerate() {
                check!(format!("layers.{i}.attention_norm"), l.attention_norm.scale);
                check!(format!("layers.{i}.ffn_norm"), l.ffn_norm.scale);
                for (name, p) in l.projections() {
                    check!(format!("layers.{i}.{name}"), p.weight, transpose);
                }
            }
        };
        compare_params("grad", &model, Some(&grads));
        let updated = optimizer.step(0.001, model, grads);
        compare_params("updated", &updated, None);
        assert_eq!(compare.seen.len(), compare.expected.len());
        println!("Llama max absolute discrepancies {:?}", compare.maxima);
    }
}
