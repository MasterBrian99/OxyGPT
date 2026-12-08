use super::Config;
use anyhow::{Context, Result, ensure};
use burn::module::Param;
use burn::nn::{Initializer, LayerNorm, LayerNormConfig, Linear};
use burn::tensor::{Device, Tensor, TensorData};
use safetensors::{Dtype, SafeTensors};

pub(super) struct Weights<'a> {
    int8: bool,
    file: Option<SafeTensors<'a>>,
    device: &'a Device,
}

impl<'a> Weights<'a> {
    pub fn int8(file: SafeTensors<'a>, device: &'a Device) -> Self {
        Self {
            int8: true,
            file: Some(file),
            device,
        }
    }
    pub fn random(device: &'a Device) -> Self {
        Self {
            int8: false,
            file: None,
            device,
        }
    }

    pub fn open(bytes: &'a [u8], device: &'a Device) -> Result<(Config, Self)> {
        let (_, header) = SafeTensors::read_metadata(bytes)?;
        let meta = header
            .metadata()
            .as_ref()
            .context("missing model metadata")?;
        let cfg: Config =
            serde_json::from_str(meta.get("config").context("missing model config")?)?;
        cfg.validate()?;
        ensure!(
            meta.get("format").map(String::as_str) == Some(cfg.format()),
            "unsupported model format"
        );
        let file = SafeTensors::deserialize(bytes)?;
        ensure!(
            file.len() as u128
                == if cfg.kv_heads.is_some() {
                    2 + 9 * cfg.layers as u128
                } else {
                    4 + 12 * cfg.layers as u128
                },
            "unexpected tensor count"
        );
        Ok((
            cfg,
            Self {
                int8: false,
                file: Some(file),
                device,
            },
        ))
    }

    pub(super) fn tensor<const D: usize>(
        &self,
        name: &str,
        shape: [usize; D],
        init: Initializer,
    ) -> Result<Tensor<D>> {
        let Some(file) = &self.file else {
            return Ok(init.init(shape, self.device).val());
        };
        let values: Vec<f32> = if let (true, [rows, cols]) = (self.int8, shape.as_slice()) {
            super::quant::expand(file, name, *rows, *cols)?
        } else {
            let view = file.tensor(name)?;
            ensure!(
                view.dtype() == Dtype::F32 && view.shape() == shape,
                "invalid dtype or shape for {name}"
            );
            view.data()
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect()
        };
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "nonfinite weight in {name}"
        );
        Ok(Tensor::from_data(
            TensorData::new(values, shape),
            self.device,
        ))
    }

    pub fn matrix(&self, name: &str, shape: [usize; 2]) -> Result<Tensor<2>> {
        self.tensor(
            name,
            shape,
            Initializer::Normal {
                mean: 0.,
                std: 0.02,
            },
        )
    }

    pub fn linear(&self, name: &str, input: usize, output: usize) -> Result<Linear> {
        Ok(Linear {
            weight: Param::from_tensor(
                self.matrix(&format!("{name}.weight"), [output, input])?
                    .transpose()
                    .detach(),
            ),
            bias: Some(Param::from_tensor(self.tensor(
                &format!("{name}.bias"),
                [output],
                Initializer::Zeros,
            )?)),
        })
    }

    pub fn norm(&self, name: &str, width: usize) -> Result<LayerNorm> {
        let mut norm = LayerNormConfig::new(width).init(self.device);
        if self.file.is_some() {
            norm.gamma = Param::from_tensor(self.tensor(
                &format!("{name}.weight"),
                [width],
                Initializer::Ones,
            )?);
            norm.beta = Some(Param::from_tensor(self.tensor(
                &format!("{name}.bias"),
                [width],
                Initializer::Zeros,
            )?));
        }
        Ok(norm)
    }
}

pub(super) fn entry<const D: usize>(tensor: Tensor<D>) -> Result<(Vec<usize>, Vec<u8>)> {
    let shape = tensor.dims().to_vec();
    let values = tensor
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "nonfinite export weight"
    );
    Ok((
        shape,
        values.into_iter().flat_map(f32::to_le_bytes).collect(),
    ))
}
type Entry = (String, (Vec<usize>, Vec<u8>));
pub(super) fn encode(cfg: Config, data: Vec<Entry>) -> Result<Vec<u8>> {
    use safetensors::tensor::{TensorView, serialize};
    use std::collections::HashMap;
    let views = data
        .iter()
        .map(|(name, (shape, bytes))| {
            Ok((name, TensorView::new(Dtype::F32, shape.clone(), bytes)?))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(serialize(
        views,
        Some(HashMap::from([
            ("format".into(), cfg.format().into()),
            ("config".into(), serde_json::to_string(&cfg)?),
        ])),
    )?)
}
impl super::Gpt {
    /// Serialize canonical CPU FP32 weights with the tied vocabulary table stored once.
    pub fn export(&self) -> Result<Vec<u8>> {
        let mut data = vec![
            ("token.weight".to_string(), entry(self.token.val())?),
            ("position.weight".into(), entry(self.position.val())?),
        ];
        for (i, b) in self.blocks.iter().enumerate() {
            for (name, l) in [
                ("qkv", &b.qkv),
                ("proj", &b.proj),
                ("up", &b.up),
                ("down", &b.down),
            ] {
                data.push((
                    format!("blocks.{i}.{name}.weight"),
                    entry(l.weight.val().transpose())?,
                ));
                data.push((
                    format!("blocks.{i}.{name}.bias"),
                    entry(l.bias.as_ref().context("missing linear bias")?.val())?,
                ));
            }
        }
        for (name, n) in self
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(i, b)| {
                [
                    (format!("blocks.{i}.norm1"), &b.norm1),
                    (format!("blocks.{i}.norm2"), &b.norm2),
                ]
            })
            .chain(std::iter::once(("norm".into(), &self.norm)))
        {
            data.push((format!("{name}.weight"), entry(n.gamma.val())?));
            data.push((
                format!("{name}.bias"),
                entry(n.beta.as_ref().context("missing normalization bias")?.val())?,
            ));
        }
        encode(self.config(), data)
    }
}
