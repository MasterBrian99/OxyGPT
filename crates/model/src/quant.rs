//! Canonical symmetric weight-only SafeTensors codec.
use super::{Config, Decoder};
use anyhow::{Result, ensure};
use burn::tensor::Device;
use safetensors::{
    Dtype, SafeTensors,
    tensor::{TensorView, serialize},
};
use std::collections::{BTreeMap, HashMap};

/// Single header key binds the layout, orientation and scale policy to v1.
pub const SCHEME: &str = "orvaxis-i8-row-v1";

fn channel(row: &[f32]) -> Result<(Vec<u8>, f32)> {
    ensure!(
        !row.is_empty() && row.iter().all(|x| x.is_finite()),
        "invalid channel"
    );
    let peak = row.iter().map(|x| x.abs()).fold(0., f32::max);
    let scale = if peak == 0. { 1. } else { peak / 127. };
    ensure!(
        scale > 0. && (127. * scale).is_finite(),
        "unrepresentable scale"
    );
    let codes = row
        .iter()
        .map(|x| (x / scale).round_ties_even().clamp(-127., 127.) as i8 as u8)
        .collect();
    Ok((codes, scale))
}

impl Decoder {
    /// Export matrices as signed bytes and vectors as FP32. Store tied weights once.
    pub fn export_int8(&self) -> Result<Vec<u8>> {
        let bytes = self.export()?;
        let file = SafeTensors::deserialize(&bytes)?;
        let mut entries = BTreeMap::new();
        for (name, t) in file.tensors() {
            let shape = t.shape().to_vec();
            if let &[rows, cols] = shape.as_slice() {
                let mut codes = Vec::with_capacity(rows * cols);
                let mut scales = Vec::with_capacity(rows * 4);
                for row in t.data().chunks_exact(cols * 4) {
                    let values = row
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .copied()
                        .map(f32::from_le_bytes)
                        .collect::<Vec<_>>();
                    let (q, s) = channel(&values)?;
                    codes.extend(q);
                    scales.extend(s.to_le_bytes());
                }
                entries.insert(format!("{name}.scale"), (Dtype::F32, vec![rows], scales));
                entries.insert(name, (Dtype::I8, shape, codes));
            } else {
                entries.insert(name, (Dtype::F32, shape, t.data().to_vec()));
            }
        }
        let views = entries
            .iter()
            .map(|(n, (d, s, b))| Ok((n, TensorView::new(*d, s.clone(), b)?)))
            .collect::<Result<Vec<_>>>()?;
        Ok(serialize(
            views,
            Some(HashMap::from([(
                SCHEME.into(),
                serde_json::to_string(&self.config())?,
            )])),
        )?)
    }
    /// Validate the v1 row layout and expand one tensor at a time on load.
    pub fn load_int8(bytes: &[u8], device: &Device) -> Result<Self> {
        let (_, header) = SafeTensors::read_metadata(bytes)?;
        let meta = header
            .metadata()
            .as_ref()
            .filter(|m| m.len() == 1)
            .and_then(|m| m.get(SCHEME))
            .ok_or_else(|| anyhow::anyhow!("invalid INT8 scheme"))?;
        let cfg: Config = serde_json::from_str(meta)?;
        cfg.validate()?;
        let file = SafeTensors::deserialize(bytes)?;
        let count = if cfg.kv_heads.is_some() {
            3 + 16 * cfg.layers as u128
        } else {
            6 + 16 * cfg.layers as u128
        };
        ensure!(file.len() as u128 == count, "invalid INT8 tensor count");
        Self::build(cfg, &super::Weights::int8(file, device))
    }
}

pub(super) fn expand(
    file: &SafeTensors<'_>,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    let t = file.tensor(name)?;
    let s = file.tensor(&format!("{name}.scale"))?;
    ensure!(
        t.dtype() == Dtype::I8
            && t.shape() == [rows, cols]
            && s.dtype() == Dtype::F32
            && s.shape() == [rows]
            && cols > 0,
        "invalid INT8 layout for {name}"
    );
    let mut values = Vec::with_capacity(t.data().len());
    for (row, scale) in t.data().chunks_exact(cols).zip(s.data().as_chunks::<4>().0) {
        let scale = f32::from_le_bytes(*scale);
        ensure!(
            scale.is_finite() && scale > 0. && !row.contains(&128),
            "invalid scale or code for {name}"
        );
        values.extend(row.iter().map(|&x| x as i8 as f32 * scale));
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn boundaries() {
        assert_eq!(channel(&[0., 0.]).unwrap(), (vec![0, 0], 1.));
        for a in [1e-30, 127., 1e30] {
            let (q, s) = channel(&[-a, 0., a, a * 0.2]).unwrap();
            assert_eq!(&q[..3], &[129, 0, 127]);
            assert!((q[3] as f32 * s - a * 0.2).abs() <= s / 2.);
        }
        for x in [f32::INFINITY, f32::NAN, f32::from_bits(1)] {
            assert!(channel(&[x]).is_err());
        }
    }
    #[test]
    fn malformed() {
        for (q, s) in [
            (128, 1.),
            (1, 0.),
            (1, -1.),
            (1, f32::NAN),
            (1, f32::INFINITY),
        ] {
            let code = [q];
            let scale = s.to_le_bytes();
            let bytes = serialize(
                [
                    ("x", TensorView::new(Dtype::I8, vec![1, 1], &code).unwrap()),
                    (
                        "x.scale",
                        TensorView::new(Dtype::F32, vec![1], &scale).unwrap(),
                    ),
                ],
                None,
            )
            .unwrap();
            let file = SafeTensors::deserialize(&bytes).unwrap();
            assert!(expand(&file, "x", 1, 1).is_err());
            assert!(expand(&file, "x", 2, 1).is_err());
        }
    }
}
