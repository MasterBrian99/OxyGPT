//! Request-local FP32 key/value storage.
use super::*;

/// A fixed rectangular batch bound to a single immutable decoder.
pub struct KvCache<'a> {
    model: &'a Decoder,
    batch: usize,
    capacity: usize,
    pub(super) offset: usize,
    pub(super) layers: Vec<LayerCache>,
}

pub(super) struct LayerCache {
    // Both tensors are [batch, kv_heads, capacity, head_depth].
    storage: Option<(Tensor<4>, Tensor<4>)>,
}

impl Decoder {
    /// Allocate an empty cache on the model device.
    pub fn cache(&self, batch: usize, capacity: usize) -> Result<KvCache<'_>> {
        let c = self.config();
        ensure!(
            batch > 0 && (1..=c.context).contains(&capacity),
            "invalid cache dimensions"
        );
        let shape = [
            batch,
            c.kv_heads.unwrap_or(c.heads),
            capacity,
            c.width / c.heads,
        ];
        ensure!(
            shape
                .iter()
                .try_fold(8 * c.layers, |n, &d| n.checked_mul(d))
                .is_some_and(|n| n <= isize::MAX as usize),
            "cache size overflow"
        );
        let device = match self {
            Self::Gpt(m) => m.token.val().device(),
            Self::Llama(m) => m.device(),
        };
        let layers = (0..c.layers)
            .map(|_| LayerCache {
                storage: Some((Tensor::zeros(shape, &device), Tensor::zeros(shape, &device))),
            })
            .collect();
        Ok(KvCache {
            model: self,
            batch,
            capacity,
            offset: 0,
            layers,
        })
    }
}

impl KvCache<'_> {
    /// Number of valid positions in each row.
    pub fn position(&self) -> usize {
        self.offset
    }
    /// Invalidate all positions while retaining storage.
    pub fn reset(&mut self) {
        self.offset = 0
    }
    /// Tensor payload bytes, excluding allocator padding and scratch space.
    pub fn storage_bytes(&self) -> usize {
        self.layers
            .iter()
            .filter_map(|l| l.storage.as_ref())
            .map(|(k, v)| {
                k.dtype().size() * k.dims().iter().product::<usize>()
                    + v.dtype().size() * v.dims().iter().product::<usize>()
            })
            .sum()
    }
    /// Append [batch,time] row-major IDs and return [batch,time,vocab] logits.
    pub fn append(&mut self, ids: &[i32], time: usize) -> Result<Tensor<3>> {
        self.run(ids, time, false)
    }
    /// Append a chunk and project only its final position for sampling.
    pub fn last(&mut self, ids: &[i32], time: usize) -> Result<Tensor<3>> {
        self.run(ids, time, true)
    }
    fn run(&mut self, ids: &[i32], time: usize, last: bool) -> Result<Tensor<3>> {
        ensure!(
            time <= self.capacity - self.offset,
            "cache capacity exceeded"
        );
        let batch = self.batch;
        let out = match self.model {
            Decoder::Gpt(m) => m.run(
                ids,
                batch,
                time,
                Precision::Fp32,
                &mut (),
                (Some(self), last),
            ),
            Decoder::Llama(m) => m.run(ids, batch, time, &mut (), (Some(self), last)),
        }?;
        self.offset += time;
        Ok(out)
    }
}

pub(super) struct Attention<'a> {
    pub mask: Option<Tensor<4, Bool>>,
    pub layer: Option<&'a mut LayerCache>,
    pub offset: usize,
}
impl Attention<'_> {
    pub fn extend(&mut self, k: Tensor<4>, v: Tensor<4>) -> (Tensor<4>, Tensor<4>) {
        let Some(layer) = &mut self.layer else {
            return (k, v);
        };
        let [b, h, t, d] = k.dims();
        let end = self.offset + t;
        let write = |buf: Tensor<4>, x| buf.slice_assign([0..b, 0..h, self.offset..end, 0..d], x);
        let (keys, values) = layer
            .storage
            .take()
            .expect("layer buffers always restored before returning");
        let keys = write(keys, k);
        let values = write(values, v);
        let prefix = (
            keys.clone().narrow(2, 0, end),
            values.clone().narrow(2, 0, end),
        );
        layer.storage = Some((keys, values));
        prefix
    }
}
