//! Contiguous FP32 matrices and a private reverse-mode tape for bigram training.
use anyhow::{Result, ensure};

/// Owned, finite, nonempty row-major matrix. Clone copies the storage.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

fn count(r: usize, c: usize) -> Result<usize> {
    ensure!(
        r > 0 && c > 0 && r <= isize::MAX as usize / 4 / c,
        "invalid FP32 shape [{r},{c}]"
    );
    Ok(r * c)
}

impl Matrix {
    /// Take ownership without copying.
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self> {
        ensure!(count(rows, cols)? == data.len(), "storage length mismatch");
        ensure!(data.iter().all(|x| x.is_finite()), "nonfinite value");
        Ok(Self { rows, cols, data })
    }
    /// Dimensions in storage order.
    pub fn shape(&self) -> [usize; 2] {
        [self.rows, self.cols]
    }
    /// Element strides, at offset zero.
    pub fn strides(&self) -> [usize; 2] {
        [self.cols, 1]
    }
    /// Borrow flat storage.
    pub fn values(&self) -> &[f32] {
        &self.data
    }
    fn index(&self, i: usize, j: usize) -> usize {
        i * self.cols + j
    }
    /// Product [m,k] @ [k,n] -> [m,n].
    pub fn matmul(&self, b: &Self) -> Result<Self> {
        ensure!(self.cols == b.rows, "matmul inner dimensions differ");
        let mut out = vec![0.; count(self.rows, b.cols)?];
        for i in 0..self.rows {
            for k in 0..self.cols {
                for j in 0..b.cols {
                    out[i * b.cols + j] += self.data[self.index(i, k)] * b.data[b.index(k, j)];
                }
            }
        }
        Self::new(self.rows, b.cols, out)
    }
    /// Functional SGD update. Parameters remain untouched on failure.
    pub fn sgd(&self, g: &Self, rate: f32) -> Result<Self> {
        ensure!(
            rate.is_finite() && rate > 0. && self.shape() == g.shape(),
            "invalid SGD rate or shape"
        );
        Self::new(
            self.rows,
            self.cols,
            self.data
                .iter()
                .zip(&g.data)
                .map(|(x, y)| x - rate * y)
                .collect(),
        )
    }
}

enum Op {
    Leaf,
    Add(usize, usize),
    Product(usize, usize),
    Loss(usize, Vec<f32>),
}
#[derive(Default)]
struct Tape(Vec<(Matrix, Op)>);
impl Tape {
    fn push(&mut self, x: Matrix, op: Op) -> usize {
        let id = self.0.len();
        self.0.push((x, op));
        id
    }
    fn at(&self, id: usize) -> &Matrix {
        &self.0[id].0
    }
    fn product(&mut self, a: usize, b: usize) -> Result<usize> {
        Ok(self.push(self.at(a).matmul(self.at(b))?, Op::Product(a, b)))
    }
    // Broadcast the right argument over rows, or add equal shapes.
    fn add(&mut self, a: usize, b: usize) -> Result<usize> {
        let (x, y) = (self.at(a), self.at(b));
        ensure!(
            x.cols == y.cols && (y.rows == 1 || x.rows == y.rows),
            "invalid row broadcast"
        );
        let z = Matrix::new(
            x.rows,
            x.cols,
            x.data
                .iter()
                .zip(y.data.iter().cycle())
                .map(|(v, w)| v + w)
                .collect(),
        )?;
        Ok(self.push(z, Op::Add(a, b)))
    }
    // Store the softmax residual for the reverse pass.
    fn loss(&mut self, a: usize, targets: &[usize]) -> Result<usize> {
        let x = self.at(a);
        ensure!(targets.len() == x.rows, "target count mismatch");
        let mut value = 0.;
        let mut residual = Vec::with_capacity(x.data.len());
        for (row, &t) in x.data.chunks_exact(x.cols).zip(targets) {
            ensure!(t < x.cols, "target outside vocabulary");
            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = row.iter().map(|v| (v - m).exp()).sum();
            value += ((m - row[t]) + sum.ln()) / x.rows as f32;
            for (j, v) in row.iter().enumerate() {
                residual.push(((v - m).exp() / sum - f32::from(j == t)) / x.rows as f32);
            }
        }
        Ok(self.push(Matrix::new(1, 1, vec![value])?, Op::Loss(a, residual)))
    }
    // Append order is topological. Separate additions also handle a == b.
    fn backward(&self, root: usize) -> Result<Vec<Matrix>> {
        ensure!(self.at(root).shape() == [1, 1], "scalar root required");
        let mut g: Vec<_> = self.0.iter().map(|(x, _)| vec![0.; x.data.len()]).collect();
        g[root][0] = 1.;
        for id in (0..=root).rev() {
            match &self.0[id].1 {
                Op::Leaf => (),
                Op::Loss(a, d) => {
                    for (i, v) in d.iter().enumerate() {
                        g[*a][i] += g[id][0] * v
                    }
                }
                Op::Add(a, b) => {
                    for i in 0..g[id].len() {
                        let j = i % g[*b].len();
                        g[*a][i] += g[id][i];
                        g[*b][j] += g[id][i];
                    }
                }
                Op::Product(a, b) => {
                    let (x, y) = (self.at(*a), self.at(*b));
                    for i in 0..x.rows {
                        for j in 0..y.cols {
                            let upstream = g[id][i * y.cols + j];
                            for k in 0..x.cols {
                                let l = x.index(i, k);
                                let r = y.index(k, j);
                                g[*a][l] += upstream * y.data[r];
                                g[*b][r] += upstream * x.data[l];
                            }
                        }
                    }
                }
            }
        }
        self.0
            .iter()
            .zip(g)
            .map(|((x, _), v)| Matrix::new(x.rows, x.cols, v))
            .collect()
    }
}

/// Mean next-token loss, logits, and gradients for X @ W + bias.
/// X is [positions,vocabulary], W [vocabulary,vocabulary], bias [1,vocabulary].
pub fn bigram(
    x: &Matrix,
    w: &Matrix,
    b: &Matrix,
    targets: &[usize],
) -> Result<(f32, Matrix, Matrix, Matrix)> {
    ensure!(
        w.rows == w.cols && b.rows == 1,
        "expected square weights and row bias"
    );
    let mut tape = Tape::default();
    let input = tape.push(x.clone(), Op::Leaf);
    let weights = tape.push(w.clone(), Op::Leaf);
    let bias = tape.push(b.clone(), Op::Leaf);
    let p = tape.product(input, weights)?;
    let z = tape.add(p, bias)?;
    let loss = tape.loss(z, targets)?;
    let mut g = tape.backward(loss)?;
    let db = g.swap_remove(bias);
    let dw = g.swap_remove(weights);
    Ok((tape.at(loss).data[0], tape.0.swap_remove(z).0, dw, db))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn storage_and_contracts() -> Result<()> {
        for (r, c) in [(0, 1), (1, 0), (usize::MAX, 2), (1, usize::MAX), (2, 1)] {
            assert!(Matrix::new(r, c, vec![1.]).is_err());
        }
        assert!(Matrix::new(1, 1, vec![f32::NAN]).is_err());
        let a = Matrix::new(1, 2, vec![-3., 4.])?;
        assert_eq!(a.strides(), [2, 1]);
        assert!(a.matmul(&a).is_err());
        assert_eq!(a.matmul(&Matrix::new(2, 2, vec![1., 0., 0., 1.])?)?, a);
        assert_eq!(a.matmul(&Matrix::new(2, 1, vec![0., 0.])?)?.values(), [0.]);
        assert!(a.sgd(&a, 0.).is_err());
        assert!(a.sgd(&a, f32::INFINITY).is_err());
        let mut tape = Tape::default();
        let i = tape.push(a, Op::Leaf);
        let j = tape.push(Matrix::new(2, 2, vec![0.; 4])?, Op::Leaf);
        assert!(tape.add(i, j).is_err());
        assert!(tape.backward(i).is_err());
        assert!(tape.loss(i, &[]).is_err());
        assert!(tape.loss(i, &[2]).is_err());
        Ok(())
    }
    #[test]
    fn stable_loss() -> Result<()> {
        let mut t = Tape::default();
        let x = t.push(Matrix::new(2, 2, vec![1e7, 1e7, 1000., -1000.])?, Op::Leaf);
        let l = t.loss(x, &[0, 1])?;
        assert_eq!(t.at(l).data[0], 1000. + 0.5 * 2f32.ln());
        assert_eq!(t.backward(l)?[x].values(), [-0.25, 0.25, 0.5, -0.5]);
        Ok(())
    }
    #[test]
    fn shared_paths_and_fresh_gradients() -> Result<()> {
        let mut t = Tape::default();
        let x = t.push(Matrix::new(1, 1, vec![3.])?, Op::Leaf);
        let p = t.product(x, x)?;
        let q = t.add(x, x)?;
        let y = t.add(p, q)?;
        assert_eq!(t.at(y).values(), [15.]);
        for _ in 0..2 {
            assert_eq!(t.backward(y)?[x].values(), [8.]);
        }
        Ok(())
    }
    #[test]
    fn central_differences() -> Result<()> {
        fn graph(v: &[f32]) -> Result<(Tape, usize)> {
            let mut t = Tape::default();
            let x = t.push(Matrix::new(2, 3, v[..6].to_vec())?, Op::Leaf);
            let w = t.push(Matrix::new(3, 2, v[6..12].to_vec())?, Op::Leaf);
            let b = t.push(Matrix::new(1, 2, v[12..].to_vec())?, Op::Leaf);
            let p = t.product(x, w)?;
            let z = t.add(p, b)?;
            let l = t.loss(z, &[0, 1])?;
            Ok((t, l))
        }
        let v = [
            0.2, -0.3, 0.4, 0.8, 0.1, -0.6, 0.7, 0.2, -0.4, 0.5, 0.6, -0.3, 0.1, -0.2,
        ];
        let (t, l) = graph(&v)?;
        let mut max = 0f32;
        let mut rel = 0f32;
        for (i, &g) in t.backward(l)?[..3]
            .iter()
            .flat_map(Matrix::values)
            .enumerate()
        {
            let f = |h| -> Result<f32> {
                let mut u = v;
                u[i] += h;
                let (t, l) = graph(&u)?;
                Ok(t.at(l).data[0])
            };
            let d = (f(0.005)? - f(-0.005)?) / 0.01;
            max = max.max((d - g).abs());
            rel = rel.max((d - g).abs() / d.abs());
            assert!((d - g).abs() < 3e-5);
        }
        println!("central abs={max:e} rel={rel:e}");
        Ok(())
    }
}
