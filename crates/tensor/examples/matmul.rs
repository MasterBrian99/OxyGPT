//! Single-thread CPU matmul, including output allocation and drop.
use burn::tensor::{Device, Tensor, TensorData};
use oxygpt_tensor::Matrix;
use std::{hint::black_box, time::Instant};

fn measure<T>(name: &str, mut run: impl FnMut() -> T) {
    for _ in 0..10 {
        black_box(run());
    }
    let mut samples = [0u128; 51];
    for s in &mut samples {
        let start = Instant::now();
        black_box(run());
        *s = start.elapsed().as_nanos();
    }
    println!("{name} ns {samples:?}");
    samples.sort();
    println!(
        "{name} p10/50/90 {} {} {}",
        samples[5], samples[25], samples[45]
    );
}
fn main() -> anyhow::Result<()> {
    let matrix = |r, c| {
        Matrix::new(
            r,
            c,
            (0..r * c).map(|i| ((i % 17) as f32 - 8.) / 16.).collect(),
        )
    };
    let a = matrix(64, 128)?;
    let b = matrix(128, 64)?;
    let device = Device::flex();
    let tensor = |m: &Matrix| {
        Tensor::<2>::from_data(TensorData::new(m.values().to_vec(), m.shape()), &device)
    };
    let x = tensor(&a);
    let y = tensor(&b);
    let flex = || x.clone().matmul(y.clone());
    assert_eq!(
        a.matmul(&b)?.values(),
        flex().to_data().try_to_vec::<f32>()?
    );
    measure("custom", || a.matmul(&b));
    measure("flex", flex);
    for line in std::fs::read_to_string("/proc/self/status")?
        .lines()
        .filter(|l| l.starts_with("VmHWM"))
    {
        println!("{line}");
    }
    Ok(())
}
