//! Run in a fresh Linux process per bundle to isolate load RSS and timing.
use anyhow::Result;
use burn::tensor::Device;
use oxygpt_inference::load_bundle;
use std::{path::Path, time::Instant};
fn main() -> Result<()> {
    let path = std::env::args()
        .nth(1)
        .ok_or_else(|| anyhow::anyhow!("missing bundle"))?;
    let mut times = Vec::new();
    for i in 0..8 {
        let start = Instant::now();
        let b = load_bundle(Path::new(&path), &Device::flex())?;
        if i >= 2 {
            times.push(start.elapsed().as_secs_f64() * 1000.);
        }
        if i == 0 {
            for line in std::fs::read_to_string("/proc/self/status")?
                .lines()
                .filter(|s| s.starts_with("VmRSS:") || s.starts_with("VmHWM:"))
            {
                eprintln!("{line}");
            }
        }
        if i == 7 {
            times.sort_by(f64::total_cmp);
            eprintln!(
                "{path} median ms {} weights {} bytes",
                (times[2] + times[3]) / 2.,
                b.metadata.parameters * 4
            );
            let logits = b
                .model
                .forward(&[1, 2, 3, 4, 5, 6, 7, 8], 1, 8)?
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| anyhow::anyhow!("{e:?}"))?;
            println!("{}", serde_json::to_string(&logits)?);
        }
    }
    Ok(())
}
