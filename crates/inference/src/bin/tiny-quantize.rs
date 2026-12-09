//! Convert an existing portable FP32 bundle to weight-only INT8.
use std::path::Path;
fn main() -> anyhow::Result<()> {
    let args = std::env::args_os().collect::<Vec<_>>();
    anyhow::ensure!(args.len() == 3, "usage: tiny-quantize SOURCE NEW_DIRECTORY");
    oxygpt_inference::bundle::quantize(Path::new(&args[1]), Path::new(&args[2]))
}
