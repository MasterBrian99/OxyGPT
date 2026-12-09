//! Paired CPU measurements and every-step verification on portable bundles.
use anyhow::{Result, ensure};
use burn::tensor::Device;
use oxygpt_inference::{GenerateOptions, generate_with_cache, load_bundle};
use std::{path::Path, time::Instant};

fn main() -> Result<()> {
    for path in std::env::args().skip(1) {
        let bundle = load_bundle(Path::new(&path), &Device::flex())?;
        let m = &bundle.model;
        let c = m.config();
        println!("{path} {}", bundle.model_sha256);
        let ids = bundle
            .tokenizer
            .encode_ids(&"Once upon a time there lived a little rabbit. ".repeat(20))?;
        let cases = if c.context >= 96 {
            [(4, 8), (64, 8), (64, 32)]
        } else {
            [(1, 4), (8, 4), (8, 8)]
        };
        for (p, n) in cases {
            ensure!(p + n <= c.context && p <= ids.len(), "bundle too small");
            let prompt = &ids[..p];
            let opts = GenerateOptions {
                max_new_tokens: n,
                ..Default::default()
            };
            let baseline = generate_with_cache(m, prompt, &opts, false, |_| Ok(()))?;
            let sequence: Vec<_> = baseline.token_ids().iter().map(|&x| x as i32).collect();
            let mut cache = m.cache(1, p + n)?;
            let bytes = cache.storage_bytes();
            ensure!(
                bytes
                    == 8 * c.layers * (p + n) * c.kv_heads.unwrap_or(c.heads) * (c.width / c.heads)
            );
            let mut sampling_cache = m.cache(1, p + n)?;
            let mut peak = 0f32;
            for end in p..p + n {
                let start = cache.position();
                let cached = cache.append(&sequence[start..end], end - start)?;
                let full = m
                    .forward(&sequence[..end], 1, end)?
                    .narrow(1, start, end - start);
                let last = sampling_cache.last(&sequence[start..end], end - start)?;
                let final_row = full.clone().narrow(1, end - start - 1, 1);
                let uncached = m.forward_last(&sequence[..end], 1, end)?;
                for diff in [
                    cached - full,
                    last - final_row.clone(),
                    uncached - final_row,
                ] {
                    for e in diff.abs().into_data().try_to_vec::<f32>().unwrap() {
                        ensure!(e <= 1e-4, "logit error {e}");
                        peak = peak.max(e);
                    }
                }
            }
            println!("P{p} N{n} bytes {bytes} max {peak:e}");
            drop(cache);
            drop(sampling_cache);
            let mut samples = [
                [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
                Default::default(),
            ];
            for rep in 0..8 {
                for i in [rep % 2, 1 - rep % 2] {
                    let cached = i == 1;
                    let start = Instant::now();
                    let out = if cached {
                        m.cache(1, p + n)?.last(&sequence[..p], p)?
                    } else {
                        m.forward_last(&sequence[..p], 1, p)?
                    };
                    std::hint::black_box(out.into_data());
                    let prefill = start.elapsed().as_secs_f64() * 1000.;
                    let start = Instant::now();
                    let mut first = None;
                    let result = generate_with_cache(m, prompt, &opts, cached, |_| {
                        first.get_or_insert_with(|| start.elapsed());
                        Ok(())
                    })?;
                    let elapsed = start.elapsed().as_secs_f64() * 1000.;
                    ensure!(result == baseline);
                    let ttft = first.unwrap().as_secs_f64() * 1000.;
                    if rep >= 2 {
                        eprintln!("{path} {p} {n} {rep} {i} {prefill} {ttft} {elapsed}");
                        for (s, v) in samples[i].iter_mut().zip([
                            prefill,
                            ttft,
                            (elapsed - ttft) / (n - 1) as f64,
                            n as f64 * 1000. / elapsed,
                        ]) {
                            s.push(v);
                        }
                    }
                }
            }
            for (i, row) in samples.iter_mut().enumerate() {
                print!("cached={i}");
                for col in row {
                    col.sort_by(f64::total_cmp);
                    print!(" {:.4}", (col[2] + col[3]) / 2.);
                }
                println!();
            }
        }
    }
    Ok(())
}
