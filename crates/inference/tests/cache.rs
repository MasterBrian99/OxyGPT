use burn::tensor::Device;
use oxygpt_inference::{GenerateOptions, StopReason, generate, generate_with_cache};
use oxygpt_model::{Config, Decoder};

#[test]
fn rectangular_chunks_and_generation() -> anyhow::Result<()> {
    for kv_heads in [None, Some(4), Some(2)] {
        let c = Config {
            width: 32,
            layers: 2,
            context: 12,
            heads: 4,
            ffn: 64,
            vocab_size: 31,
            kv_heads,
        };
        let device = Device::flex();
        device.seed(14);
        let model = Decoder::new(c, &device)?;
        for (b, t) in [(0, 1), (1, 0), (1, 13), (usize::MAX, 1)] {
            assert!(model.cache(b, t).is_err());
        }
        let mut cache = model.cache(2, 12)?;
        assert_eq!(
            cache.storage_bytes(),
            8 * 2 * 2 * 12 * kv_heads.unwrap_or(4) * 8
        );
        let mut peak = 0f32;
        for first in [1, 3, 7, 12] {
            cache.reset();
            let ids = |start, end| {
                (0..2)
                    .flat_map(|b| (start..end).map(move |i| ((b * 13 + i + first) % 31) as i32))
                    .collect::<Vec<_>>()
            };
            let prefix = ids(0, first);
            let last = model.forward_last(&prefix, 2, first)?;
            assert_eq!(last.dims(), [2, 1, 31]);
            let full = model.forward(&prefix, 2, first)?;
            let diff = last - full.narrow(1, first - 1, 1);
            assert!(diff.abs().max().into_scalar::<f32>() <= 1e-5);
            for (bad, t) in [
                (vec![], 0),
                (vec![1], 1),
                (vec![-1, 0], 1),
                (vec![31, 0], 1),
            ] {
                assert!(cache.append(&bad, t).is_err());
                assert!(model.forward_last(&bad, 2, t).is_err());
            }
            while cache.position() < 12 {
                let start = cache.position();
                let t = match start {
                    0 => first,
                    3 => 2,
                    _ => 1,
                };
                let end = start + t;
                let actual = cache.append(&ids(start, end), t)?;
                let expected = model.forward(&ids(0, end), 2, end)?.narrow(1, start, t);
                for error in (actual - expected)
                    .abs()
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap()
                {
                    assert!(error <= 1e-5);
                    peak = peak.max(error);
                }
            }
            assert!(cache.append(&[0, 0], 1).is_err());
            assert_eq!(cache.position(), 12);
        }
        println!("{kv_heads:?} max {peak:e}");
        for seed in [None, Some(14)] {
            let mut opts = GenerateOptions {
                seed,
                max_new_tokens: 10,
                ..Default::default()
            };
            let prompt = [1, 2];
            let baseline = generate_with_cache(&model, &prompt, &opts, false, |_| Ok(()))?;
            for _ in 0..2 {
                assert_eq!(generate(&model, &prompt, &opts)?, baseline);
            }
            opts.eos_token = Some(baseline.generated_token_ids[0]);
            let stopped = generate(&model, &prompt, &opts)?;
            assert_eq!(stopped.generated_token_ids.len(), 1);
            assert_eq!(stopped.stop_reason, StopReason::Eos);
        }
    }
    Ok(())
}

#[test]
fn int8_generation() -> anyhow::Result<()> {
    let device = Device::flex();
    for kv_heads in [None, Some(4), Some(2)] {
        let model = Decoder::new(
            Config {
                width: 32,
                layers: 1,
                context: 12,
                heads: 4,
                ffn: 53,
                vocab_size: 31,
                kv_heads,
            },
            &device,
        )?;
        let bytes = model.export_int8()?;
        assert_eq!(bytes, model.export_int8()?);
        assert!(Decoder::load(&bytes, &device).is_err());
        assert!(Decoder::load_int8(&bytes[..bytes.len() - 1], &device).is_err());
        for field in ["orvaxis-i8-row-v1", "token.weight.scale", "I8"] {
            let mut bad = bytes.clone();
            let pos = bad
                .windows(field.len())
                .position(|v| v == field.as_bytes())
                .unwrap();
            bad[pos] = b'X';
            assert!(Decoder::load_int8(&bad, &device).is_err());
        }
        let loaded = Decoder::load_int8(&bytes, &device)?;
        let expanded = Decoder::load(&loaded.export()?, &device)?;
        for seed in [None, Some(15)] {
            let opts = GenerateOptions {
                seed,
                max_new_tokens: 8,
                ..Default::default()
            };
            let expected = generate_with_cache(&expanded, &[1, 2], &opts, false, |_| Ok(()))?;
            for cached in [false, true] {
                assert_eq!(
                    generate_with_cache(&loaded, &[1, 2], &opts, cached, |_| Ok(()))?,
                    expected
                );
            }
        }
    }
    Ok(())
}

#[test]
fn int8_bundle() -> anyhow::Result<()> {
    use oxygpt_inference::bundle::{load_bundle, quantize};
    use std::{fs, path::Path};
    let tmp = tempfile::tempdir()?;
    let source = Path::new("../../tests/fixtures/generation_mini");
    let dest = tmp.path().join("q");
    quantize(source, &dest)?;
    assert!(quantize(source, &dest).is_err());
    let second = tmp.path().join("second");
    quantize(source, &second)?;
    assert_eq!(
        fs::read(dest.join("checksums.json"))?,
        fs::read(second.join("checksums.json"))?
    );
    let file = dest.join("model.safetensors");
    let mut data = fs::read(&file)?;
    data[0] ^= 1;
    fs::write(file, data)?;
    assert!(load_bundle(&dest, &Device::flex()).is_err());
    Ok(())
}
