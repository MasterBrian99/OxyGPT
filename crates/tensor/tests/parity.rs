use burn::tensor::{Device, Tensor, TensorData, activation};
use oxygpt_tensor::{Matrix, bigram};
use serde_json::Value;

fn compare(label: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    let (mut abs, mut rel) = (0f32, 0f32);
    for (&v, &r) in a.iter().zip(b) {
        let d = (v - r).abs();
        abs = abs.max(d);
        if r != 0. {
            rel = rel.max(d / r.abs());
        }
        assert!(d <= 2e-6 + 1e-5 * r.abs(), "{label}: {v} vs {r}");
    }
    println!("{label} {abs:e} {rel:e}");
}
#[test]
fn train_and_compare() {
    let case: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/bigram_mini/parity_cases.json"
    ))
    .unwrap();
    let reference: Vec<Value> = serde_json::from_str(include_str!("torch-v1.json")).unwrap();
    let ids = |k: &str| serde_json::from_value::<Vec<usize>>(case[k].clone()).unwrap();
    let n = case["vocab_size"].as_u64().unwrap() as usize;
    let rate = case["learning_rate"].as_f64().unwrap() as f32;
    let y = ids("targets");
    let hot = |indices: &[usize]| {
        let mut data = vec![0.; indices.len() * n];
        for (i, &j) in indices.iter().enumerate() {
            data[i * n + j] = 1.;
        }
        Matrix::new(indices.len(), n, data).unwrap()
    };
    let x = hot(&ids("inputs"));
    let rows: Vec<Vec<f32>> = serde_json::from_value(case["weights"].clone()).unwrap();
    let mut w = Matrix::new(n, n, rows.into_iter().flatten().collect()).unwrap();
    let mut b = Matrix::new(1, n, vec![0.; n]).unwrap();
    let device = Device::flex().autodiff();
    let tensor = |m: &Matrix| {
        Tensor::<2>::from_data(TensorData::new(m.values().to_vec(), m.shape()), &device)
    };
    let mut bw = tensor(&w);
    let mut bb = tensor(&b);
    for step in 0..=40 {
        let (loss, z, dw, db) = bigram(&x, &w, &b, &y).unwrap();
        bw = bw.require_grad();
        bb = bb.require_grad();
        let logits = tensor(&x).matmul(bw.clone()) + bb.clone();
        let objective = (activation::log_softmax(logits.clone(), 1) * tensor(&hot(&y))).sum()
            / -(y.len() as f32);
        let grads = objective.backward();
        let gw = bw.grad(&grads).unwrap();
        let gb = bb.grad(&grads).unwrap();
        if let Some(i) = [0, 1, 40].iter().position(|&s| s == step) {
            println!("step {step} loss {loss}");
            let data = |t: &Tensor<2>| t.to_data().try_to_vec::<f32>().unwrap();
            for (key, actual, burn) in [
                ("loss", &[loss][..], vec![objective.into_scalar()]),
                ("logits", z.values(), data(&logits)),
                ("dw", dw.values(), data(&gw)),
                ("db", db.values(), data(&gb)),
                ("w", w.values(), data(&bw)),
                ("b", b.values(), data(&bb)),
            ] {
                compare(&format!("burn {key}"), actual, &burn);
                compare(
                    &format!("torch {key}"),
                    actual,
                    &serde_json::from_value::<Vec<f32>>(reference[i][key].clone()).unwrap(),
                );
            }
        }
        if step == 40 {
            assert!(loss < 0.7);
            break;
        }
        w = w.sgd(&dw, rate).unwrap();
        b = b.sgd(&db, rate).unwrap();
        bw = (bw - gw * rate).detach();
        bb = (bb - gb * rate).detach();
    }
}
