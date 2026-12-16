use super::*;
use axum::body::{Body, to_bytes};
use tower::ServiceExt;

fn args() -> Args {
    Args::parse_from([
        "test",
        "--bundle",
        "../../tests/fixtures/generation_mini",
        "--queue-capacity",
        "1",
        "--stream-buffer-capacity",
        "1",
    ])
}
#[test]
fn limits() {
    fn shared<T: Send + Sync>() {}
    shared::<oxygpt_inference::LoadedBundle>();
    let mut a = args();
    assert!(a.validate().is_ok());
    a.bind = "0.0.0.0:8080".parse().unwrap();
    assert!(a.validate().is_err());
    a = args();
    a.request_timeout_ms = u64::MAX;
    assert!(a.validate().is_err());
    a = args();
    a.stream_buffer_capacity = 0;
    assert!(a.validate().is_err());
}
async fn request(app: &Router, path: &str, data: &str, kind: &str) -> (u16, String) {
    let req = Request::builder()
        .uri(path)
        .method(if data.is_empty() { "GET" } else { "POST" })
        .header("content-type", kind)
        .body(Body::from(data.to_owned()))
        .unwrap();
    let res = app.clone().oneshot(req).await.unwrap();
    (
        res.status().as_u16(),
        String::from_utf8(to_bytes(res.into_body(), 65536).await.unwrap().to_vec()).unwrap(),
    )
}
const API: &str = "/v1/completions";
const JSON: &str = "application/json";
#[tokio::test]
async fn routes() {
    let (tx, rx) = mpsc::channel(1);
    let (init, ready) = std::sync::mpsc::sync_channel(1);
    let active = Arc::new(Semaphore::new(1));
    let stop = active.clone();
    let worker = std::thread::spawn(move || worker::run(args(), rx, init, stop));
    let (a, v) = ready.recv().unwrap();
    assert_eq!(v["max_new_tokens"], 15);
    let app = router(a, v, tx, active);
    for path in ["/health", "/ready", "/v1/model"] {
        assert_eq!(request(&app, path, "", JSON).await.0, 200)
    }
    for (body, status) in [
        ("{", 400),
        ("{}", 422),
        (r#"{"prompt":""}"#, 422),
        (r#"{"prompt":"a","seed":-1}"#, 422),
        (r#"{"prompt":"a","temperature":0}"#, 422),
        (r#"{"prompt":"a","top_k":0}"#, 422),
        (r#"{"prompt":"a","top_p":2}"#, 422),
        (r#"{"prompt":"a","max_new_tokens":16}"#, 422),
        (
            r#"{"prompt":"a","max_new_tokens":18446744073709551616}"#,
            422,
        ),
        (r#"{"prompt":"a","bundle":"x"}"#, 422),
        (&json!({"prompt":"z".repeat(16)}).to_string(), 422),
        (&json!({"prompt":"z".repeat(4097)}).to_string(), 413),
        (&"x".repeat(17000), 413),
    ] {
        let (code, error) = request(&app, API, body, JSON).await;
        assert_eq!(code, status, "{error}");
        assert!(error.contains("error"));
    }
    assert_eq!(request(&app, API, "{}", "text/plain").await.0, 415);
    for (seed, eos) in [(None, 52), (None, 3), (Some(42), 3)] {
        let mut input = json!({"prompt":"Once","max_new_tokens":15,"seed":seed,"eos_token":eos});
        let (code, body) = request(&app, API, &input.to_string(), JSON).await;
        assert_eq!(code, 200);
        let result: Value = serde_json::from_str(&body).unwrap();
        if seed.is_none() {
            assert_eq!(
                result["stop_reason"],
                if eos == 52 { "eos" } else { "context_limit" }
            )
        }
        input["stream"] = json!(true);
        let (_, sse) = request(&app, API, &input.to_string(), JSON).await;
        let mut events: Vec<Value> = sse
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .map(|s| serde_json::from_str(s).unwrap())
            .collect();
        let mut done = events.pop().unwrap();
        let text: String = events.iter().map(|v| v["text"].as_str().unwrap()).collect();
        assert_eq!(
            text + done["tail"].as_str().unwrap(),
            result["generated_text"]
        );
        done.as_object_mut().unwrap().remove("tail");
        assert_eq!(done, result);
    }
    drop(app);
    worker.join().unwrap().unwrap();
}
#[tokio::test]
async fn saturation_and_deadlines() {
    let (tx, mut rx) = mpsc::channel(1);
    let active = Arc::new(Semaphore::new(1));
    let mut a = args();
    a.request_timeout_ms = 100;
    let app = router(a, Value::Null, tx, active.clone());
    let run = |app: Router| async move { request(&app, API, r#"{"prompt":"x"}"#, JSON).await.0 };
    let first = tokio::spawn(run(app.clone()));
    let job = rx.recv().await.unwrap();
    let second = tokio::spawn(run(app.clone()));
    while !request(&app, "/ready", "", JSON)
        .await
        .1
        .contains("\"queued\":1")
    {
        tokio::task::yield_now().await;
    }
    assert_eq!(run(app.clone()).await, 429);
    second.abort();
    assert!(second.await.is_err());
    let third = tokio::spawn(run(app.clone()));
    assert_eq!(first.await.unwrap(), 504);
    assert!(job.out.is_closed());
    assert_eq!(third.await.unwrap(), 504);
    assert_eq!(active.available_permits(), 0);
    drop(job);
    assert_eq!(active.available_permits(), 1);
    drop(rx);
    assert_eq!(run(app).await, 503);
}

#[test]
fn split_unicode() {
    let b = oxygpt_inference::load_bundle(&args().bundle, &burn::tensor::Device::flex()).unwrap();
    let ids = b.tokenizer.encode_ids("🦀").unwrap();
    assert!(ids.len() > 1);
    let mut decoder = b.tokenizer.decode_stream(true);
    assert!(decoder.step(ids[0]).unwrap().is_none());
    let text: String = ids[1..]
        .iter()
        .filter_map(|&id| decoder.step(id).unwrap())
        .collect();
    assert_eq!(text, "🦀");
}

#[tokio::test]
async fn stalled_stream_releases_worker() {
    let (tx, rx) = mpsc::channel(1);
    let (init, ready) = std::sync::mpsc::sync_channel(1);
    let active = Arc::new(Semaphore::new(1));
    let stop = active.clone();
    let worker = std::thread::spawn(move || worker::run(args(), rx, init, stop));
    ready.recv().unwrap();
    for disconnect in [true, false] {
        let (out, mut stream) = mpsc::channel(1);
        let end = Instant::now() + Duration::from_secs(if disconnect { 5 } else { 1 });
        let input = serde_json::from_value(json!({"prompt":"Once","stream":true})).unwrap();
        tx.try_send(Job {
            input,
            end,
            out,
            _permit: active.clone().try_acquire_owned().unwrap(),
        })
        .unwrap();
        assert!(matches!(
            receive(&mut stream, end).await,
            Ok(Message::Start)
        ));
        timeout_at(end, async {
            while stream.is_empty() {
                tokio::task::yield_now().await
            }
        })
        .await
        .unwrap();
        assert_eq!(active.available_permits(), 0);
        if disconnect {
            drop(stream)
        } else {
            tokio::time::sleep_until(end).await;
            assert!(matches!(receive(&mut stream, end).await, Err(TIMEOUT)));
        }
        let permit = tokio::time::timeout(Duration::from_secs(1), active.acquire())
            .await
            .unwrap()
            .unwrap();
        drop(permit);
    }
    drop(tx);
    worker.join().unwrap().unwrap();
}

#[tokio::test]
async fn stream_reports_worker_loss_after_headers() {
    let (tx, mut rx) = mpsc::channel(1);
    let app = router(args(), Value::Null, tx, Arc::new(Semaphore::new(1)));
    let client = tokio::spawn(async move {
        request(&app, API, r#"{"prompt":"Once","stream":true}"#, JSON).await
    });
    let job = rx.recv().await.unwrap();
    job.out.try_send(Message::Start).unwrap();
    drop(job);
    let (status, body) = client.await.unwrap();
    assert_eq!(status, 200);
    assert!(body.starts_with("event: error"));
    assert!(body.contains("unavailable"));
}
