//! Local HTTP inference with a single synchronous model owner.
mod worker;
use anyhow::{Result, ensure};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, FromRequest, Request, State},
    http::StatusCode,
    response::{IntoResponse, Response, Sse, sse::Event},
    routing::{get, post},
};
use clap::Parser;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{convert::Infallible, net::SocketAddr, path::PathBuf, sync::Arc, time::Duration};
use tokio::{
    sync::{Semaphore, mpsc},
    time::{Instant, timeout_at},
};
use worker::{Job, Message};

#[derive(Parser)]
#[command(version, about)]
struct Args {
    #[arg(long)]
    bundle: PathBuf,
    #[arg(long, default_value = "127.0.0.1:8080")]
    bind: SocketAddr,
    #[arg(long, value_enum, default_value = "cpu")]
    device: Backend,
    #[arg(long, default_value_t = 16384)]
    max_request_bytes: usize,
    #[arg(long, default_value_t = 4096)]
    max_prompt_bytes: usize,
    /// Defaults to context minus one.
    #[arg(long)]
    max_prompt_tokens: Option<usize>,
    /// Defaults to the smaller of 64 and context minus one.
    #[arg(long)]
    max_new_tokens: Option<usize>,
    #[arg(long, default_value_t = 4)]
    queue_capacity: usize,
    #[arg(long, default_value_t = 30000)]
    request_timeout_ms: u64,
    #[arg(long, default_value_t = 8)]
    stream_buffer_capacity: usize,
}
#[derive(clap::ValueEnum, Clone, Copy, Debug)]
enum Backend {
    Cpu,
    #[cfg(feature = "gpu")]
    Gpu,
}

impl Args {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.bind.ip().is_loopback(),
            "only loopback binding supported"
        );
        ensure!(
            (1..=1048576).contains(&self.max_request_bytes)
                && (1..=65536).contains(&self.max_prompt_bytes),
            "invalid byte limits"
        );
        ensure!(
            (1..=256).contains(&self.queue_capacity)
                && (1..=256).contains(&self.stream_buffer_capacity),
            "capacities must be 1..256"
        );
        ensure!(
            (1..=300000).contains(&self.request_timeout_ms),
            "timeout must be 1..300000 ms"
        );
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Completion {
    prompt: String,
    max_new_tokens: Option<usize>,
    temperature: Option<f64>,
    seed: Option<u64>,
    top_k: Option<usize>,
    top_p: Option<f64>,
    eos_token: Option<u32>,
    #[serde(default)]
    no_cache: bool,
    #[serde(default)]
    stream: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Failure(StatusCode, &'static str);
const TIMEOUT: Failure = Failure(StatusCode::GATEWAY_TIMEOUT, "timeout");
const DOWN: Failure = Failure(StatusCode::SERVICE_UNAVAILABLE, "unavailable");
const BUSY: Failure = Failure(StatusCode::TOO_MANY_REQUESTS, "busy");
impl Failure {
    fn body(self) -> Value {
        json!({"error":{"code":self.1,"message":self.0.canonical_reason()}})
    }
}
impl IntoResponse for Failure {
    fn into_response(self) -> Response {
        (self.0, Json(self.body())).into_response()
    }
}
struct Service {
    info: Value,
    args: Args,
    jobs: mpsc::Sender<Job>,
    active: Arc<Semaphore>,
    waiting: Semaphore,
    bodies: Semaphore,
}
type Shared = Arc<Service>;

async fn receive(rx: &mut mpsc::Receiver<Message>, end: Instant) -> Result<Message, Failure> {
    if Instant::now() >= end {
        return Err(TIMEOUT);
    }
    match timeout_at(end, rx.recv())
        .await
        .map_err(|_| TIMEOUT)?
        .ok_or_else(|| if Instant::now() >= end { TIMEOUT } else { DOWN })?
    {
        Message::Error(e) => Err(e),
        other => Ok(other),
    }
}
async fn complete(State(s): State<Shared>, req: Request) -> Result<Response, Failure> {
    let end = Instant::now() + Duration::from_millis(s.args.request_timeout_ms);
    timeout_at(end, submit(s, req, end))
        .await
        .map_err(|_| TIMEOUT)?
}
async fn submit(s: Shared, req: Request, end: Instant) -> Result<Response, Failure> {
    let body = s.bodies.try_acquire().map_err(|_| BUSY)?;
    let Json(input) = Json::<Completion>::from_request(req, &())
        .await
        .map_err(|e| {
            Failure(
                e.status(),
                match e.status() {
                    StatusCode::PAYLOAD_TOO_LARGE => "body_too_large",
                    StatusCode::UNSUPPORTED_MEDIA_TYPE => "content_type",
                    _ => "invalid_json",
                },
            )
        })?;
    drop(body);
    if input.prompt.len() > s.args.max_prompt_bytes {
        return Err(Failure(StatusCode::PAYLOAD_TOO_LARGE, "prompt_too_large"));
    }
    let permit = s.admit().await?;
    let (out, mut rx) = mpsc::channel(s.args.stream_buffer_capacity);
    s.jobs
        .try_send(Job {
            input,
            end,
            out,
            _permit: permit,
        })
        .map_err(|_| DOWN)?;
    match receive(&mut rx, end).await? {
        Message::Done(v) => Ok(Json(v).into_response()),
        Message::Start => {
            let events = futures_util::stream::unfold(Some(rx), move |state| async move {
                let mut rx = state?;
                let (name, data, next) = match receive(&mut rx, end).await {
                    Ok(Message::Token(v)) => ("token", v, Some(rx)),
                    Ok(Message::Done(v)) => ("done", v, None),
                    Err(e) => ("error", e.body(), None),
                    _ => ("error", DOWN.body(), None),
                };
                Some((
                    Ok::<_, Infallible>(Event::default().event(name).data(data.to_string())),
                    next,
                ))
            });
            Ok(Sse::new(events).into_response())
        }
        _ => Err(DOWN),
    }
}
impl Service {
    // Only the permit moves to the worker. Dropping a waiting future cancels its FIFO wait.
    async fn admit(&self) -> Result<tokio::sync::OwnedSemaphorePermit, Failure> {
        if self.jobs.is_closed() {
            return Err(DOWN);
        }
        if let Ok(p) = self.active.clone().try_acquire_owned() {
            return Ok(p);
        }
        let _slot = self.waiting.try_acquire().map_err(|_| BUSY)?;
        self.active.clone().acquire_owned().await.map_err(|_| DOWN)
    }
}
async fn serve(
    args: Args,
    info: Value,
    jobs: mpsc::Sender<Job>,
    active: Arc<Semaphore>,
) -> Result<()> {
    let listener = tokio::net::TcpListener::bind(args.bind).await?;
    let addr = listener.local_addr()?;
    let app = router(args, info.clone(), jobs, active);
    eprintln!("listening {addr} {info}");
    tokio::select! {
        result = axum::serve(listener, app).into_future() => result?,
        result = tokio::signal::ctrl_c() => result?,
        _ = terminate() => {}
    }
    Ok(())
}
async fn terminate() {
    #[cfg(not(unix))]
    std::future::pending::<()>().await;
    #[cfg(unix)]
    if let Ok(mut signal) =
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
    {
        signal.recv().await;
    }
}
fn main() -> Result<()> {
    let args = Args::parse();
    args.validate()?;
    let active = Arc::new(Semaphore::new(1));
    let (jobs, rx) = mpsc::channel(1);
    let (init, ready) = std::sync::mpsc::sync_channel(1);
    let stop = active.clone();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let thread = std::thread::Builder::new()
        .name("inference".into())
        .spawn(move || worker::run(args, rx, init, stop))?;
    let result = match ready.recv() {
        Ok((args, info)) => runtime.block_on(serve(args, info, jobs, active.clone())),
        Err(_) => Err(anyhow::anyhow!("worker initialization failed")),
    };
    active.close();
    drop(runtime);
    thread
        .join()
        .map_err(|_| anyhow::anyhow!("inference worker panicked"))??;
    result
}

fn router(args: Args, info: Value, jobs: mpsc::Sender<Job>, active: Arc<Semaphore>) -> Router {
    let state = Arc::new(Service {
        waiting: Semaphore::new(args.queue_capacity),
        bodies: Semaphore::new(args.queue_capacity + 1),
        args,
        info,
        jobs,
        active,
    });
    Router::new()
        .route("/health", get(|| async { Json(json!({"status":"ok"})) }))
        .route("/ready", get(ready_status))
        .route(
            "/v1/model",
            get(|State(s): State<Shared>| async move { Json(s.info.clone()) }),
        )
        .route("/v1/completions", post(complete))
        .fallback(|| async { Failure(StatusCode::NOT_FOUND, "not_found") })
        .method_not_allowed_fallback(|| async { Failure(StatusCode::METHOD_NOT_ALLOWED, "method") })
        .layer(DefaultBodyLimit::max(state.args.max_request_bytes))
        .with_state(state)
}
async fn ready_status(State(s): State<Shared>) -> Result<Json<Value>, Failure> {
    if s.jobs.is_closed() {
        return Err(DOWN);
    }
    let queued = s.args.queue_capacity - s.waiting.available_permits();
    let active = 1 - s.active.available_permits();
    Ok(Json(
        json!({"status":"ready","active":active,"queued":queued}),
    ))
}
#[cfg(test)]
mod tests;
