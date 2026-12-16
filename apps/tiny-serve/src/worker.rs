//! The worker owns the device, validated bundle and active permit.
use super::*;
use burn::tensor::Device;
use oxygpt_inference::{
    DEFAULT_MAX_NEW_TOKENS, GenerateOptions, LoadedBundle, generate_with_cache, load_bundle,
};

pub(super) enum Message {
    Start,
    Token(Value),
    Done(Value),
    Error(Failure),
}
pub(super) struct Job {
    pub input: Completion,
    pub end: Instant,
    pub out: mpsc::Sender<Message>,
    pub _permit: tokio::sync::OwnedSemaphorePermit,
}

struct Engine {
    bundle: LoadedBundle,
    prompt: usize,
    output: usize,
    stop: Arc<Semaphore>,
}
pub(super) fn run(
    args: Args,
    mut rx: mpsc::Receiver<Job>,
    init: std::sync::mpsc::SyncSender<(Args, Value)>,
    stop: Arc<Semaphore>,
) -> Result<()> {
    let start = Instant::now();
    let device = match args.device {
        Backend::Cpu => Device::flex(),
        #[cfg(feature = "gpu")]
        Backend::Gpu => Device::wgpu(burn::tensor::DeviceKind::DiscreteGpu(0)),
    };
    let bundle = load_bundle(&args.bundle, &device)?;
    eprintln!("load_ms={:.3}", start.elapsed().as_secs_f64() * 1000.);
    let cfg = bundle.model.config();
    let context = cfg.context;
    ensure!(context >= 2, "context must allow prompt and completion");
    let prompt = args.max_prompt_tokens.unwrap_or(context - 1);
    let output = args
        .max_new_tokens
        .unwrap_or(DEFAULT_MAX_NEW_TOKENS.min(context - 1));
    ensure!(
        (1..context).contains(&prompt) && (1..context).contains(&output),
        "token limits must be positive and below context {context}"
    );
    let meta = &bundle.metadata;
    let info = json!({"architecture":meta.architecture,
            "context":context,
            "vocab_size":cfg.vocab_size,
            "parameters":meta.parameters,
            "backend":format!("{:?}",args.device),
            "bundle_version":meta.version,
            "storage":meta.dtype,
            "runtime":"FP32",
            "kv_cache":true,
            "model_sha256":bundle.model_sha256,
            "tokenizer_sha256":meta.tokenizer.sha256,
            "eos_token_id":bundle.tokenizer.eos_token_id(),
            "max_prompt_tokens":prompt,
            "max_new_tokens":output,
            "max_request_bytes":args.max_request_bytes,
            "max_prompt_bytes":args.max_prompt_bytes,
            "queue_capacity":args.queue_capacity,
            "max_concurrent_generations":1,
            "request_timeout_ms":args.request_timeout_ms,
            "stream_buffer_capacity":args.stream_buffer_capacity});
    let engine = Engine {
        bundle,
        prompt,
        output,
        stop,
    };
    init.send((args, info))
        .map_err(|_| anyhow::anyhow!("startup interrupted"))?;
    while let Some(job) = rx.blocking_recv() {
        if !job.live(&engine.stop) {
            continue;
        }
        let last = match engine.generate(&job) {
            Ok(m) => m,
            Err(e) if job.live(&engine.stop) => {
                eprintln!("generation failed: {e:#}");
                Message::Error(Failure(StatusCode::INTERNAL_SERVER_ERROR, "inference"))
            }
            Err(_) => continue,
        };
        let _ = job.send(last, &engine.stop);
    }
    Ok(())
}

impl Job {
    fn live(&self, stop: &Semaphore) -> bool {
        !stop.is_closed() && !self.out.is_closed() && Instant::now() < self.end
    }
    // blocking_send cannot observe the deadline while a stream is stalled.
    fn send(&self, mut msg: Message, stop: &Semaphore) -> Result<()> {
        loop {
            ensure!(self.live(stop), "cancelled");
            match self.out.try_send(msg) {
                Ok(()) => return Ok(()),
                Err(mpsc::error::TrySendError::Closed(_)) => anyhow::bail!("disconnected"),
                Err(mpsc::error::TrySendError::Full(m)) => {
                    msg = m;
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
        }
    }
}
impl Engine {
    fn generate(&self, j: &Job) -> Result<Message> {
        let r = &j.input;
        let b = &self.bundle;
        let cfg = b.model.config();
        let opts = GenerateOptions {
            max_new_tokens: r
                .max_new_tokens
                .unwrap_or(self.output.min(DEFAULT_MAX_NEW_TOKENS)),
            seed: r.seed,
            temperature: r.temperature.unwrap_or(1.),
            top_k: r.top_k,
            top_p: r.top_p,
            eos_token: Some(r.eos_token.unwrap_or(b.tokenizer.eos_token_id())),
        };
        let invalid = |code| {
            Ok(Message::Error(Failure(
                StatusCode::UNPROCESSABLE_ENTITY,
                code,
            )))
        };
        if opts.validate().is_err()
            // Keep every finite FP32 logit representable after temperature scaling.
            || opts.temperature <= f64::from(f32::MAX) / f64::MAX
            || opts.max_new_tokens > self.output
            || opts.eos_token.is_some_and(|n| n as usize >= cfg.vocab_size)
            || opts.top_k.is_some_and(|k| k > cfg.vocab_size)
        {
            return invalid("invalid_options");
        }
        let ids = b.tokenizer.encode_ids(&r.prompt)?;
        if ids.is_empty() {
            return invalid("empty_prompt");
        }
        if ids.len() > self.prompt || ids.len() >= cfg.context {
            return invalid("context_length_exceeded");
        }
        if r.stream {
            j.send(Message::Start, &self.stop)?
        }
        let mut stream = b.tokenizer.decode_stream(true);
        let mut emitted = String::new();
        ensure!(j.live(&self.stop), "cancelled");
        let g = generate_with_cache(&b.model, &ids, &opts, !r.no_cache, |id| {
            ensure!(j.live(&self.stop), "cancelled");
            if r.stream {
                let text = stream.step(id)?.unwrap_or_default();
                emitted.push_str(&text);
                j.send(Message::Token(json!({"id":id,"text":text})), &self.stop)?;
            }
            Ok(())
        })?;
        let generated = b.tokenizer.decode(&g.generated_token_ids, true)?;
        let tail = generated
            .strip_prefix(&emitted)
            .ok_or_else(|| anyhow::anyhow!("decoder prefix mismatch"))?;
        let mut result = json!({"prompt_token_ids":ids,
            "prompt_token_count":ids.len(),
            "generated_token_ids":g.generated_token_ids,
            "generated_token_count":g.generated_token_ids.len(),
            "generated_text":generated,
            "text":b.tokenizer.decode(&g.token_ids(),true)?,
            "stop_reason":g.stop_reason.as_str(),
            "kv_cache":!r.no_cache});
        if r.stream {
            result["tail"] = json!(tail)
        }
        Ok(Message::Done(result))
    }
}
