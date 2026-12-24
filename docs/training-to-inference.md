# OxyGPT from setup to training, evaluation, and inference

This guide explains what OxyGPT is and how to run and use it. It starts with a
self-contained CPU tutorial that uses only committed miniature fixtures, then
covers preparing local TinyStories data, training, checkpoint recovery,
evaluation, generation, INT8 quantization, serving, Python reference checks,
and the educational tensor engine. All commands are written for **Bash from the
repository root**.

## What OxyGPT is

OxyGPT is a Rust-first language-model engineering project built around a
decoder-only transformer trained from random initialization. It is meant to be
both a usable small story-generation system and a learning platform for LLM
systems engineering.

- **Rust + Burn** is the primary implementation for data processing, tokenizer
  training, model forward/backward passes, training, checkpointing, inference,
  evaluation, and serving.
- **Python + PyTorch** is an optional independent reference used for numerical
  parity checks, fixture generation, evaluation comparisons, and educational
  experiments.
- **TinyStories** is the target corpus. Raw dataset files are treated as
  read-only. The implementation inspects them, creates a deterministic
  story-level holdout, normalizes records, and packages tokens into versioned
  binary shards.
- **Portable artifacts** connect the stages: a tokenizer JSON + metadata, a
  sharded token dataset + manifest, native resumable checkpoints, and portable
  inference bundles containing SafeTensors weights, tokenizer, config,
  metadata, and checksums.
- **Two decoder families** are available: a standard GPT-style model and a
  Llama-inspired grouped-query decoder selected with `kv_heads` in the model
  configuration.
- **Inference features** include greedy and seeded sampling (temperature, top-k,
  top-p), KV caching, optional weight-only INT8 storage, and a bounded local
  HTTP API with SSE streaming.
- **Evaluation features** include held-out loss/perplexity/bits-per-byte, a
  fixed prompt suite with explicit subjective-assessment handling, inference
  and training benchmarks, summaries, and deterministic SVG plots.

The workspace is split into reusable libraries (`crates/`) and thin CLI
binaries (`apps/`):

| Path | Package / binary | Role |
|---|---|---|
| `crates/core` | `oxygpt-core` | Toolchain/config smoke model and checks |
| `crates/dataset` | `oxygpt-dataset` | Dataset discovery, streaming inspection, normalization |
| `crates/tokenizer` | `oxygpt-tokenizer` | Byte-level BPE training, artifact metadata, encode/decode, measurement |
| `crates/shards` | `oxygpt-shards` | Versioned `uint16` shards, manifest validation, memory-mapped sampling |
| `crates/bigram` | `oxygpt-bigram` | Bigram baseline, SGD, generation, checkpoints |
| `crates/model` | `oxygpt-model` | GPT/Llama decoders, parity checks, KV cache, INT8 expansion |
| `crates/inference` | `oxygpt-inference` | Bundle validation, deterministic generation, quantization |
| `crates/training` | `oxygpt-training` | Resumable training loop, AdamW checkpoints, bundle export |
| `crates/evaluation` | `oxygpt-evaluation` | Held-out metrics, prompts, benchmarks, reports, plots |
| `crates/tensor` | `oxygpt-tensor` | Educational CPU FP32 tensor/autodiff engine |
| `apps/tiny-data` | `tiny-data` | Inspect/normalize/shard/verify benchmark data |
| `apps/tiny-tokenize` | `tiny-tokenize` | Train/inspect/encode/decode/measure tokenizer |
| `apps/tiny-bigram` | `tiny-bigram` | Train/generate/inspect bigram checkpoints |
| `apps/tiny-train` | `tiny-train` | Train, checkpoint, resume, and export decoders |
| `apps/tiny-generate` | `tiny-generate` | Generate stories from portable bundles |
| `apps/tiny-eval` | `tiny-eval` | Evaluate, benchmark, prompt, and summarize |
| `apps/tiny-serve` | `tiny-serve` | Bounded local HTTP inference service |
| `python/reference` | `python.reference` | Independent Python/PyTorch references |
| `tests/fixtures` | — | Small committed artifacts for tests and tutorials |

### Artifact identifiers

The project, packages, and versioned identifiers stored inside binary artifacts
and metadata use the `oxygpt-*` prefix (`oxygpt-gpt-v1`, `oxygpt-llama-v1`,
`oxygpt-i8-row-v1`, producer tool strings such as `oxygpt-tiny-data`, and the
split hash domain `oxygpt-tinystories-split-v1`). Bigram checkpoints use the
8-byte magic `OXYGBG01`.

## Setup

The tested environment is Linux x86-64 with rustup, a native linker, Git,
standard GNU utilities, and `uv`. The repository pins Rust 1.100.0 (with
`rustfmt` and `clippy`) in `rust-toolchain.toml` and Python 3.11.18 in
`.python-version`.

```bash
rustc --version
cargo --version
uv --version || true

cargo fetch --locked
uv sync --locked

mkdir -p runs
cargo build --locked --release \
  -p tiny-train -p tiny-generate -p tiny-eval -p tiny-serve \
  -p tiny-data -p tiny-tokenize -p tiny-bigram

bin=target/release
```

The CPU build is the default. For WGPU/Vulkan support on a machine with a
discrete GPU, build the relevant packages with `--features gpu` and pass
`--device gpu` at runtime. No CUDA toolkit is required. Python is not required
for ordinary Rust training or inference.

`target/`, `.venv/`, `data/`, `runs/`, `experiments/`, raw data, checkpoints,
and generated model artifacts are git-ignored. Save the run path printed by
`mktemp` when following a tutorial.

## Quick start: complete CPU workflow with committed fixtures

This walkthrough uses committed miniature shards, a matching 320-token
tokenizer, and a three-update configuration. It verifies the full
train → checkpoint → resume → export → evaluate → generate path without
needing the full dataset or a GPU. Expect intentionally untrained-looking text:
the model only performs a few updates.

```bash
run=$(mktemp -d runs/tutorial-XXXXXX)
echo "Save this run path: $run"
cp configs/train-fixture.toml "$run/config.toml"

shards=tests/fixtures/shards_mini
tokenizer=tests/fixtures/tokenizer_mini/tokenizer.json

train_fixture() {
  "$bin/tiny-train" --device cpu --config "$run/config.toml" \
    --shards "$shards" --tokenizer "$tokenizer" \
    --checkpoints "$run/checkpoints" "$@"
}

# Stop after update 2 of the original 3-update schedule.
train_fixture --stop-after 2
```

Look for `checkpoint=.../checkpoints/step-2` and `final_validation_loss`.
Now resume from that checkpoint. Because the original config schedules three
updates, the second process runs update 3 and exports the bundle.

```bash
train_fixture --resume "$run/checkpoints/step-2" --export "$run/bundle"
ls "$run/bundle"
```

The bundle should contain `config.json`, `metadata.json`, `model.safetensors`,
`tokenizer.json`, and `checksums.json`. Evaluate it on the fixture validation
shards and generate a short continuation:

```bash
"$bin/tiny-eval" heldout --bundle "$run/bundle" --shards "$shards" \
  --context-length 8 --windows 6 --batch-size 2 \
  --output "$run/heldout.json"
cat "$run/heldout.json"

"$bin/tiny-generate" --bundle "$run/bundle" \
  --prompt Once --max-new-tokens 4 --format json
```

The resumed process should begin with the validation loss from step 2. The JSON
generation response includes token IDs even if decoded text is empty. To repeat
the tutorial, start with a fresh `run` directory.

## Run an existing model

You only need a portable bundle directory to generate text. The repository
includes a committed fixture bundle, and any bundle exported by `tiny-train`
has the same layout.

```bash
# Committed fixture bundle (context 16, vocabulary 320).
"$bin/tiny-generate" \
  --bundle tests/fixtures/generation_mini \
  --prompt Once --max-new-tokens 4

# Any locally trained or copied bundle.
bundle=runs/my-run/bundle
"$bin/tiny-generate" --bundle "$bundle" \
  --prompt "Once upon a time" --max-new-tokens 32
```

The text mode prints only the newly generated continuation. For prompt plus
continuation, stop reason, token IDs, and timing, use `--format json`.

| Bundle | Intended use |
|---|---|
| `tests/fixtures/generation_mini` | Committed integration fixture; prompt `Once`, four new tokens |
| `runs/<run>/bundle` | Portable bundle produced by your own training run |
| `runs/<run>/bundle-int8` | Optional INT8 conversion of a portable bundle |

Trained bundles, full processed datasets, and checkpoints are local artifacts
and are not included in a fresh checkout.

## Prepare TinyStories

OxyGPT does not download the corpus. It accepts a local directory containing
the TinyStories JSON-array files (`TinyStories_all_data/dataNN.json`), the
`TinyStories_all_data` directory itself, or a single supported JSON-array file.
The raw dataset is never modified.

### Reuse prepared data

If these files already exist, verify them and skip rebuilding:

```bash
shards=data/processed
tokenizer=data/tokenizer/tokenizer.json
ls "$shards/manifest.json" "$tokenizer"
"$bin/tiny-data" verify --processed "$shards"
```

Keep the tokenizer and shards together. A different tokenizer with the same
vocabulary size can assign different token IDs.

### Build from local JSON only if needed

Budget separately for this work. The full corpus contains nearly five million
records and produces multi-gigabyte normalized JSONL, token shards, checkpoints,
and bundles. Skip these commands for the fixture tutorial or existing processed
data.

```bash
source_dir=tinystories
mkdir -p data
prep=$(mktemp -d data/prepared-XXXXXX)
echo "Save this data path: $prep"

# Inspect first. The report includes source hashes, counts, schema problems,
# duplicate statistics, length statistics, and split information.
"$bin/tiny-data" inspect \
  --source "$source_dir" --output "$prep/inspection.json"

# Create deterministic story-level train/validation JSONL.
"$bin/tiny-data" normalize \
  --source "$source_dir" --output "$prep/normalized" \
  --validation-fraction 0.01 --seed 42

# Fit byte-level BPE on the training split only.
"$bin/tiny-tokenize" train \
  --source "$prep/normalized/train.jsonl" \
  --output "$prep/tokenizer" \
  --vocab-size 4096 --min-frequency 2

tokenizer="$prep/tokenizer/tokenizer.json"

# Verify the tokenizer artifact and measure validation compression/round-trips.
"$bin/tiny-tokenize" inspect --tokenizer "$tokenizer" \
  --metadata "$prep/tokenizer/metadata.json"
"$bin/tiny-tokenize" measure --tokenizer "$tokenizer" \
  --source "$prep/normalized/validation.jsonl" \
  --output "$prep/measurement.json"

# Pack train and validation splits into verified uint16 shards.
shards="$prep/processed"
"$bin/tiny-data" shard --tokenizer "$tokenizer" \
  --train-source "$prep/normalized/train.jsonl" \
  --validation-source "$prep/normalized/validation.jsonl" \
  --output "$shards"
"$bin/tiny-data" verify --processed "$shards"

printf 'shards=%s\ntokenizer=%s\n' "$shards" "$tokenizer"
```

Confirm that the tokenizer's actual vocabulary matches the model config. The
4,096 target may not be reachable on a very small corpus. The normalization and
shard writers protect existing outputs unless `--force` is supplied; prefer
fresh directories.

The deterministic holdout assigns a story using
`SHA-256("oxygpt-tinystories-split-v1\0" || seed_le_u64 || story_utf8)`, taking
the first eight digest bytes as a little-endian `u64` and comparing it to the
validation fraction. Exact duplicate stories therefore remain in the same split.
Malformed or empty records are excluded with explicit counts and reasons.

### Mini data and tokenizer fixtures

The committed tiny fixtures are useful for checking tools quickly:

```bash
mkdir -p runs/fixture-data
prep=$(mktemp -d runs/fixture-data/work-XXXXXX)

"$bin/tiny-data" inspect \
  --source tests/fixtures/tinystories_mini \
  --output "$prep/inspection.json"

"$bin/tiny-tokenize" train \
  --source tests/fixtures/tokenizer_mini/train.jsonl \
  --output "$prep/tokenizer" \
  --vocab-size 320 --min-frequency 2

"$bin/tiny-tokenize" encode \
  --tokenizer tests/fixtures/tokenizer_mini/tokenizer.json \
  --text "Once upon a time, a tiny fox found a red ball." --format ids

"$bin/tiny-data" shard \
  --tokenizer tests/fixtures/tokenizer_mini/tokenizer.json \
  --train-source tests/fixtures/tokenizer_mini/train.jsonl \
  --validation-source tests/fixtures/tokenizer_mini/validation.jsonl \
  --output "$prep/shards" --shard-tokens 64
"$bin/tiny-data" verify --processed "$prep/shards"
```

## Bigram baseline

The bigram baseline is a small end-to-end learning check with deterministic
SGD checkpoints and greedy/seeded generation. All commands print JSON.

```bash
bigram_dir=$(mktemp -d runs/bigram-XXXXXX)

"$bin/tiny-bigram" train \
  --processed tests/fixtures/shards_mini \
  --output "$bigram_dir/model.bigram" \
  --steps 100 --batch-size 4 --context-length 8 \
  --learning-rate 0.5 --seed 42 --eval-batches 4

"$bin/tiny-bigram" generate \
  --checkpoint "$bigram_dir/model.bigram" \
  --tokenizer tests/fixtures/tokenizer_mini/tokenizer.json \
  --prompt "Once upon a time" --max-new-tokens 24 \
  --seed 42 --temperature 1.0

"$bin/tiny-bigram" inspect --checkpoint "$bigram_dir/model.bigram"
```

Checkpoints use a versioned header and checksum and are not interchangeable
with decoder training checkpoints. The bigram model has only one token of
context and is not a quality baseline.

## Choose a training configuration

| Config under `configs/` | Context | Updates | Target tokens | Use |
|---|---:|---:|---:|---|
| `train-fixture.toml` | 16 | 3 | 192 | Committed mini fixtures only |
| `train-smoke.toml` | 16 | 16 | 1,024 | Short real-data GPT mechanics check |
| `llama-smoke.toml` | 16 | 16 | 1,024 | Short real-data Llama mechanics check |
| `nano.toml` | 256 | 10,000 | 10,240,000 | Smaller GPT pretraining run |
| `tiny.toml` | 256 | 3,052 | 100,007,936 | Larger GPT pretraining run |

Preserve a config unless you intend a new experiment, and use a fresh run
directory when changing architecture or schedule.

- **Compute budget:** each optimizer update consumes
  `batch_size × accumulation × context` target tokens. Multiply by
  `training.steps` to estimate total work. Lower `batch_size` or `accumulation`
  if memory is tight; reducing batch and increasing accumulation proportionally
  preserves tokens per update but changes update count.
- **Architecture:** `width` must be divisible by `heads`. `layers` controls
  depth, `ffn` controls feed-forward width, and `context` limits both training
  windows and the combined prompt/continuation length. Set `kv_heads` to a
  positive divisor of `heads` to select the Llama-inspired decoder; head depth
  must be even. Omit `kv_heads` for GPT.
- **Optimization:** AdamW uses `learning_rate`, `warmup`, cosine decay toward
  `min_lr`, `weight_decay`, and gradient `clip`. Start in FP32. `seed` controls
  initialization and deterministic training-window sampling, and
  `eval_windows` controls the fixed validation window count.

## Train on real data

### Direct bounded training

```bash
parent=$(mktemp -d runs/check-XXXXXX)
run="$parent/model"

GPU_MONITOR_INTERVAL=0 scripts/run-training.sh \
  --device cpu --config configs/train-smoke.toml \
  --shards "$shards" --tokenizer "$tokenizer" \
  --run-dir "$run" --save-every 8 --keep 2

bundle="$run/bundle"
"$bin/tiny-generate" --bundle "$bundle" --prompt Once --max-new-tokens 4
```

The launcher creates `run/`, copies the config to `run/config.toml`, records
command/hash/git metadata in `run-info.txt`, logs to `train.log`, and always
enables checkpoints, samples, and export. Look for `exit_status=0` and a
complete bundle. Substitute `configs/llama-smoke.toml` to exercise Llama.

For direct invocations without the launcher:

```bash
direct=$(mktemp -d runs/direct-XXXXXX)
"$bin/tiny-train" --device cpu --config configs/train-smoke.toml \
  --shards "$shards" --tokenizer "$tokenizer" \
  --checkpoints "$direct/checkpoints" \
  --save-every 8 --keep 2 \
  --samples --export "$direct/bundle"
```

`tiny-train` refuses effective runs longer than 100 updates unless checkpoints,
samples, and export are all configured (or `--allow-unsaved` is explicitly
passed).

### GPU support and budgeting

The `gpu` feature enables WGPU. Build the intended binary variant and select
`--device gpu` at runtime for discrete GPU 0. On a host with working Vulkan,
confirm `gpu` appears in device choices:

```bash
cargo build --locked --release --features gpu \
  -p tiny-train -p tiny-generate -p tiny-serve

"$bin/tiny-train" --help
df -h .
```

Run a bounded probe before committing to a long schedule. For example, six
updates of Nano:

```bash
probe=$(mktemp -d runs/probe-XXXXXX)
cp configs/nano.toml "$probe/config.toml"

"$bin/tiny-train" --device gpu --config "$probe/config.toml" \
  --shards "$shards" --tokenizer "$tokenizer" \
  --checkpoints "$probe/checkpoints" \
  --stop-after 6 --samples --export "$probe/bundle" \
  > "$probe/train.log"

cat "$probe/train.log"
du -sh "$probe/checkpoints" "$probe/bundle"
```

Use steady `tokens_per_second` after warmup to estimate compute time: divide
the total target tokens by observed throughput, then leave time for validation,
checkpoint writes, sampling, and export. Use `--device cpu` for a CPU probe.
Checks across GPU backends or across CPU/GPU are separate verification work;
CPU tests do not prove GPU numerical equality.

### Start a longer pretraining run

Proceed only after choosing a time, disk, and device budget. The wall timeout
applies to one launcher invocation and can stop it before export; checkpoints
still allow recovery.

```bash
parent=$(mktemp -d runs/pretrain-XXXXXX)
run="$parent/model"
echo "Save this run path: $run"

WALL_TIMEOUT_SECONDS=14400 scripts/run-training.sh \
  --device "${device:-cpu}" \
  --config configs/nano.toml \
  --shards "$shards" --tokenizer "$tokenizer" \
  --run-dir "$run" --save-every 250 --keep 3
```

For GPU runs, set `device=gpu` and use the GPU-enabled build. Checkpoints save
every `--save-every` updates and at the final or requested stop step. Snapshot
retention preserves the best saved validation loss plus recent snapshots
(`--keep`).

Training log fields:

| Field | Meaning |
|---|---|
| `step`, `tokens` | Completed optimizer update and consumed target tokens |
| `loss`, `lr`, `grad_norm` | Training loss, learning rate, and gradient norm |
| `seconds`, `tokens_per_second` | Update timing and throughput |
| `validation_loss`, `perplexity` | Fixed-window held-out metrics |
| `continuation` | Greedy sample when `--samples` is enabled |

## Recover or export a checkpoint

A native checkpoint resumes training; a portable bundle runs inference. Keep
both if you may continue training later. Native checkpoints contain model
weights, AdamW moments, counters, sampler state, and checksums. Portable bundles
contain the five inference files listed above.

### Resume an interrupted launcher run

Inspect the original run directory and choose a complete checkpoint directory
containing `state.json`. Ignore hidden temporary directories.

```bash
cat "$run/run-info.txt"
ls -d "$run"/checkpoints/step-* | sort -V
checkpoint=$(ls -d "$run"/checkpoints/step-* | sort -V | tail -n 1)
echo "$checkpoint"
ls "$checkpoint/state.json"
```

Restore `device`, `shards`, `tokenizer`, and the original saved config. Run the
resume only when the checkpoint is valid and the final bundle does not already
exist. Adjust timeout to your remaining budget.

```bash
WALL_TIMEOUT_SECONDS=14400 scripts/run-training.sh \
  --run-dir "$run" --resume "$checkpoint" \
  --config "$run/config.toml" --device "$device" \
  --shards "$shards" --tokenizer "$tokenizer" \
  --save-every 250 --keep 3
```

The resumed log is `train-resume-*.log`. The first validation loss should agree
with the saved value on the same backend. If no checkpoint exists, start a
fresh run. Use the same code/build features, tokenizer, shard manifest, and
config when resuming; do not edit a saved config to extend a schedule.

### Export a saved checkpoint without training further

Choose a saved checkpoint from the run. `--stop-after` is an absolute update
count, so setting it equal to the saved step performs zero new updates and then
exports. Use a fresh output directory.

```bash
step=$(basename "$checkpoint" | cut -d- -f2)
out=$(mktemp -d runs/export-XXXXXX)

"$bin/tiny-train" \
  --config "$run/config.toml" --device "$device" \
  --shards "$shards" --tokenizer "$tokenizer" \
  --resume "$checkpoint" --checkpoints "$out/checkpoints" \
  --samples --stop-after "$step" --export "$out/bundle"

bundle="$out/bundle"
ls "$bundle"
```

To continue from that exported bundle's native checkpoint, keep the bundle
intact and run `tiny-train` with the original config, a fresh `--checkpoints`
and `--export` destination, and omit `--stop-after` to finish the remaining
schedule.

The writer validates a reload in a hidden sibling directory before publishing
the bundle via rename. Checksums detect accidental corruption; they are not
authentication. Use trusted local checkpoints and bundle copies.

## Evaluate a model

Use a portable bundle and matching validation shards. The default held-out
evaluation uses deterministic fixed windows (`start = 0, T, 2T, ...` inside each
shard; no padding, sampling, or partial tails).

```bash
report=$(mktemp -d runs/eval-XXXXXX)
"$bin/tiny-eval" heldout \
  --bundle "$bundle" --shards "$shards" \
  --windows 16 --batch-size 4 \
  --output "$report/heldout.json"
cat "$report/heldout.json"
```

Held-out reports include loss, perplexity, bits per raw UTF-8 tokenizer byte,
bundle/tokenizer/dataset identities, window specs, backend/hardware, timing,
and memory. Compare runs with identical windows, context length, and validation
split. To compare different tokenizers, use bits per byte on matching raw text.
For the fixture tutorial, use `--context-length 8 --windows 6 --batch-size 2`.

### Fixed prompt suite

```bash
"$bin/tiny-eval" prompts \
  --bundle "$bundle" \
  --prompts configs/eval-prompts.json \
  --max-new-tokens 32
```

Optional external subjective assessments can be attached with
`--assessment path/to/assessments.json`. Missing assessments or dimensions are
reported as `not_assessed` or `partially_assessed` with explicit nulls; they are
never filled in automatically.

### Benchmarks and summaries

```bash
# Deterministic inference latency/throughput/memory.
"$bin/tiny-eval" bench-inference \
  --bundle "$bundle" \
  --prompt "Once upon a time, there was a little dog named Max." \
  --max-new-tokens 32 --warmup 1 --repetitions 3

# Bounded training throughput/memory (1..=20 updates).
"$bin/tiny-eval" bench-train \
  --config configs/train-fixture.toml \
  --shards tests/fixtures/shards_mini \
  --steps 3

# Combine record JSON reports into summary JSON/Markdown and SVG plots.
"$bin/tiny-eval" summarize \
  --input "$report/heldout.json" \
  --output-dir "$report/summary"
```

All JSON-writing commands support `--output` (or `--output-dir` for
`summarize`) and refuse to overwrite existing artifacts unless `--force` is
given.

## Generate stories

Set `bundle` to a portable directory, for example `runs/tiny/bundle` or
`tests/fixtures/generation_mini`. Match prompt length and output budget to the
model context.

```bash
# Greedy streaming continuation.
"$bin/tiny-generate" --bundle "$bundle" \
  --prompt "Once upon a time" --max-new-tokens 64

# Full JSON report including token IDs, stop reason, and timing.
"$bin/tiny-generate" --bundle "$bundle" \
  --prompt "Once upon a time" --max-new-tokens 64 --format json

# Seeded temperature/top-k/top-p sampling.
"$bin/tiny-generate" --bundle "$bundle" \
  --prompt "Once upon a time" --max-new-tokens 64 \
  --seed 42 --temperature 0.8 --top-k 50 --top-p 0.9

# Recompute the whole prefix instead of using the KV cache.
"$bin/tiny-generate" --bundle "$bundle" \
  --prompt "Once upon a time" --max-new-tokens 16 --no-cache
```

Sampling arguments are validated before inference: `--max-new-tokens` must be
at least 1, temperature finite and strictly positive, top-k at least 1, and
top-p in `(0, 1]`. Top-k is applied before top-p. Omit `--seed` for greedy
decoding; ties go to the lowest token ID. Seeded decoding is reproducible on
the same backend and build.

KV caching is enabled by default. JSON reports include `prompt_token_ids`,
`generated_token_ids`, `prompt_token_count`, `generated_token_count`,
`kv_cache`, `stop_reason` (`eos`, `max_new_tokens`, or `context_limit`), `text`
(prompt plus continuation), and `generated_text` (continuation only). IDs
include an emitted EOS token; decoded text skips tokenizer specials. A larger
budget cannot extend past the model context.

Add `--device gpu` with a GPU-enabled build to run on WGPU backend.

## Optional INT8 storage

Convert a validated FP32 portable bundle into a fresh version-2 weight-only INT8
bundle. The source bundle is unchanged; the loader detects the format and
expands weights to FP32 at load time.

```bash
quant=$(mktemp -d runs/quant-XXXXXX)
cargo run --locked --release -p oxygpt-inference --bin tiny-quantize -- \
  "$bundle" "$quant/int8"

"$bin/tiny-generate" --bundle "$quant/int8" \
  --prompt Once --max-new-tokens 8
```

INT8 reduces on-disk weight size but does not guarantee lower runtime memory or
faster decoding. Allow memory for expanded FP32 weights, the input bundle, and
temporary buffers. Compare held-out metrics on your actual model before
replacing an FP32 bundle.

## Serve the model locally

`tiny-serve` is a bounded local HTTP service with one synchronous model-owning
worker and an explicit queue. Keep it on a trusted host: it has no
authentication, no CORS grant, and no TLS. Use a TLS reverse proxy with
authentication, authorization, rate limits, header/body limits, timeout
settings, and SSE buffering disabled before exposing it further.

In terminal A:

```bash
"$bin/tiny-serve" --bundle "$bundle" --bind 127.0.0.1:8080 --device cpu
```

With a GPU-enabled build, use `--device gpu`. Startup validates the bundle
before binding and prints load time, address, model identity, and limits.
Ctrl-C or SIGTERM cancels requests and joins the worker.

In terminal B:

```bash
base=http://127.0.0.1:8080
curl -fsS "$base/health"
curl -fsS "$base/ready"
curl -fsS "$base/v1/model"

curl -fsS "$base/v1/completions" \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Once upon a time","max_new_tokens":32}'

curl -fsSN "$base/v1/completions" \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Once upon a time","max_new_tokens":32,"stream":true}'
```

`/health` reports `status=ok`. `/ready` reports worker availability and
snapshots of active/queued work; a ready worker may still be busy.
`/v1/model` reports architecture, parameter count, vocabulary, context, EOS,
hashes, bundle version, storage dtype, FP32 runtime, backend, cache support, and
limits.

### Server options

| Option | Default | Range / meaning |
|---|---|---|
| `--bind` | `127.0.0.1:8080` | Loopback address; port `0` chooses an ephemeral port |
| `--device` | `cpu` | `cpu`, or `gpu` in a `--features gpu` build |
| `--max-request-bytes` | `16384` | `1..=1048576` |
| `--max-prompt-bytes` | `4096` | `1..=65536` UTF-8 bytes |
| `--max-prompt-tokens` | `context - 1` | `1..=context - 1` |
| `--max-new-tokens` | `min(64, context - 1)` | `1..=context - 1` |
| `--queue-capacity` | `4` | `1..=256` waiting behind one active worker |
| `--stream-buffer-capacity` | `8` | `1..=256` messages per SSE response |
| `--request-timeout-ms` | `30000` | `1..=300000`, includes body read and queue wait |

### Completion protocol v1

POST JSON to `/v1/completions` with a required string `prompt` that encodes to
at least one token. Unknown fields are rejected. Optional fields:

| Field | Meaning |
|---|---|
| `max_new_tokens` | Positive count; defaults to `min(64, configured cap)` |
| `seed` | Omit for greedy; supply a `u64` for deterministic SplitMix64 sampling |
| `temperature` | Finite, positive; defaults to `1` |
| `top_k` | `1..=vocabulary size`; optional sampling filter |
| `top_p` | `(0, 1]`; optional nucleus threshold applied after top-k |
| `eos_token` | In-vocabulary EOS override; defaults to tokenizer EOS |
| `no_cache` | Boolean; default `false` |
| `stream` | Boolean; default `false` |

Prompts must leave a free context position. Generation stops at EOS, the
requested budget, or the context boundary, even if the requested budget is
larger than remaining space.

JSON responses return `prompt_token_ids`, `generated_token_ids`,
`prompt_token_count`, `generated_token_count`, `kv_cache`, `stop_reason`,
`text` (decoded prompt plus output), and `generated_text` (continuation alone).
IDs include an emitted EOS; decoded text omits tokenizer specials.

SSE responses send one `token` event per generated token with JSON fields `id`
and `text` (which may be empty), then a terminal `done` event containing the
full JSON result plus `tail`. Append `tail` once to the concatenated token
fragments to obtain the full continuation. On failure a terminal `error` event
replaces `done`; EOF without a terminal event means the stream was incomplete.
After SSE headers are sent, the HTTP status remains 200.

Application errors return an `error` object with `code` and a message:

| HTTP | Codes |
|---|---|
| 400 / 422 | `invalid_json` for syntax / schema errors |
| 404 / 405 | `not_found` / method error |
| 413 / 415 | `body_too_large`, `prompt_too_large` / `content_type` |
| 422 | `empty_prompt`, `context_length_exceeded`, `invalid_options` |
| 429 | `busy` (body slots or queue full) |
| 500 / 503 / 504 | `inference` / `unavailable` / `timeout` |

The service does not log prompts or stories by default.

## Python reference and verification

Install the locked Python environment and run the test/lint suite:

```bash
uv sync --locked
uv run --locked pytest
uv run --locked ruff format --check python
uv run --locked ruff check python
```

The independent Python modules live in `python/reference/` and are intentionally
separate from the Rust implementation.

### Tokenizer reference

```python
from python.reference.tokenizer import TokenizerArtifact

tokenizer = TokenizerArtifact.from_file(
    "tests/fixtures/tokenizer_mini/tokenizer.json"
)
ids = tokenizer.encode("Zoë saw a 🐢 near the pond.\n\tIt smiled.")
assert tokenizer.decode(ids) == "Zoë saw a 🐢 near the pond.\n\tIt smiled."
```

### Shard loader reference

```python
from python.reference.shards import ShardDataset, TrainingSampler

with ShardDataset.open("tests/fixtures/shards_mini") as dataset:
    inputs, targets = dataset.window("train", 0, 0, 8)
    assert dataset.fixed_windows("validation", 8)[0] == (0, 0)
    sampler = TrainingSampler(dataset, "train", 8, 42)
    batch_inputs, batch_targets = sampler.next_batch(4)
    assert batch_inputs.shape == batch_targets.shape == (4, 8)
```

### Bigram reference

```python
from python.reference.bigram import (
    BigramModel,
    GenerateOptions,
    generate,
    load_checkpoint,
    save_checkpoint,
)

model = BigramModel(4)
loss = model.train_step([0, 1, 2, 3], [1, 2, 3, 0], 0.5)
tokens = generate(
    model, 0, GenerateOptions(max_new_tokens=8, seed=42, temperature=1.0)
)
save_checkpoint(model, "/tmp/bigram-mini.bigram")
reloaded = load_checkpoint("/tmp/bigram-mini.bigram")
assert reloaded.weights.tolist() == model.weights.tolist()
```

### Bundle and evaluation references

```python
from python.reference.bundle import load_bundle

model, tokenizer = load_bundle("tests/fixtures/generation_mini")
```

The independent Python evaluation path can be run directly:

```bash
uv run --locked python -m python.reference.evaluation \
  --bundle tests/fixtures/generation_mini \
  --shards tests/fixtures/shards_mini \
  --context-length 8 --windows 6 --batch-size 2
```

Python tests generate expectations in temporary directories and compare
against Rust and shared fixture results, including GPT/Llama logits, gradients,
optimizer updates, checkpoint reload/export, KV cache behavior, INT8 checks,
generation, and tokenizer/shard parity.

## Educational tensor engine

`oxygpt-tensor` is a compact CPU FP32 tensor and autodiff implementation used
for learning and cross-checks against Burn and PyTorch. The production CLIs
continue to use Burn.

```bash
cargo test --locked -p oxygpt-tensor -- --nocapture
cargo run --locked --release -p oxygpt-tensor --example matmul
uv run --locked pytest -q python/tests/test_tensor.py
uv run --locked python python/tensor_bench.py
```

## Verify a development installation

Run the full workspace checks from the repository root:

```bash
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
uv run --locked ruff format --check python
uv run --locked ruff check python
uv run --locked pytest
```

The Rust tests use small committed fixtures and Burn Flex on CPU. Python tests
use the locked CPU PyTorch environment. The same checks are defined in
`.github/workflows/ci.yml`. For a GPU-enabled build, optional GPU tests require
host Vulkan access and are separate from CPU verification.

Append `--help` to any binary or subcommand for exact flags, for example:

```bash
target/release/tiny-eval heldout --help
target/release/tiny-generate --help
target/release/tiny-train --help
```

## Troubleshooting

| Symptom | Action |
|---|---|
| Command or model path missing | Return to the repository root, rebuild with `cargo build --locked --release ...`, and check `$bundle` exists. |
| Vocabulary or tokenizer mismatch | Use the shards, tokenizer, and config from one preparation run. Do not edit hashes to bypass validation. |
| Insufficient validation windows | Reduce `--windows` or context within the model limit. For a future training config, reduce `eval_windows` or prepare a larger validation split. |
| `gpu` not offered by `--device` | Rebuild the package with `--features gpu`; if Vulkan cannot find a discrete GPU, use `--device cpu` for a smoke test. |
| Out of memory | Stop the run and try a smaller batch or accumulation in a fresh config. Check available disk/VRAM and token budget. |
| Output destination exists | Choose a fresh path. Existing outputs are protected unless the tool explicitly documents `--force`. |
| Model fails checksum or reload checks | Restore a complete trusted copy or re-export from a verified native checkpoint. Check all five bundle files are present together. |
| Prompt too long or output ends early | Check `stop_reason` and model context. Shorten the prompt or use a larger-context model. |
| Port occupied or server busy | Use `--bind 127.0.0.1:0` and read the printed port, or retry a `429 busy` response with backoff. |
| Tiny fixture repeats punctuation or nonsense | Expected after only a few fixture updates. Train a larger model or use a properly trained local bundle for readable stories. |
| Resume validation loss differs | Ensure the same backend, build features, tokenizer, shard manifest, and saved config are used. Do not edit a saved config to extend a run. |
