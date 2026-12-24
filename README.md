# OxyGPT

**OxyGPT is a Rust-first, from-scratch language-model training and inference
workspace.** It includes a custom byte-level BPE tokenizer, versioned token
shards, an independent PyTorch reference, Burn-based GPT and Llama-inspired
decoders, resumable native training, portable SafeTensors bundles, KV-cache
generation, INT8 weight storage, evaluation/reporting, and a bounded local HTTP
inference service.

The primary implementation is Rust with Burn. Python/PyTorch is optional and
exists to provide an independent numerical reference and interoperability
checks. Models are trained from random initialization on the local TinyStories
dataset—or on the small committed fixtures—and the normal training and
inference CLIs do not require Python.

**New here?** Read the complete
[training-to-inference guide](docs/training-to-inference.md) for setup,
walkthroughs, checkpoint recovery, evaluation, generation, quantization, and
serving.

## What is included

| Capability | Implementation |
|---|---|
| Dataset inspection, deterministic holdout normalization | `crates/dataset`, `tiny-data` |
| Byte-level BPE tokenizer, artifacts, measurement | `crates/tokenizer`, `tiny-tokenize` |
| Versioned little-endian `uint16` token shards and memory-mapped sampler | `crates/shards`, `tiny-data` |
| Bigram baseline model and checkpoints | `crates/bigram`, `tiny-bigram` |
| GPT and Llama-inspired decoder definitions, parity, KV cache, INT8 expansion | `crates/model` |
| Portable bundle validation and deterministic generation | `crates/inference`, `tiny-generate`, `tiny-quantize` |
| Resumable Burn training, AdamW checkpoints, portable bundle export | `crates/training`, `tiny-train` |
| Held-out metrics, prompt suite, benchmarks, summaries, SVG plots | `crates/evaluation`, `tiny-eval` |
| Bounded local HTTP API with SSE streaming | `apps/tiny-serve` |
| Educational FP32 tensor/autodiff engine | `crates/tensor` |
| Independent Python reference and parity tests | `python/reference`, `python/tests` |
| Committed miniature fixtures for tests and tutorials | `tests/fixtures` |

The Python package covers the tokenizer, shard loader, bigram model, GPT and
Llama references, bundle loading, KV cache, INT8 checks, generation,
evaluation, and the educational tensor benchmark.

## Requirements

- Linux x86-64 with a native linker and standard GNU utilities
- Rust **1.100.0** with `rustfmt` and `clippy` (pinned by
  [`rust-toolchain.toml`](rust-toolchain.toml))
- [`uv`](https://docs.astral.sh/uv/) for the optional Python environment
- Python **3.11.18** (pinned by [`.python-version`](.python-version), managed by `uv`)
- Optional: a working Vulkan-capable discrete GPU for the `gpu` feature; CPU
  Burn Flex is the default and is sufficient for tests and small runs

Rust and Python dependencies are pinned by `Cargo.lock` and `uv.lock`. No CUDA
toolkit is required.

## Setup

Run from the repository root:

```sh
cargo fetch --locked
uv sync --locked
```

Build the CPU release tools used in the examples:

```sh
cargo build --locked --release \
  -p tiny-train -p tiny-generate -p tiny-eval -p tiny-serve \
  -p tiny-data -p tiny-tokenize -p tiny-bigram
```

`target/`, `.venv/`, `data/`, `runs/`, `experiments/`, raw datasets, checkpoints,
and model outputs are git-ignored. Keep backups of trained artifacts separately.

## Quick start with the committed fixtures

The repository ships miniature shards, a matching tokenizer, configuration
files, and a portable inference bundle. They are intentionally small and let
you exercise the complete pipeline without downloading or preparing data.

### Generate from the fixture bundle

```sh
target/release/tiny-generate \
  --bundle tests/fixtures/generation_mini \
  --prompt Once \
  --max-new-tokens 4
```

For structured output with token IDs, stop reason, and timing:

```sh
target/release/tiny-generate \
  --bundle tests/fixtures/generation_mini \
  --prompt Once \
  --max-new-tokens 4 \
  --format json
```

### Train, resume, evaluate, and export on the fixture

```sh
mkdir -p runs
run=$(mktemp -d runs/tutorial-XXXXXX)
cp configs/train-fixture.toml "$run/config.toml"

train_fixture() {
  target/release/tiny-train --device cpu --config "$run/config.toml" \
    --shards tests/fixtures/shards_mini \
    --tokenizer tests/fixtures/tokenizer_mini/tokenizer.json \
    --checkpoints "$run/checkpoints" "$@"
}

# Stop after two of the three scheduled updates.
train_fixture --stop-after 2

# Resume from the saved checkpoint and export a portable bundle.
train_fixture --resume "$run/checkpoints/step-2" --export "$run/bundle"

target/release/tiny-eval heldout \
  --bundle "$run/bundle" \
  --shards tests/fixtures/shards_mini \
  --context-length 8 --windows 6 --batch-size 2 \
  --output "$run/heldout.json"

target/release/tiny-generate \
  --bundle "$run/bundle" \
  --prompt Once --max-new-tokens 4 --format json
```

The fixture model is intentionally tiny and only trained for three updates, so
its text is not expected to be coherent. Use it to verify mechanics, not model
quality.

## Full TinyStories workflow

If a local copy of the TinyStories data exists at `tinystories/`, OxyGPT can
prepare it without modifying or downloading raw source files. The raw copy is
treated as read-only.

```sh
mkdir -p data

# 1. Inspect the corpus and write a machine-readable report.
target/release/tiny-data inspect \
  --source tinystories \
  --output data/inspection-report.json

# 2. Normalize to train/validation JSONL with a deterministic story-level holdout.
target/release/tiny-data normalize \
  --source tinystories \
  --output data/normalized \
  --validation-fraction 0.01 --seed 42

# 3. Fit the byte-level BPE tokenizer on the training split only.
target/release/tiny-tokenize train \
  --source data/normalized/train.jsonl \
  --output data/tokenizer \
  --vocab-size 4096 --min-frequency 2

# 4. Measure compression and round-trip behavior on validation stories.
target/release/tiny-tokenize measure \
  --tokenizer data/tokenizer/tokenizer.json \
  --source data/normalized/validation.jsonl \
  --output data/tokenizer/measurement.json

# 5. Pack both splits into verified uint16 token shards.
target/release/tiny-data shard \
  --tokenizer data/tokenizer/tokenizer.json \
  --train-source data/normalized/train.jsonl \
  --validation-source data/normalized/validation.jsonl \
  --output data/processed

target/release/tiny-data verify --processed data/processed
```

Processing the full corpus is a substantial local operation: budget disk space
for normalized JSONL, token shards, checkpoints, and exported bundles. See the
[guide](docs/training-to-inference.md#prepare-tinystories) for reuse checks,
budgeting, and troubleshooting.

## Training

Training configurations live in [`configs/`](configs/):

| Config | Model | Context | Updates | Target tokens | Purpose |
|---|---|---:|---:|---:|---|
| `train-fixture.toml` | GPT, vocab 320 | 16 | 3 | 192 | Committed mini fixtures |
| `train-smoke.toml` | GPT, vocab 4096 | 16 | 16 | 1,024 | Short real-data mechanics check |
| `llama-smoke.toml` | Grouped-query Llama | 16 | 16 | 1,024 | Short Llama mechanics check |
| `nano.toml` | GPT, 4 layers, width 128 | 256 | 10,000 | 10,240,000 | Smaller pretraining run |
| `tiny.toml` | GPT, 6 layers, width 256 | 256 | 3,052 | 100,007,936 | Larger pretraining run |

Configs define model dimensions, batch size, gradient accumulation, optimizer
settings, seed, schedule, and fixed validation window count. `kv_heads` under
`[model]` selects the Llama-inspired decoder; omit it for GPT. An optimizer
update consumes `batch_size × accumulation × context` target tokens.

### Direct training

```sh
mkdir -p runs/check
target/release/tiny-train \
  --device cpu \
  --config configs/train-smoke.toml \
  --shards data/processed \
  --tokenizer data/tokenizer/tokenizer.json \
  --checkpoints runs/check/checkpoints \
  --save-every 8 --keep 2 --samples \
  --export runs/check/bundle
```

Training prints initial/final fixed-window validation loss, per-update
loss/throughput lines, checkpoint validation loss/perplexity, and optional
greedy continuations with `--samples`.

### Safe launcher

For real runs, use [`scripts/run-training.sh`](scripts/run-training.sh). It
creates a unique run directory, snapshots the config, enables checkpoints,
samples, and export, logs hardware/command metadata, and supports wall-clock
limits and checkpoint retention:

```sh
# CPU example:
scripts/run-training.sh \
  --device cpu --config configs/train-smoke.toml \
  --shards data/processed --tokenizer data/tokenizer/tokenizer.json \
  --name smoke --save-every 8 --keep 2
```

For GPU runs, build with `--features gpu`, pass `--device gpu`, and ensure a
working Vulkan driver is available:

```sh
cargo build --locked --release --features gpu -p tiny-train -p tiny-generate -p tiny-serve
WALL_TIMEOUT_SECONDS=14400 scripts/run-training.sh \
  --device gpu --config configs/nano.toml \
  --shards data/processed --tokenizer data/tokenizer/tokenizer.json \
  --save-every 250 --keep 3
```

The launcher records `run_dir`, `log`, `wall_seconds`, and `exit_status`.
Runs longer than 100 updates require checkpoints, samples, and export, or an
explicit `--allow-unsaved` opt-out.

### Checkpoints and portable bundles

A native checkpoint (`checkpoints/step-N/`) contains model weights, AdamW
moments, and resumable training state. A portable bundle (`bundle/`) contains:

- `model.safetensors`
- `tokenizer.json`
- `config.json`
- `metadata.json`
- `checksums.json`

Resume from a saved step with `--resume <checkpoint-dir>`. Export a completed or
earlier checkpoint to a fresh directory with `--export <new-bundle-dir>` and an
absolute `--stop-after <step>` when stopping early. Keep the tokenizer, shards,
config, and backend consistent when resuming. See the
[guide](docs/training-to-inference.md#recover-or-export-a-checkpoint) for exact
recovery and export commands.

## Evaluation and reporting

`tiny-eval` provides held-out metrics, fixed prompt suites, inference and
training benchmarks, and reproducible summaries.

```sh
mkdir -p runs/eval
# Held-out loss, perplexity, and bits-per-byte.
target/release/tiny-eval heldout \
  --bundle runs/check/bundle \
  --shards data/processed \
  --windows 16 --batch-size 4 \
  --output runs/eval/heldout.json

# Fixed prompt suite with optional subjective assessments.
target/release/tiny-eval prompts \
  --bundle runs/check/bundle \
  --prompts configs/eval-prompts.json \
  --max-new-tokens 32

# Benchmark inference latency/throughput.
target/release/tiny-eval bench-inference \
  --bundle runs/check/bundle \
  --prompt "Once upon a time" \
  --max-new-tokens 32 --warmup 1 --repetitions 3

# Bounded training update benchmark.
target/release/tiny-eval bench-train \
  --config configs/train-fixture.toml \
  --shards tests/fixtures/shards_mini \
  --steps 3

# Combine report JSON files into summary.json, summary.md, and SVG plots.
target/release/tiny-eval summarize \
  --input runs/eval/heldout.json \
  --output-dir runs/eval/summary
```

Metrics are deterministic for matching data, windows, context length, bundle,
and backend. Missing subjective assessments are reported explicitly as
`not_assessed` or `partially_assessed`; they are never fabricated.

## Generation, KV cache, and sampling

```sh
# Greedy generation with streaming continuation text.
target/release/tiny-generate \
  --bundle runs/check/bundle \
  --prompt "Once upon a time" \
  --max-new-tokens 32

# Seeded sampling with temperature, top-k, and top-p.
target/release/tiny-generate \
  --bundle runs/check/bundle \
  --prompt "Once upon a time" \
  --max-new-tokens 32 \
  --seed 42 --temperature 0.8 --top-k 50 --top-p 0.9

# Structured JSON output.
target/release/tiny-generate \
  --bundle runs/check/bundle \
  --prompt "Once upon a time" \
  --max-new-tokens 16 --format json
```

- Omit `--seed` for greedy decoding.
- With a seed, `temperature` must be finite and positive; `top-k` is applied
  before `top-p`.
- KV caching is enabled by default. Add `--no-cache` to recompute the full
  prefix each step.
- Generation stops at EOS, the requested token budget, or the model context
  limit. `context_limit` reports the latter.
- `text` includes the prompt; `generated_text` is the continuation only.
- `--device gpu` is available only when built with `--features gpu`.

## INT8 weight storage

Convert an FP32 portable bundle into a fresh version-2 weight-only INT8 bundle.
The loader detects the format from metadata and expands weights back to FP32 at
load time.

```sh
quant=$(mktemp -d runs/quant-XXXXXX)
cargo run --locked --release -p oxygpt-inference --bin tiny-quantize -- \
  runs/check/bundle "$quant/int8"

target/release/tiny-generate \
  --bundle "$quant/int8" \
  --prompt Once --max-new-tokens 8
```

INT8 storage reduces on-disk weight size; it does not guarantee lower runtime
memory or faster decoding. Keep the FP32 bundle for comparison.

## Local HTTP inference service

`tiny-serve` provides a bounded loopback HTTP API with JSON and SSE streaming
responses. It is intended for trusted local development only; it has no
authentication or CORS configuration.

```sh
target/release/tiny-serve \
  --bundle runs/check/bundle \
  --bind 127.0.0.1:8080
```

From another terminal:

```sh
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

Request fields include `prompt`, `max_new_tokens`, `temperature`, `seed`,
`top_k`, `top_p`, `eos_token`, `no_cache`, and `stream`. Unknown fields are
rejected. Server limits cover body/prompt bytes, prompt/new-token counts, queue
capacity, stream buffering, and request timeout. SSE emits per-token `token`
events followed by a terminal `done` event; append `tail` from `done` once to
the concatenated token fragments for the full continuation. A terminal `error`
event replaces `done` on failure.

## Independent Python reference

```sh
uv sync --locked
uv run --locked pytest
uv run --locked ruff check python
```

Examples of reference usage from the repository root:

```python
from python.reference.tokenizer import TokenizerArtifact

tok = TokenizerArtifact.from_file(
    "tests/fixtures/tokenizer_mini/tokenizer.json"
)
ids = tok.encode("Once upon a time.")
assert tok.decode(ids) == "Once upon a time."
```

```python
from python.reference.shards import ShardDataset, TrainingSampler

with ShardDataset.open("tests/fixtures/shards_mini") as dataset:
    inputs, targets = dataset.window("train", 0, 0, 8)
    sampler = TrainingSampler(dataset, "train", 8, 42)
    batch_inputs, batch_targets = sampler.next_batch(4)
```

```python
from python.reference.bundle import load_bundle

model, tokenizer = load_bundle("tests/fixtures/generation_mini")
```

Python is also used to regenerate fixture expectations and to run independent
evaluation and tensor checks. See the [guide](docs/training-to-inference.md)
for the full command set.

## Educational tensor engine

`oxygpt-tensor` is a separate, small CPU FP32 tensor/autodiff implementation
used for educational exercises and cross-checks. It does not replace Burn in
the production CLIs.

```sh
cargo test --locked -p oxygpt-tensor -- --nocapture
cargo run --locked --release -p oxygpt-tensor --example matmul
uv run --locked pytest -q python/tests/test_tensor.py
uv run --locked python python/tensor_bench.py
```

## Development checks

```sh
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
uv run --locked ruff format --check python
uv run --locked ruff check python
uv run --locked pytest
```

The same checks are configured in [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## Artifact identifiers

The project, Rust packages, CLI descriptions, Python package, and versioned
artifact identifiers all use the **OxyGPT** naming. Wire-format tags embedded in
checkpoints, SafeTensors headers, and producer tools are `oxygpt-*` (for example
`oxygpt-gpt-v1`, `oxygpt-llama-v1`, `oxygpt-i8-row-v1`, and `oxygpt-tiny-*`
tool names), and bigram checkpoints start with the 8-byte magic `OXYGBG01`.

## Documentation

- [Training-to-inference guide](docs/training-to-inference.md) — complete setup,
  fixtures, data preparation, training, resume/export, evaluation, generation,
  quantization, serving, and troubleshooting.
- Run any binary or subcommand with `--help` for exact flags, for example
  `target/release/tiny-eval heldout --help`.
