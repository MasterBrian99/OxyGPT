#!/usr/bin/env bash
# Run TinyStories training with persistent, uniquely named artifacts.
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"

config=""
shards="data/processed"
tokenizer="data/tokenizer/tokenizer.json"
device="gpu"
prefix="train"
run_dir=""
resume=""
save_every=250
keep=3
stop_after=""
extra=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) config=${2:?}; shift 2 ;;
    --shards) shards=${2:?}; shift 2 ;;
    --tokenizer) tokenizer=${2:?}; shift 2 ;;
    --device) device=${2:?}; shift 2 ;;
    --name) prefix=${2:?}; shift 2 ;;
    --run-dir) run_dir=${2:?}; shift 2 ;;
    --resume) resume=${2:?}; shift 2 ;;
    --save-every) save_every=${2:?}; shift 2 ;;
    --keep) keep=${2:?}; shift 2 ;;
    --stop-after) stop_after=${2:?}; shift 2 ;;
    --) shift; extra=("$@"); break ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$config" ]] || { echo "--config is required" >&2; exit 2; }
[[ -f "$config" ]] || { echo "missing config: $config" >&2; exit 2; }
[[ -f "$tokenizer" ]] || { echo "missing tokenizer: $tokenizer" >&2; exit 2; }
[[ -d "$shards" ]] || { echo "missing shards: $shards" >&2; exit 2; }
bin="target/release/tiny-train"
if [[ ! -x "$bin" ]]; then
  echo "missing $bin; build with: cargo build --release --locked -p tiny-train --features gpu" >&2
  exit 2
fi
stamp=$(date -u +%Y%m%dT%H%M%SZ)
if [[ -n "$resume" ]]; then
  [[ -n "$run_dir" ]] || { echo "--resume requires --run-dir for the original run" >&2; exit 2; }
  [[ -d "$run_dir" ]] || { echo "missing run directory: $run_dir" >&2; exit 2; }
  [[ -f "$resume/state.json" ]] || { echo "missing checkpoint state: $resume/state.json" >&2; exit 2; }
  cmp -s "$config" "$run_dir/config.toml" || {
    echo "config differs from saved run config: $run_dir/config.toml" >&2
    exit 2
  }
  log="$run_dir/train-resume-$stamp.log"
else
  if [[ -z "$run_dir" ]]; then
    mkdir -p runs
    run_dir=$(mktemp -d "runs/$prefix-XXXXXX")
  else
    [[ ! -e "$run_dir" ]] || { echo "run directory already exists: $run_dir" >&2; exit 2; }
    mkdir -p "$run_dir"
  fi
  cp "$config" "$run_dir/config.toml"
  log="$run_dir/train.log"
fi

[[ ! -e "$run_dir/bundle" ]] || { echo "bundle destination already exists: $run_dir/bundle" >&2; exit 2; }
chmod 700 "$run_dir"
echo "run_dir=$run_dir"
echo "log=$log"

args=(
  "$bin" --device "$device" --config "$config" --shards "$shards"
  --tokenizer "$tokenizer" --checkpoints "$run_dir/checkpoints"
  --save-every "$save_every" --keep "$keep" --samples --export "$run_dir/bundle"
)
if [[ -n "$resume" ]]; then
  args+=(--resume "$resume")
fi
if [[ -n "$stop_after" ]]; then
  args+=(--stop-after "$stop_after")
fi
args+=("${extra[@]}")

gpu_log="$run_dir/gpu-$stamp.log"
stop_file="$run_dir/.gpu-monitor-$stamp.stop"
gpu_interval=${GPU_MONITOR_INTERVAL:-10}
started=$(date -u +%Y-%m-%dT%H:%M:%SZ)
start_ns=$(date +%s%N)

if [[ "$gpu_interval" =~ ^[0-9]+$ ]] && (( gpu_interval > 0 )) && command -v nvidia-smi >/dev/null; then
  (
    while [[ ! -e "$stop_file" ]]; do
      line=$(nvidia-smi \
        --query-gpu=timestamp,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw \
        --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)
      if [[ -n "$line" ]]; then
        printf '%s\n' "$line" >> "$gpu_log"
      fi
      sleep "$gpu_interval"
    done
  ) &
  monitor_pid=$!
else
  monitor_pid=""
fi

cleanup() {
  if [[ -n "$monitor_pid" ]]; then
    touch "$stop_file"
    wait "$monitor_pid" 2>/dev/null || true
    rm -f "$stop_file"
  fi
}
trap cleanup EXIT

{
  echo "started_at=$started"
  echo "resume=${resume:-none}"
  echo "device=$device"
  echo "config=$config"
  echo "config_sha256=$(sha256sum "$config" | awk '{print $1}')"
  echo "shards=$shards"
  echo "manifest_sha256=$(sha256sum "$shards/manifest.json" | awk '{print $1}')"
  echo "tokenizer=$tokenizer"
  echo "tokenizer_sha256=$(sha256sum "$tokenizer" | awk '{print $1}')"
  echo "binary_sha256=$(sha256sum "$bin" | awk '{print $1}')"
  echo "git_revision=$(git describe --always --dirty --abbrev=40 2>/dev/null || echo unknown)"
  echo "git_status=$(git status --porcelain | tr '\n' ';')"
  echo "command=${args[*]}"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || true
  echo "---"
} >> "$run_dir/run-info.txt"

runner=()
if [[ -n "${WALL_TIMEOUT_SECONDS:-}" ]]; then
  command -v timeout >/dev/null || { echo "WALL_TIMEOUT_SECONDS requires timeout" >&2; exit 2; }
  runner=(timeout --signal=TERM --kill-after=30 "$WALL_TIMEOUT_SECONDS")
fi

set +e
"${runner[@]}" "${args[@]}" 2>&1 | tee "$log"
status=${PIPESTATUS[0]}
set -e

finished=$(date -u +%Y-%m-%dT%H:%M:%SZ)
end_ns=$(date +%s%N)
wall=$(awk -v a="$start_ns" -v b="$end_ns" 'BEGIN { printf "%.3f", (b - a) / 1e9 }')
{
  echo "finished_at=$finished"
  echo "wall_seconds=$wall"
  echo "exit_status=$status"
  echo "log=$log"
  echo "---"
} >> "$run_dir/run-info.txt"

echo "run_dir=$run_dir"
echo "log=$log"
echo "wall_seconds=$wall"
echo "exit_status=$status"
exit "$status"
