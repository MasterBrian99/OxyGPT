use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use oxygpt_shards::{
    OpenOptions, ShardError, ShardManifest, ShardOptions, ShardSet, Split, TrainingSampler, Window,
    verify_processed_directory, write_shards,
};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tempfile::TempDir;

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/shards_mini")
}

fn tokenizer_fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tokenizer_mini")
}

fn copy_fixture() -> (TempDir, PathBuf) {
    let temp = tempfile::tempdir().expect("create temp directory");
    let destination = temp.path().join("shards");
    fs::create_dir(&destination).expect("create fixture copy");
    for entry in fs::read_dir(fixture_dir()).expect("read fixture directory") {
        let entry = entry.expect("fixture entry");
        if entry.file_type().expect("fixture file type").is_file() {
            fs::copy(entry.path(), destination.join(entry.file_name())).expect("copy fixture file");
        }
    }
    (temp, destination)
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).expect("read JSON file")).expect("parse JSON file")
}

fn write_json(path: &Path, value: &Value) {
    let mut bytes = serde_json::to_vec_pretty(value).expect("serialize JSON");
    bytes.push(b'\n');
    fs::write(path, bytes).expect("write JSON file");
}

fn edit_manifest(directory: &Path, edit: impl FnOnce(&mut Value)) {
    let path = directory.join("manifest.json");
    let mut value = read_json(&path);
    edit(&mut value);
    write_json(&path, &value);
}

fn update_manifest_shard_sha256(directory: &Path, split: &str, shard: usize) {
    let manifest_path = directory.join("manifest.json");
    let manifest = read_json(&manifest_path);
    let file = manifest["splits"][split]["shards"][shard]["file"]
        .as_str()
        .expect("shard file name");
    let digest = hex::encode(Sha256::digest(
        fs::read(directory.join(file)).expect("read shard"),
    ));
    edit_manifest(directory, |value| {
        value["splits"][split]["shards"][shard]["sha256"] = Value::String(digest);
    });
}

#[derive(Debug, Deserialize)]
struct ParityCases {
    format_version: u32,
    tokenizer: TokenizerCase,
    splits: BTreeMap<String, SplitCase>,
    token_ranges: Vec<TokenRangeCase>,
    windows: Vec<WindowCase>,
    batches: Vec<BatchCase>,
    fixed_windows: Vec<FixedCase>,
    samplers: Vec<SamplerCase>,
}

#[derive(Debug, Deserialize)]
struct TokenizerCase {
    path: String,
    bytes: u64,
    sha256: String,
    vocab_size: usize,
    special_tokens: BTreeMap<String, u32>,
    eos_token_id: u32,
}

#[derive(Debug, Deserialize)]
struct SplitCase {
    token_count: u64,
    shard_count: usize,
    shard_tokens: Vec<u64>,
    records: u64,
}

#[derive(Debug, Deserialize)]
struct TokenRangeCase {
    name: String,
    split: String,
    shard: usize,
    start: u64,
    length: u64,
    ids: Vec<u16>,
}

#[derive(Debug, Deserialize)]
struct WindowCase {
    name: String,
    split: String,
    shard: usize,
    start: u64,
    context_length: usize,
    inputs: Vec<u16>,
    targets: Vec<u16>,
}

#[derive(Debug, Deserialize)]
struct BatchCase {
    name: String,
    split: String,
    context_length: usize,
    windows: Vec<(usize, u64)>,
    inputs: Vec<Vec<u16>>,
    targets: Vec<Vec<u16>>,
}

#[derive(Debug, Deserialize)]
struct FixedCase {
    name: String,
    split: String,
    context_length: usize,
    windows: Vec<(usize, u64)>,
}

#[derive(Debug, Deserialize)]
struct SamplerCase {
    name: String,
    split: String,
    context_length: usize,
    seed: u64,
    total_windows: u64,
    draws: Vec<(usize, u64)>,
    batch_windows: Vec<(usize, u64)>,
    batch_inputs: Vec<Vec<u16>>,
    batch_targets: Vec<Vec<u16>>,
}

fn parse_split(name: &str) -> Split {
    Split::parse(name).expect("valid split")
}

fn flatten(rows: &[Vec<u16>]) -> Vec<u16> {
    rows.iter().flatten().copied().collect()
}

fn load_parity_cases() -> ParityCases {
    serde_json::from_slice(
        &fs::read(fixture_dir().join("parity_cases.json")).expect("read parity cases"),
    )
    .expect("parse parity cases")
}

#[test]
fn fixture_opens_and_matches_manifest_and_raw_endianness() {
    let fixture = fixture_dir();
    let set = ShardSet::open(&fixture).expect("open fixture");
    let manifest = set.manifest();
    assert_eq!(manifest.format_version, 1);
    assert_eq!(manifest.tool, "orvaxis-tiny-data");
    assert_eq!(manifest.operation, "shard");
    assert_eq!(manifest.tokenizer.bytes, 9_288);
    assert_eq!(
        manifest.tokenizer.sha256,
        "09823510c55f1f9740d9ff5683a7ce07d56eec771a966e2b1e99c6cea9c46fc3"
    );
    assert_eq!(manifest.tokenizer.vocab_size, 320);
    assert_eq!(manifest.tokenizer.eos_token_id, 3);
    assert_eq!(manifest.tokenizer.special_tokens["<eos>"], 3);
    assert_eq!(manifest.encoding.dtype, "uint16");
    assert_eq!(manifest.encoding.byte_order, "little");
    assert_eq!(manifest.encoding.bytes_per_token, 2);
    assert_eq!(manifest.encoding.story_separator_id, 3);
    assert!(manifest.encoding.cross_story_attention);
    assert_eq!(manifest.encoding.shard_boundary, "story");
    assert!(manifest.encoding.windows_within_shard);
    assert_eq!(manifest.splits.train.token_count, 612);
    assert_eq!(manifest.splits.train.shards.len(), 15);
    assert_eq!(manifest.splits.validation.token_count, 184);
    assert_eq!(manifest.splits.validation.shards.len(), 4);
    assert_eq!(set.train().token_count(), 612);
    assert_eq!(set.validation().token_count(), 184);

    // Verify the on-disk bytes really are little-endian uint16 values and that
    // the reader's IDs correspond byte-for-byte to the fixture files.
    for split in [Split::Train, Split::Validation] {
        let reader = set.split(split);
        for (index, entry) in reader.manifest().shards.iter().enumerate() {
            let bytes = fs::read(fixture.join(&entry.file)).expect("read shard bytes");
            assert_eq!(bytes.len() as u64, entry.bytes);
            let tokens = reader
                .read_tokens(index, 0, entry.tokens)
                .expect("read complete shard");
            assert_eq!(tokens.len() as u64, entry.tokens);
            for (position, &token) in tokens.iter().enumerate() {
                let offset = position * 2;
                assert_eq!(
                    bytes[offset..offset + 2],
                    token.to_le_bytes(),
                    "shard {} token {position}",
                    entry.file
                );
            }
        }
    }
    let first = set.train().read_tokens(0, 0, 5).expect("first tokens");
    assert_eq!(first, vec![304, 307, 224, 88, 83]);
    assert_eq!(
        fs::read(fixture.join("train-0000.bin")).expect("read first shard")[..2],
        [0x30, 0x01]
    );

    let verified = verify_processed_directory(&fixture, true).expect("verify fixture");
    assert_eq!(verified, *manifest);
}

#[test]
fn parity_cases_match_rust_reader_and_sampler() {
    let fixture = fixture_dir();
    let cases = load_parity_cases();
    assert_eq!(cases.format_version, 1);
    let set = ShardSet::open(&fixture).expect("open fixture");
    let manifest = set.manifest();
    assert_eq!(manifest.tokenizer.path, cases.tokenizer.path);
    assert_eq!(manifest.tokenizer.bytes, cases.tokenizer.bytes);
    assert_eq!(manifest.tokenizer.sha256, cases.tokenizer.sha256);
    assert_eq!(manifest.tokenizer.vocab_size, cases.tokenizer.vocab_size);
    assert_eq!(
        manifest.tokenizer.special_tokens,
        cases.tokenizer.special_tokens
    );
    assert_eq!(
        manifest.tokenizer.eos_token_id,
        cases.tokenizer.eos_token_id
    );
    for (name, expected) in &cases.splits {
        let split = parse_split(name);
        let reader = set.split(split);
        assert_eq!(reader.token_count(), expected.token_count);
        assert_eq!(reader.shard_count(), expected.shard_count);
        assert_eq!(reader.manifest().source.records, expected.records);
        let shard_tokens: Vec<u64> = reader
            .manifest()
            .shards
            .iter()
            .map(|entry| entry.tokens)
            .collect();
        assert_eq!(shard_tokens, expected.shard_tokens);
    }

    for case in &cases.token_ranges {
        let reader = set.split(parse_split(&case.split));
        let actual = reader
            .read_tokens(case.shard, case.start, case.length)
            .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        assert_eq!(actual, case.ids, "{}", case.name);
    }

    for case in &cases.windows {
        let reader = set.split(parse_split(&case.split));
        let actual = reader
            .window(case.shard, case.start, case.context_length)
            .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        assert_eq!(actual.inputs, case.inputs, "{}", case.name);
        assert_eq!(actual.targets, case.targets, "{}", case.name);
        assert_eq!(
            actual.targets[..case.context_length - 1],
            actual.inputs[1..],
            "{} targets must be inputs shifted by one",
            case.name
        );
        let full = reader
            .read_tokens(case.shard, case.start, (case.context_length + 1) as u64)
            .expect("read T+1 tokens");
        assert_eq!(actual.inputs, full[..case.context_length]);
        assert_eq!(actual.targets, full[1..]);
    }

    for case in &cases.batches {
        let reader = set.split(parse_split(&case.split));
        let windows: Vec<Window> = case
            .windows
            .iter()
            .map(|&(shard, start)| Window { shard, start })
            .collect();
        let actual = reader
            .batch(&windows, case.context_length)
            .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        assert_eq!(actual.batch_size, windows.len());
        assert_eq!(actual.context_length, case.context_length);
        assert_eq!(actual.inputs, flatten(&case.inputs), "{}", case.name);
        assert_eq!(actual.targets, flatten(&case.targets), "{}", case.name);
        for (row, (inputs, targets)) in case.inputs.iter().zip(&case.targets).enumerate() {
            assert_eq!(inputs.len(), case.context_length);
            assert_eq!(targets.len(), case.context_length);
            assert_eq!(targets[..case.context_length - 1], inputs[1..]);
            let expected = reader
                .window(windows[row].shard, windows[row].start, case.context_length)
                .expect("row window");
            assert_eq!(&expected.inputs, inputs);
            assert_eq!(&expected.targets, targets);
        }
    }

    for case in &cases.fixed_windows {
        let reader = set.split(parse_split(&case.split));
        let actual: Vec<(usize, u64)> = reader
            .fixed_windows(case.context_length)
            .unwrap_or_else(|error| panic!("{}: {error}", case.name))
            .map(|window| (window.shard, window.start))
            .collect();
        assert_eq!(actual, case.windows, "{}", case.name);
        for &(shard, start) in &actual {
            reader
                .window(shard, start, case.context_length)
                .expect("fixed window must contain T+1 tokens");
        }
    }

    for case in &cases.samplers {
        let reader = set.split(parse_split(&case.split));
        let mut sampler = TrainingSampler::new(&reader, case.context_length, case.seed)
            .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        assert_eq!(sampler.seed(), case.seed);
        assert_eq!(sampler.context_length(), case.context_length);
        assert_eq!(sampler.total_windows(), case.total_windows);
        let actual_draws: Vec<(usize, u64)> = (0..case.draws.len())
            .map(|_| {
                let window = sampler.next_window();
                (window.shard, window.start)
            })
            .collect();
        assert_eq!(actual_draws, case.draws, "{}", case.name);

        let mut batch_sampler = TrainingSampler::new(&reader, case.context_length, case.seed)
            .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        let batch = batch_sampler
            .next_batch(&reader, case.batch_windows.len())
            .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        assert_eq!(batch.batch_size, case.batch_windows.len());
        assert_eq!(batch.context_length, case.context_length);
        assert_eq!(batch.inputs, flatten(&case.batch_inputs), "{}", case.name);
        assert_eq!(batch.targets, flatten(&case.batch_targets), "{}", case.name);
        for (row, &(shard, start)) in case.batch_windows.iter().enumerate() {
            let expected = reader
                .window(shard, start, case.context_length)
                .expect("sampled batch row");
            assert_eq!(
                &batch.inputs[row * case.context_length..(row + 1) * case.context_length],
                expected.inputs.as_slice()
            );
            assert_eq!(
                &batch.targets[row * case.context_length..(row + 1) * case.context_length],
                expected.targets.as_slice()
            );
        }
    }
}

#[test]
fn shifted_targets_and_window_boundaries_are_enforced() {
    let set = ShardSet::open(&fixture_dir()).expect("open fixture");
    let train = set.train();
    let shard_tokens = train.shard_tokens(0).expect("shard 0 tokens");
    assert_eq!(shard_tokens, 45);
    let context = 8usize;
    let last_start = shard_tokens - context as u64 - 1;
    assert_eq!(last_start, 36);
    let window = train.window(0, last_start, context).expect("last window");
    assert_eq!(window.inputs.len(), context);
    assert_eq!(window.targets.len(), context);
    assert_eq!(window.targets[..context - 1], window.inputs[1..]);
    let full = train
        .read_tokens(0, last_start, context as u64 + 1)
        .expect("full T+1 window");
    assert_eq!(window.inputs, full[..context]);
    assert_eq!(window.targets, full[1..]);

    let error = train
        .window(0, last_start + 1, context)
        .expect_err("window past T+1 boundary must fail");
    assert!(matches!(
        error,
        ShardError::WindowOutOfBounds {
            context_length: 8,
            shard_tokens: 45,
            ..
        }
    ));
    assert!(matches!(
        train.window(0, 0, 0),
        Err(ShardError::InvalidArgument(_))
    ));
    assert!(matches!(
        train.window(0, u64::MAX, 8),
        Err(ShardError::WindowOutOfBounds { .. })
    ));
    assert!(matches!(
        train.window(99, 0, 8),
        Err(ShardError::ShardIndexOutOfBounds { .. })
    ));

    assert!(
        train
            .read_tokens(0, shard_tokens, 0)
            .expect("empty tail range")
            .is_empty()
    );
    assert!(matches!(
        train.read_tokens(0, shard_tokens, 1),
        Err(ShardError::TokenRangeOutOfBounds { .. })
    ));
    assert!(matches!(
        train.read_tokens(0, u64::MAX, 2),
        Err(ShardError::TokenRangeOutOfBounds { .. })
    ));
    assert!(matches!(
        train.read_tokens(0, 0, u64::MAX),
        Err(ShardError::TokenRangeOutOfBounds { .. })
    ));
    assert!(matches!(
        train.batch(&[], context),
        Err(ShardError::InvalidArgument(_))
    ));
    assert!(matches!(
        train.batch(&[Window { shard: 0, start: 0 }], 0),
        Err(ShardError::InvalidArgument(_))
    ));
}

#[test]
fn fixed_evaluation_windows_are_deterministic_and_exclude_incomplete_tails() {
    let set = ShardSet::open(&fixture_dir()).expect("open fixture");
    let validation = set.validation();
    let first: Vec<(usize, u64)> = validation
        .fixed_windows(8)
        .expect("fixed windows")
        .map(|window| (window.shard, window.start))
        .collect();
    let second: Vec<(usize, u64)> = validation
        .fixed_windows(8)
        .expect("fixed windows are deterministic")
        .map(|window| (window.shard, window.start))
        .collect();
    assert_eq!(first, second);
    assert_eq!(first.len(), 22);
    // Shard 0 has 41 tokens: starts 0,8,16,24,32 (last uses tokens 32..=40).
    assert_eq!(
        first
            .iter()
            .filter(|(shard, _)| *shard == 0)
            .copied()
            .collect::<Vec<_>>(),
        vec![(0, 0), (0, 8), (0, 16), (0, 24), (0, 32)]
    );
    // Shard 2 has 50 tokens: starts through 40, leaving one trailing token.
    assert_eq!(
        first
            .iter()
            .filter(|(shard, _)| *shard == 2)
            .copied()
            .collect::<Vec<_>>(),
        vec![(2, 0), (2, 8), (2, 16), (2, 24), (2, 32), (2, 40)]
    );
    for &(shard, start) in &first {
        let tokens = validation.shard_tokens(shard).expect("shard size");
        assert!(start + 9 <= tokens);
        validation
            .window(shard, start, 8)
            .expect("fixed window has T+1 valid tokens");
    }
    // Shard 3 has 52 tokens, so T = 51 yields exactly one full window.
    let max_context: Vec<(usize, u64)> = validation
        .fixed_windows(51)
        .expect("max context window")
        .map(|window| (window.shard, window.start))
        .collect();
    assert_eq!(max_context, vec![(3, 0)]);
    assert!(matches!(
        validation.fixed_windows(0),
        Err(ShardError::InvalidArgument(_))
    ));
    assert!(matches!(
        validation.fixed_windows(52),
        Err(ShardError::NoEligibleWindows { .. })
    ));
}

#[test]
fn training_sampler_is_deterministic_bounded_and_split_specific() {
    let set = ShardSet::open(&fixture_dir()).expect("open fixture");
    let train = set.train();
    let validation = set.validation();
    let context = 8usize;
    let expected_total: u64 = train
        .manifest()
        .shards
        .iter()
        .map(|entry| entry.tokens.saturating_sub(context as u64))
        .sum();
    let mut first = TrainingSampler::new(&train, context, 42).expect("sampler");
    assert_eq!(first.total_windows(), expected_total);
    assert_eq!(first.total_windows(), 492);
    let draws: Vec<(usize, u64)> = (0..200)
        .map(|_| {
            let window = first.next_window();
            assert!(window.shard < train.shard_count());
            let tokens = train.shard_tokens(window.shard).expect("shard size");
            assert!(window.start + (context as u64) < tokens);
            (window.shard, window.start)
        })
        .collect();
    let mut second = TrainingSampler::new(&train, context, 42).expect("sampler");
    let repeated: Vec<(usize, u64)> = (0..200)
        .map(|_| {
            let window = second.next_window();
            (window.shard, window.start)
        })
        .collect();
    assert_eq!(draws, repeated);

    let mut resumed = TrainingSampler::new(&train, context, 42).expect("sampler");
    resumed.restore_rng_state(first.rng_state());
    for _ in 0..100 {
        assert_eq!(first.next_window(), resumed.next_window());
    }

    let mut different = TrainingSampler::new(&train, context, 43).expect("sampler");
    let other: Vec<(usize, u64)> = (0..8)
        .map(|_| {
            let window = different.next_window();
            (window.shard, window.start)
        })
        .collect();
    assert_ne!(&draws[..8], other.as_slice());

    let batch = first.next_batch(&train, 4).expect("batch");
    assert_eq!(batch.batch_size, 4);
    assert_eq!(batch.context_length, context);
    assert_eq!(batch.inputs.len(), 4 * context);
    assert_eq!(batch.targets.len(), 4 * context);
    assert!(matches!(
        first.next_batch(&train, 0),
        Err(ShardError::InvalidArgument(_))
    ));
    assert!(matches!(
        first.next_batch(&validation, 1),
        Err(ShardError::InvalidArgument(_))
    ));
    assert!(matches!(
        TrainingSampler::new(&train, 0, 1),
        Err(ShardError::InvalidArgument(_))
    ));
    assert!(matches!(
        TrainingSampler::new(&validation, 52, 1),
        Err(ShardError::NoEligibleWindows { .. })
    ));
}

#[test]
fn writer_reproduces_fixture_and_supports_bos_insertion() {
    let tokenizer_dir = tokenizer_fixture_dir();
    let tokenizer = tokenizer_dir.join("tokenizer.json");
    let train_source = tokenizer_dir.join("train.jsonl");
    let validation_source = tokenizer_dir.join("validation.jsonl");
    let fixture =
        ShardManifest::from_file(&fixture_dir().join("manifest.json")).expect("fixture manifest");

    let temp = tempfile::tempdir().expect("temp output");
    let output = temp.path().join("processed");
    let manifest = write_shards(
        &tokenizer,
        &train_source,
        &validation_source,
        &output,
        &ShardOptions {
            shard_target_tokens: 64,
            insert_bos: false,
            force: false,
        },
    )
    .expect("write fixture shards");
    assert_eq!(manifest.format_version, 1);
    assert_eq!(manifest.operation, "shard");
    assert_eq!(manifest.tokenizer.sha256, fixture.tokenizer.sha256);
    assert_eq!(manifest.tokenizer.bytes, fixture.tokenizer.bytes);
    assert_eq!(manifest.tokenizer.vocab_size, fixture.tokenizer.vocab_size);
    assert_eq!(
        manifest.tokenizer.special_tokens,
        fixture.tokenizer.special_tokens
    );
    assert_eq!(
        manifest.tokenizer.eos_token_id,
        fixture.tokenizer.eos_token_id
    );
    assert_eq!(manifest.encoding, fixture.encoding);
    assert_eq!(
        manifest.splits.train.source.bytes,
        fixture.splits.train.source.bytes
    );
    assert_eq!(
        manifest.splits.train.source.sha256,
        fixture.splits.train.source.sha256
    );
    assert_eq!(
        manifest.splits.train.source.records,
        fixture.splits.train.source.records
    );
    assert_eq!(
        manifest.splits.validation.source.bytes,
        fixture.splits.validation.source.bytes
    );
    assert_eq!(
        manifest.splits.validation.source.sha256,
        fixture.splits.validation.source.sha256
    );
    assert_eq!(
        manifest.splits.validation.source.records,
        fixture.splits.validation.source.records
    );
    assert_eq!(manifest.splits.train.token_count, 612);
    assert_eq!(manifest.splits.train.unknown_token_count, 0);
    assert_eq!(manifest.splits.train.shards, fixture.splits.train.shards);
    assert_eq!(manifest.splits.validation.token_count, 184);
    assert_eq!(manifest.splits.validation.unknown_token_count, 0);
    assert_eq!(
        manifest.splits.validation.shards,
        fixture.splits.validation.shards
    );
    for entry in manifest
        .splits
        .train
        .shards
        .iter()
        .chain(&manifest.splits.validation.shards)
    {
        assert_eq!(
            fs::read(output.join(&entry.file)).expect("written shard"),
            fs::read(fixture_dir().join(&entry.file)).expect("fixture shard"),
        );
    }
    let reopened = ShardSet::open(&output).expect("reopen written shards");
    assert_eq!(
        reopened.train().window(0, 36, 8).expect("window"),
        ShardSet::open(&fixture_dir())
            .expect("open fixture")
            .train()
            .window(0, 36, 8)
            .expect("fixture window")
    );

    let bos_output = temp.path().join("processed-bos");
    let bos_manifest = write_shards(
        &tokenizer,
        &train_source,
        &validation_source,
        &bos_output,
        &ShardOptions {
            shard_target_tokens: 64,
            insert_bos: true,
            force: false,
        },
    )
    .expect("write BOS shards");
    assert!(bos_manifest.encoding.bos_inserted);
    assert_eq!(bos_manifest.splits.train.token_count, 612 + 16);
    assert_eq!(bos_manifest.splits.validation.token_count, 184 + 4);
    let bos_set = ShardSet::open(&bos_output).expect("open BOS shards");
    for split in [Split::Train, Split::Validation] {
        let reader = bos_set.split(split);
        let shard_count = reader.shard_count();
        for shard in 0..shard_count {
            let tokens = reader.shard_tokens(shard).expect("tokens");
            let tail = reader
                .read_tokens(shard, tokens - 1, 1)
                .expect("read shard tail");
            assert_eq!(tail, vec![3], "every shard ends at a story boundary");
        }
        let first = reader.read_tokens(0, 0, 1).expect("first token");
        assert_eq!(first, vec![2], "first story starts with BOS");
    }
}

#[test]
fn writer_rejects_existing_outputs_and_preserves_on_error() {
    let tokenizer_dir = tokenizer_fixture_dir();
    let tokenizer = tokenizer_dir.join("tokenizer.json");
    let train_source = tokenizer_dir.join("train.jsonl");
    let validation_source = tokenizer_dir.join("validation.jsonl");
    let temp = tempfile::tempdir().expect("temp output");
    let output = temp.path().join("processed");
    let options = ShardOptions {
        shard_target_tokens: 64,
        insert_bos: false,
        force: false,
    };
    let manifest = write_shards(
        &tokenizer,
        &train_source,
        &validation_source,
        &output,
        &options,
    )
    .expect("first write");
    let before = fs::read(output.join("manifest.json")).expect("manifest bytes");
    let error = write_shards(
        &tokenizer,
        &train_source,
        &validation_source,
        &output,
        &options,
    )
    .expect_err("existing outputs must be rejected");
    assert!(matches!(error, ShardError::OutputExists { .. }));
    assert_eq!(
        fs::read(output.join("manifest.json")).expect("manifest bytes"),
        before
    );
    let forced = write_shards(
        &tokenizer,
        &train_source,
        &validation_source,
        &output,
        &ShardOptions {
            force: true,
            ..options.clone()
        },
    )
    .expect("forced rewrite");
    assert_eq!(
        forced.splits.train.token_count,
        manifest.splits.train.token_count
    );
    assert!(matches!(
        write_shards(
            &tokenizer,
            &train_source,
            &validation_source,
            &output,
            &ShardOptions {
                shard_target_tokens: 0,
                ..options.clone()
            }
        ),
        Err(ShardError::InvalidArgument(_))
    ));

    let empty_train = temp.path().join("empty-train.jsonl");
    fs::write(&empty_train, "").expect("write empty source");
    let empty_output = temp.path().join("empty-output");
    assert!(matches!(
        write_shards(
            &tokenizer,
            &empty_train,
            &validation_source,
            &empty_output,
            &options
        ),
        Err(ShardError::EmptySource { .. })
    ));
    assert!(
        !empty_output.exists()
            || fs::read_dir(&empty_output)
                .expect("read output")
                .next()
                .is_none()
    );

    let malformed_train = temp.path().join("malformed-train.jsonl");
    let valid_line = fs::read_to_string(&train_source).expect("fixture train");
    let first_line = valid_line.lines().next().expect("first story line");
    fs::write(&malformed_train, format!("{first_line}\nnot json\n"))
        .expect("write malformed source");
    let malformed_output = temp.path().join("malformed-output");
    let error = write_shards(
        &tokenizer,
        &malformed_train,
        &validation_source,
        &malformed_output,
        &options,
    )
    .expect_err("malformed source must fail");
    assert!(matches!(error, ShardError::Tokenizer(_)));
    assert!(
        !malformed_output.exists()
            || fs::read_dir(&malformed_output)
                .expect("read output")
                .next()
                .is_none(),
        "temporary shards must be cleaned up after failure"
    );
}

#[test]
fn writer_splits_only_at_story_boundaries_and_handles_oversized_stories() {
    let tokenizer_dir = tokenizer_fixture_dir();
    let tokenizer = tokenizer_dir.join("tokenizer.json");
    let train_source = tokenizer_dir.join("train.jsonl");
    let validation_source = tokenizer_dir.join("validation.jsonl");
    let temp = tempfile::tempdir().expect("temp output");
    let output = temp.path().join("processed-target-one");
    let manifest = write_shards(
        &tokenizer,
        &train_source,
        &validation_source,
        &output,
        &ShardOptions {
            shard_target_tokens: 1,
            insert_bos: false,
            force: false,
        },
    )
    .expect("target of one token still writes one shard per story");
    assert_eq!(manifest.splits.train.shard_count, 16);
    assert_eq!(manifest.splits.validation.shard_count, 4);
    let set = ShardSet::open(&output).expect("open sharded stories");
    let train_reader = set.train();
    let mut concatenated = Vec::new();
    for shard in 0..train_reader.shard_count() {
        let tokens = train_reader
            .read_tokens(shard, 0, train_reader.shard_tokens(shard).expect("size"))
            .expect("read shard");
        assert_eq!(tokens.last().copied(), Some(3));
        concatenated.extend(tokens);
    }
    let fixture = ShardSet::open(&fixture_dir()).expect("open fixture");
    let fixture_train = fixture.train();
    let mut fixture_concatenated = Vec::new();
    for shard in 0..fixture_train.shard_count() {
        fixture_concatenated.extend(
            fixture_train
                .read_tokens(shard, 0, fixture_train.shard_tokens(shard).expect("size"))
                .expect("read fixture shard"),
        );
    }
    assert_eq!(concatenated, fixture_concatenated);
    assert_eq!(concatenated.len(), 612);
    // Every shard boundary falls immediately after an EOS story separator.
    let manifest_entries = &manifest.splits.train.shards;
    assert!(manifest_entries.iter().all(|entry| entry.tokens > 1));
}

#[test]
fn forced_rewrite_removes_stale_generated_shards() {
    let tokenizer_dir = tokenizer_fixture_dir();
    let tokenizer = tokenizer_dir.join("tokenizer.json");
    let train_source = tokenizer_dir.join("train.jsonl");
    let validation_source = tokenizer_dir.join("validation.jsonl");
    let temp = tempfile::tempdir().expect("temp output");
    let output = temp.path().join("processed");
    write_shards(
        &tokenizer,
        &train_source,
        &validation_source,
        &output,
        &ShardOptions {
            shard_target_tokens: 64,
            insert_bos: false,
            force: false,
        },
    )
    .expect("fine-grained shards");
    assert!(output.join("train-0014.bin").exists());
    assert!(output.join("validation-0003.bin").exists());
    let unrelated = output.join("notes.txt");
    fs::write(&unrelated, b"keep me").expect("write unrelated file");

    let manifest = write_shards(
        &tokenizer,
        &train_source,
        &validation_source,
        &output,
        &ShardOptions {
            shard_target_tokens: 10_000,
            insert_bos: false,
            force: true,
        },
    )
    .expect("forced coarse rewrite");
    assert_eq!(manifest.splits.train.shard_count, 1);
    assert_eq!(manifest.splits.validation.shard_count, 1);
    for index in 1..=14 {
        assert!(
            !output.join(format!("train-{index:04}.bin")).exists(),
            "stale train shard {index} should be removed"
        );
    }
    for index in 1..=3 {
        assert!(
            !output.join(format!("validation-{index:04}.bin")).exists(),
            "stale validation shard {index} should be removed"
        );
    }
    assert!(output.join("train-0000.bin").exists());
    assert!(output.join("validation-0000.bin").exists());
    assert!(unrelated.exists());
    assert!(ShardSet::open(&output).is_ok());
}

#[test]
fn manifest_validation_rejects_contract_violations() {
    fn assert_invalid(edit: impl FnOnce(&mut Value)) {
        let (_temp, directory) = copy_fixture();
        edit_manifest(&directory, edit);
        let error = ShardManifest::from_file(&directory.join("manifest.json"))
            .expect_err("corrupt manifest must fail validation");
        assert!(
            matches!(error, ShardError::InvalidManifest { .. }),
            "unexpected error: {error}"
        );
    }

    assert_invalid(|v| v["format_version"] = json!(2));
    assert_invalid(|v| v["operation"] = json!("verify"));
    assert_invalid(|v| v["tool"] = json!(""));
    assert_invalid(|v| v["encoding"]["dtype"] = json!("uint32"));
    assert_invalid(|v| v["encoding"]["byte_order"] = json!("big"));
    assert_invalid(|v| v["encoding"]["bytes_per_token"] = json!(4));
    assert_invalid(|v| v["encoding"]["story_separator"] = json!("<bos>"));
    assert_invalid(|v| v["encoding"]["story_separator_id"] = json!(2));
    assert_invalid(|v| v["encoding"]["cross_story_attention"] = json!(false));
    assert_invalid(|v| v["encoding"]["shard_boundary"] = json!("token"));
    assert_invalid(|v| v["encoding"]["shard_target_tokens"] = json!(0));
    assert_invalid(|v| v["encoding"]["windows_within_shard"] = json!(false));
    assert_invalid(|v| {
        v["tokenizer"]["special_tokens"]
            .as_object_mut()
            .unwrap()
            .remove("<bos>");
    });
    assert_invalid(|v| v["tokenizer"]["eos_token_id"] = json!(2));
    assert_invalid(|v| v["tokenizer"]["vocab_size"] = json!(65537));
    assert_invalid(|v| {
        v["tokenizer"]["special_tokens"]["<bos>"] = json!(3);
    });
    assert_invalid(|v| v["tokenizer"]["sha256"] = json!("A".repeat(64)));
    assert_invalid(|v| v["tokenizer"]["bytes"] = json!(0));
    assert_invalid(|v| v["splits"]["train"]["shard_count"] = json!(14));
    assert_invalid(|v| v["splits"]["train"]["token_count"] = json!(611));
    assert_invalid(|v| v["splits"]["train"]["source"]["records"] = json!(0));
    assert_invalid(|v| v["splits"]["train"]["source"]["bytes"] = json!(0));
    assert_invalid(|v| v["splits"]["train"]["shards"][0]["index"] = json!(1));
    assert_invalid(|v| v["splits"]["train"]["shards"][0]["bytes"] = json!(44));
    assert_invalid(|v| v["splits"]["train"]["shards"][0]["tokens"] = json!(0));
    assert_invalid(|v| v["splits"]["train"]["shards"][0]["file"] = json!("../train-0000.bin"));
    assert_invalid(|v| v["splits"]["train"]["shards"][0]["sha256"] = json!("bad"));
    assert_invalid(|v| {
        v["splits"]["validation"]["shards"][0]["file"] =
            v["splits"]["train"]["shards"][0]["file"].clone();
    });
    assert_invalid(|v| v["unexpected"] = json!(true));
    assert_invalid(|v| {
        v["encoding"].as_object_mut().unwrap().remove("dtype");
    });
}

#[test]
fn reader_rejects_malformed_shard_files() {
    let (_temp, directory) = copy_fixture();
    let shard_path = directory.join("train-0000.bin");
    let original = fs::read(&shard_path).expect("read original shard");
    fs::write(&shard_path, &original[..original.len() - 2]).expect("truncate shard");
    let error = ShardSet::open(&directory).expect_err("truncated shard must fail");
    assert!(matches!(error, ShardError::InvalidShard { .. }), "{error}");
    fs::write(&shard_path, &original).expect("restore shard");

    let mut modified = original.clone();
    modified[0] ^= 0x01;
    fs::write(&shard_path, &modified).expect("modify shard byte");
    let error = ShardSet::open(&directory).expect_err("checksum mismatch must fail");
    assert!(
        matches!(error, ShardError::ChecksumMismatch { .. }),
        "{error}"
    );
    assert!(matches!(
        verify_processed_directory(&directory, true),
        Err(ShardError::ChecksumMismatch { .. })
    ));
    assert!(verify_processed_directory(&directory, false).is_ok());
    let unverified = ShardSet::open_with_options(
        &directory,
        OpenOptions {
            verify_integrity: false,
        },
    )
    .expect("skip integrity verification");
    assert_eq!(
        unverified.train().read_tokens(0, 0, 1).expect("read"),
        vec![305]
    );
    drop(unverified);
    fs::write(&shard_path, &original).expect("restore shard");

    fs::remove_file(&shard_path).expect("remove shard");
    assert!(matches!(
        ShardSet::open(&directory),
        Err(ShardError::Io { .. })
    ));
    fs::write(&shard_path, &original).expect("restore shard");

    let mut bad_tokens = original.clone();
    bad_tokens[0..2].copy_from_slice(&u16::MAX.to_le_bytes());
    fs::write(&shard_path, &bad_tokens).expect("write invalid token");
    update_manifest_shard_sha256(&directory, "train", 0);
    let error = ShardSet::open(&directory).expect_err("out-of-range token must fail");
    match error {
        ShardError::InvalidTokenId {
            position,
            id,
            vocab_size,
            ..
        } => {
            assert_eq!(position, 0);
            assert_eq!(id, 65_535);
            assert_eq!(vocab_size, 320);
        }
        other => panic!("unexpected error: {other}"),
    }
    assert!(matches!(
        verify_processed_directory(&directory, true),
        Err(ShardError::InvalidTokenId { .. })
    ));
    fs::write(&shard_path, &original).expect("restore shard");

    let invalid_manifest = directory.join("manifest.json");
    fs::write(&invalid_manifest, b"{not json").expect("write invalid manifest");
    assert!(matches!(
        ShardSet::open(&directory),
        Err(ShardError::InvalidManifest { .. })
    ));
}
