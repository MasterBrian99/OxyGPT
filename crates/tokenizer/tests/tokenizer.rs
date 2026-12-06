use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use oxygpt_tokenizer::{
    EncodeOptions, LoadedTokenizer, MeasureOptions, TokenizerError, TokenizerMetadata,
    TrainOptions, measure_source, sha256_file, train_from_jsonl,
};
use serde::Deserialize;
use serde_json::Value;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tokenizer_mini")
}

#[derive(Debug, Deserialize)]
struct ParityFixture {
    format_version: u32,
    tokenizer_file: String,
    tokenizer_sha256: String,
    special_tokens: BTreeMap<String, u32>,
    cases: Vec<ParityCase>,
}

#[derive(Debug, Deserialize)]
struct ParityCase {
    name: String,
    text: String,
    add_bos: bool,
    add_eos: bool,
    ids: Vec<u32>,
    tokens: Vec<String>,
    decoded: String,
    decoded_skipping_specials: String,
}

fn fixture_options() -> TrainOptions {
    TrainOptions {
        vocab_size: 320,
        min_frequency: 2,
        force: false,
        show_progress: false,
    }
}

fn write_file(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, content).unwrap();
}

#[test]
fn fixture_metadata_and_reloaded_tokenizer_match() {
    let dir = fixture_dir();
    let metadata: TokenizerMetadata =
        serde_json::from_slice(&fs::read(dir.join("metadata.json")).unwrap()).unwrap();
    let tokenizer_path = dir.join("tokenizer.json");
    let loaded = LoadedTokenizer::from_file(&tokenizer_path).unwrap();

    assert_eq!(metadata.format_version, 1);
    assert_eq!(metadata.operation, "train");
    assert_eq!(metadata.tokenizer.file, "tokenizer.json");
    assert_eq!(metadata.tokenizer.schema_version, "1.0");
    assert_eq!(
        metadata.tokenizer.sha256,
        sha256_file(&tokenizer_path).unwrap()
    );
    assert_eq!(
        metadata.tokenizer.bytes,
        fs::metadata(&tokenizer_path).unwrap().len()
    );
    assert_eq!(metadata.model.algorithm, "BPE");
    assert_eq!(metadata.model.pretokenizer, "ByteLevel");
    assert_eq!(metadata.model.normalizer, "none");
    assert_eq!(metadata.model.decoder, "ByteLevel");
    assert_eq!(metadata.model.post_processor, "none");
    assert!(!metadata.model.add_prefix_space);
    assert!(metadata.model.trim_offsets);
    assert!(metadata.model.use_regex);
    assert!(!metadata.model.byte_fallback);
    assert_eq!(metadata.model.unk_token, "<unk>");
    assert_eq!(metadata.model.vocab_size_target, 320);
    assert_eq!(metadata.model.vocab_size_actual, 320);
    assert_eq!(metadata.model.min_frequency, 2);
    assert_eq!(metadata.model.tokenizers_version, "0.22.2");
    assert_eq!(metadata.byte_alphabet.size, 256);
    assert!(metadata.byte_alphabet.all_single_byte_tokens_present);
    assert_eq!(metadata.training.records, 16);
    assert_eq!(metadata.training.story_bytes, 1120);
    assert_eq!(
        metadata.training.source_sha256,
        sha256_file(&dir.join("train.jsonl")).unwrap()
    );
    assert_ne!(
        metadata.training.source_sha256,
        sha256_file(&dir.join("validation.jsonl")).unwrap()
    );
    assert!(metadata.training.split_policy.contains("training-split"));

    assert_eq!(loaded.vocab_size(), metadata.model.vocab_size_actual);
    assert_eq!(loaded.special_tokens(), &metadata.special_tokens);
    assert_eq!(loaded.vocabulary(), metadata.vocabulary);
    assert_eq!(metadata.vocabulary.len(), 320);
    assert_eq!(metadata.vocabulary.get("<eos>"), Some(&3));
    assert_eq!(
        loaded.special_tokens(),
        &BTreeMap::from([
            ("<pad>".to_string(), 0),
            ("<unk>".to_string(), 1),
            ("<bos>".to_string(), 2),
            ("<eos>".to_string(), 3),
        ])
    );
    assert_eq!(loaded.unk_token_id(), 1);
}

#[test]
fn training_is_deterministic_and_reproduces_committed_fixture() {
    let fixture = fixture_dir();
    let source = fixture.join("train.jsonl");
    let committed_tokenizer = fs::read(fixture.join("tokenizer.json")).unwrap();
    let temp = tempfile::tempdir().unwrap();
    let first = temp.path().join("first");
    let second = temp.path().join("second");

    let metadata1 = train_from_jsonl(&source, &first, &fixture_options()).unwrap();
    let metadata2 = train_from_jsonl(&source, &second, &fixture_options()).unwrap();

    let tokenizer1 = fs::read(first.join("tokenizer.json")).unwrap();
    let tokenizer2 = fs::read(second.join("tokenizer.json")).unwrap();
    assert_eq!(tokenizer1, committed_tokenizer);
    assert_eq!(tokenizer1, tokenizer2);
    assert_eq!(metadata1, metadata2);
    assert_eq!(
        fs::read(first.join("metadata.json")).unwrap(),
        fs::read(second.join("metadata.json")).unwrap()
    );
    assert_eq!(
        metadata1.tokenizer.sha256,
        sha256_file(&first.join("tokenizer.json")).unwrap()
    );

    let leftovers: Vec<_> = fs::read_dir(&first)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().to_string())
        .filter(|name| name.starts_with('.'))
        .collect();
    assert!(leftovers.is_empty(), "temp files left: {leftovers:?}");
}

#[test]
fn tokenizer_is_fitted_only_on_the_supplied_training_file() {
    let temp = tempfile::tempdir().unwrap();
    let train = temp.path().join("train.jsonl");
    let validation = temp.path().join("validation.jsonl");
    write_file(&train, "{\"story\":\"aaaa aaaa aaaa aaaa\"}\n");
    write_file(&validation, "{\"story\":\"zzzz zzzz zzzz zzzz\"}\n");
    let output = temp.path().join("tokenizer");

    let options = TrainOptions {
        vocab_size: 270,
        min_frequency: 2,
        force: false,
        show_progress: false,
    };
    let metadata = train_from_jsonl(&train, &output, &options).unwrap();
    let loaded = LoadedTokenizer::from_file(&output.join("tokenizer.json")).unwrap();

    assert_eq!(metadata.training.records, 1);
    assert_eq!(
        metadata.training.story_bytes,
        "aaaa aaaa aaaa aaaa".len() as u64
    );
    assert_eq!(
        metadata.training.source_sha256,
        sha256_file(&train).unwrap()
    );
    assert_ne!(
        metadata.training.source_sha256,
        sha256_file(&validation).unwrap()
    );
    assert!(loaded.token_to_id("aa").is_some());
    assert!(loaded.token_to_id("zz").is_none());
}

#[test]
fn loader_reads_actual_special_token_ids_from_artifact() {
    let dir = fixture_dir();
    let mut value: Value =
        serde_json::from_slice(&fs::read(dir.join("tokenizer.json")).unwrap()).unwrap();
    {
        let vocab = value["model"]["vocab"].as_object_mut().unwrap();
        vocab.insert("<bos>".to_string(), Value::from(3));
        vocab.insert("<eos>".to_string(), Value::from(2));
        let added = value["added_tokens"].as_array_mut().unwrap();
        for token in added {
            let content = token["content"].as_str().unwrap().to_string();
            if content == "<bos>" {
                token["id"] = Value::from(3);
            } else if content == "<eos>" {
                token["id"] = Value::from(2);
            }
        }
    }
    let temp = tempfile::tempdir().unwrap();
    let swapped_path = temp.path().join("swapped-tokenizer.json");
    write_file(
        &swapped_path,
        &serde_json::to_string_pretty(&value).unwrap(),
    );

    let loaded = LoadedTokenizer::from_file(&swapped_path).unwrap();
    assert_eq!(
        loaded.special_tokens(),
        &BTreeMap::from([
            ("<pad>".to_string(), 0),
            ("<unk>".to_string(), 1),
            ("<bos>".to_string(), 3),
            ("<eos>".to_string(), 2),
        ])
    );
    assert_eq!(loaded.unk_token_id(), 1);
    let encoded = loaded
        .encode(
            "hi",
            EncodeOptions {
                add_bos: true,
                add_eos: true,
            },
        )
        .unwrap();
    assert_eq!(encoded.ids.first(), Some(&3));
    assert_eq!(encoded.ids.last(), Some(&2));
    assert_eq!(encoded.tokens.first().map(String::as_str), Some("<bos>"));
    assert_eq!(encoded.tokens.last().map(String::as_str), Some("<eos>"));
    assert_eq!(loaded.decode(&encoded.ids, true).unwrap(), "hi");
}

#[test]
fn missing_special_tokens_and_corrupt_artifacts_are_rejected() {
    let dir = fixture_dir();
    let temp = tempfile::tempdir().unwrap();

    let mut missing_eos: Value =
        serde_json::from_slice(&fs::read(dir.join("tokenizer.json")).unwrap()).unwrap();
    missing_eos["model"]["vocab"]
        .as_object_mut()
        .unwrap()
        .remove("<eos>");
    let added = missing_eos["added_tokens"].as_array_mut().unwrap();
    added.retain(|token| token["content"] != "<eos>");
    let missing_path = temp.path().join("missing-eos.json");
    write_file(
        &missing_path,
        &serde_json::to_string_pretty(&missing_eos).unwrap(),
    );
    match LoadedTokenizer::from_file(&missing_path).unwrap_err() {
        TokenizerError::InvalidTokenizer { message, .. } => {
            assert!(message.contains("<eos>"), "{message}");
        }
        other => panic!("unexpected error: {other}"),
    }

    let corrupt_path = temp.path().join("corrupt.json");
    write_file(&corrupt_path, "{ not valid json");
    match LoadedTokenizer::from_file(&corrupt_path).unwrap_err() {
        TokenizerError::Library { context, .. } => assert!(context.contains("loading tokenizer")),
        other => panic!("unexpected error: {other}"),
    }

    let missing_file = temp.path().join("absent.json");
    assert!(LoadedTokenizer::from_file(&missing_file).is_err());
}

#[test]
fn golden_parity_cases_match() {
    let dir = fixture_dir();
    let fixture_bytes = fs::read(dir.join("parity_cases.json")).unwrap();
    let fixture: ParityFixture = serde_json::from_slice(&fixture_bytes).unwrap();
    assert_eq!(fixture.format_version, 1);
    let tokenizer_path = dir.join(&fixture.tokenizer_file);
    assert_eq!(
        fixture.tokenizer_sha256,
        sha256_file(&tokenizer_path).unwrap()
    );
    let loaded = LoadedTokenizer::from_file(&tokenizer_path).unwrap();
    assert_eq!(fixture.special_tokens, *loaded.special_tokens());

    for case in &fixture.cases {
        let options = EncodeOptions {
            add_bos: case.add_bos,
            add_eos: case.add_eos,
        };
        let encoded = loaded
            .encode(&case.text, options)
            .unwrap_or_else(|error| panic!("case {} failed to encode: {error}", case.name));
        assert_eq!(encoded.ids, case.ids, "case {}", case.name);
        assert_eq!(encoded.tokens, case.tokens, "case {}", case.name);
        assert_eq!(
            loaded.decode(&encoded.ids, false).unwrap(),
            case.decoded,
            "case {}",
            case.name
        );
        assert_eq!(
            loaded.decode(&encoded.ids, true).unwrap(),
            case.decoded_skipping_specials,
            "case {}",
            case.name
        );
        let plain_ids = loaded.encode_ids(&case.text).unwrap();
        assert_eq!(loaded.decode(&plain_ids, false).unwrap(), case.text);
        assert_eq!(loaded.encode_ids(&case.text).unwrap(), plain_ids);
    }
}

#[test]
fn byte_alphabet_unicode_whitespace_and_round_trips() {
    let dir = fixture_dir();
    let loaded = LoadedTokenizer::from_file(&dir.join("tokenizer.json")).unwrap();
    let alphabet = ByteLevel::alphabet();
    assert_eq!(alphabet.len(), 256);
    for character in &alphabet {
        assert!(
            loaded.token_to_id(&character.to_string()).is_some(),
            "missing byte-alphabet symbol {:?}",
            character
        );
    }

    let cases = [
        "",
        " ",
        "\n\t\r\n",
        "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~",
        "Zoë saw a 🐢 near the pond.\n\tIt smiled.",
        "Café naïve — résumé… 你好 مرحبا",
        "a\0b\u{7f}c\u{b}d",
        "<pad><unk><bos><eos>",
        "before <eos> after",
        &"aaaa".repeat(64),
        &"the ".repeat(100),
    ];
    for text in cases {
        let ids = loaded.encode_ids(text).unwrap();
        assert_eq!(loaded.decode(&ids, false).unwrap(), text);
        assert_eq!(loaded.encode_ids(text).unwrap(), ids);
    }

    let special = loaded.encode_ids("<pad><unk><bos><eos>").unwrap();
    assert_eq!(special, vec![0, 1, 2, 3]);
    assert_eq!(
        loaded.decode(&special, false).unwrap(),
        "<pad><unk><bos><eos>"
    );
    assert_eq!(loaded.decode(&special, true).unwrap(), "");

    let wrapped = loaded
        .encode(
            "hello",
            EncodeOptions {
                add_bos: true,
                add_eos: true,
            },
        )
        .unwrap();
    assert_eq!(wrapped.ids[0], 2);
    assert_eq!(*wrapped.ids.last().unwrap(), 3);
    assert_eq!(wrapped.tokens[0], "<bos>");
    assert_eq!(wrapped.tokens.last().unwrap(), "<eos>");
    assert_eq!(loaded.decode(&wrapped.ids, true).unwrap(), "hello");
}

#[test]
fn invalid_ids_and_options_are_rejected() {
    let dir = fixture_dir();
    let loaded = LoadedTokenizer::from_file(&dir.join("tokenizer.json")).unwrap();
    let error = loaded
        .decode(&[loaded.vocab_size() as u32], false)
        .unwrap_err();
    match error {
        TokenizerError::InvalidTokenId {
            position,
            id,
            vocab_size,
        } => {
            assert_eq!(position, 0);
            assert_eq!(id, 320);
            assert_eq!(vocab_size, 320);
        }
        other => panic!("unexpected error: {other}"),
    }
    let error = loaded.decode(&[0, 1, 999], false).unwrap_err();
    match error {
        TokenizerError::InvalidTokenId { position, id, .. } => {
            assert_eq!(position, 2);
            assert_eq!(id, 999);
        }
        other => panic!("unexpected error: {other}"),
    }
    assert_eq!(loaded.decode(&[], false).unwrap(), "");
    assert!(
        !loaded
            .decode(&[loaded.vocab_size() as u32 - 1], false)
            .unwrap()
            .is_empty()
    );

    let temp = tempfile::tempdir().unwrap();
    let source = dir.join("train.jsonl");
    let mut options = fixture_options();
    options.vocab_size = 259;
    match train_from_jsonl(&source, &temp.path().join("small"), &options).unwrap_err() {
        TokenizerError::InvalidArgument(message) => assert!(message.contains("260")),
        other => panic!("unexpected error: {other}"),
    }
    options = fixture_options();
    options.min_frequency = 0;
    match train_from_jsonl(&source, &temp.path().join("zero"), &options).unwrap_err() {
        TokenizerError::InvalidArgument(message) => assert!(message.contains("min_frequency")),
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn malformed_training_inputs_fail_clearly_and_never_publish() {
    let dir = fixture_dir();
    let source = dir.join("train.jsonl");
    let temp = tempfile::tempdir().unwrap();

    // Existing outputs require --force.
    let output = temp.path().join("existing");
    let metadata = train_from_jsonl(&source, &output, &fixture_options()).unwrap();
    assert_eq!(metadata.training.records, 16);
    match train_from_jsonl(&source, &output, &fixture_options()).unwrap_err() {
        TokenizerError::OutputExists { path } => assert!(path.ends_with("tokenizer.json")),
        other => panic!("unexpected error: {other}"),
    }
    let mut force_options = fixture_options();
    force_options.force = true;
    train_from_jsonl(&source, &output, &force_options).unwrap();

    let cases = [
        ("blank.jsonl", "{\"story\":\"ok\"}\n\n", "empty line"),
        (
            "bad.jsonl",
            "{\"story\":\"ok\"}\nnot json\n",
            "invalid JSON",
        ),
        ("missing.jsonl", "{\"text\":\"no story\"}\n", "story"),
        ("empty-story.jsonl", "{\"story\":\"\"}\n", "empty string"),
        ("unknown.jsonl", "{\"story\":\"ok\",\"extra\":1}\n", "extra"),
    ];
    for (name, content, expected) in cases {
        let bad_source = temp.path().join(name);
        write_file(&bad_source, content);
        let bad_output = temp.path().join(format!("out-{name}"));
        let error = train_from_jsonl(&bad_source, &bad_output, &fixture_options()).unwrap_err();
        let message = error.to_string();
        assert!(message.contains(expected), "{name}: {message}");
        match error {
            TokenizerError::InvalidJsonLine { line, .. }
            | TokenizerError::InvalidRecord { line, .. } => {
                if name == "bad.jsonl" || name == "blank.jsonl" {
                    assert_eq!(line, 2);
                } else {
                    assert_eq!(line, 1);
                }
            }
            other => panic!("unexpected error type for {name}: {other}"),
        }
        assert!(
            !bad_output.join("tokenizer.json").exists(),
            "{name} published output"
        );
        assert!(
            !bad_output.join("metadata.json").exists(),
            "{name} published output"
        );
    }

    let empty = temp.path().join("empty.jsonl");
    write_file(&empty, "");
    match train_from_jsonl(&empty, &temp.path().join("out-empty"), &fixture_options()).unwrap_err()
    {
        TokenizerError::EmptyCorpus { .. } => {}
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn measure_reports_compression_unknown_rate_and_round_trips() {
    let dir = fixture_dir();
    let tokenizer = dir.join("tokenizer.json");
    let validation = dir.join("validation.jsonl");
    let report = measure_source(&tokenizer, &validation, &MeasureOptions::default()).unwrap();

    assert_eq!(report.format_version, 1);
    assert_eq!(report.operation, "measure");
    assert_eq!(report.tokenizer.vocab_size, 320);
    assert_eq!(report.tokenizer.unk_token_id, 1);
    assert_eq!(report.tokenizer.sha256, sha256_file(&tokenizer).unwrap());
    assert_eq!(report.corpus.records, 4);
    assert_eq!(report.corpus.sha256, sha256_file(&validation).unwrap());
    assert_eq!(
        report.corpus.bytes,
        fs::metadata(&validation).unwrap().len()
    );
    assert!(report.metrics.token_count > 0);
    assert_eq!(report.metrics.unknown_tokens, 0);
    assert_eq!(report.metrics.unknown_token_rate, 0.0);
    assert!(report.metrics.round_trip_checked);
    assert_eq!(report.metrics.round_trip_mismatches, 0);
    assert!(report.metrics.round_trip_mismatch_examples.is_empty());
    assert_eq!(
        report.metrics.tokens_per_byte,
        report.metrics.token_count as f64 / report.metrics.story_bytes as f64
    );
    assert_eq!(
        report.metrics.bytes_per_token,
        report.metrics.story_bytes as f64 / report.metrics.token_count as f64
    );
    assert_eq!(
        report.metrics.tokens_per_story,
        report.metrics.token_count as f64 / 4.0
    );
    assert_eq!(report.metrics.story_characters, 244);
    assert!(report.metrics.encoding_seconds >= 0.0);
    assert!(report.metrics.tokens_per_second >= 0.0);

    let no_round_trip = measure_source(
        &tokenizer,
        &validation,
        &MeasureOptions {
            check_round_trip: false,
        },
    )
    .unwrap();
    assert!(!no_round_trip.metrics.round_trip_checked);
    assert_eq!(
        no_round_trip.metrics.token_count,
        report.metrics.token_count
    );

    let bad_source = validation.parent().unwrap().join("does-not-exist.jsonl");
    match measure_source(&tokenizer, &bad_source, &MeasureOptions::default()).unwrap_err() {
        TokenizerError::Io { .. } => {}
        other => panic!("unexpected error: {other}"),
    }

    let temp = tempfile::tempdir().unwrap();
    let malformed = temp.path().join("malformed.jsonl");
    write_file(&malformed, "{}\n");
    assert!(
        measure_source(&tokenizer, &malformed, &MeasureOptions::default())
            .unwrap_err()
            .to_string()
            .contains("story")
    );
}

#[test]
fn metadata_json_contains_required_contract_fields() {
    let dir = fixture_dir();
    let value: Value =
        serde_json::from_slice(&fs::read(dir.join("metadata.json")).unwrap()).unwrap();
    assert_eq!(value["format_version"], 1);
    assert_eq!(value["special_tokens"]["<pad>"], 0);
    assert_eq!(value["special_tokens"]["<unk>"], 1);
    assert_eq!(value["special_tokens"]["<bos>"], 2);
    assert_eq!(value["special_tokens"]["<eos>"], 3);
    assert_eq!(value["byte_alphabet"]["size"], 256);
    assert_eq!(value["model"]["vocab_size_actual"], 320);
    assert_eq!(value["training"]["records"], 16);
}

#[test]
fn token_byte_lengths_match_encoded_utf8_and_special_tokens_are_zero() {
    let dir = fixture_dir();
    let tokenizer = LoadedTokenizer::from_file(&dir.join("tokenizer.json")).unwrap();
    for (name, &id) in tokenizer.special_tokens() {
        assert_eq!(
            tokenizer.token_byte_len(id).unwrap(),
            0,
            "special token {name}"
        );
    }
    assert!(matches!(
        tokenizer.token_byte_len(320),
        Err(TokenizerError::InvalidTokenId {
            id: 320,
            vocab_size: 320,
            ..
        })
    ));

    let mut total_tokens = 0usize;
    let mut total_bytes = 0usize;
    for line in fs::read_to_string(dir.join("validation.jsonl"))
        .unwrap()
        .lines()
        .chain(fs::read_to_string(dir.join("train.jsonl")).unwrap().lines())
    {
        if line.trim().is_empty() {
            continue;
        }
        let record: Value = serde_json::from_str(line).unwrap();
        let story = record["story"].as_str().unwrap();
        let ids = tokenizer.encode_ids(story).unwrap();
        let bytes: usize = ids
            .iter()
            .map(|&id| tokenizer.token_byte_len(id).unwrap())
            .sum();
        assert_eq!(bytes, story.len(), "byte accounting for {story:?}");
        total_tokens += ids.len();
        total_bytes += bytes;
    }
    assert_eq!(total_bytes, 1120 + 246, "fixture train/validation bytes");
    assert!(
        total_tokens < total_bytes,
        "merges should cover multiple bytes"
    );

    let unicode = "Zoë smiled at a 🐢.\n\tSecond line!";
    let encoded = tokenizer.encode_ids(unicode).unwrap();
    let unicode_bytes: usize = encoded
        .iter()
        .map(|&id| tokenizer.token_byte_len(id).unwrap())
        .sum();
    assert_eq!(unicode_bytes, unicode.len());
    for id in 0..tokenizer.vocab_size() {
        let length = tokenizer.token_byte_len(id as u32).unwrap();
        if tokenizer
            .special_tokens()
            .values()
            .any(|&special| special == id as u32)
        {
            assert_eq!(length, 0);
        } else {
            assert!(length >= 1, "empty non-special token id {id}");
        }
    }
}

#[test]
fn incremental_decode_reconstructs_unicode_and_validates_ids() {
    let tokenizer = LoadedTokenizer::from_file(&fixture_dir().join("tokenizer.json")).unwrap();
    let text = "Once upon a time: Zoë smiled 🐢!\nSecond line.";
    let encoded = tokenizer
        .encode(
            text,
            EncodeOptions {
                add_bos: true,
                add_eos: true,
            },
        )
        .unwrap();
    assert_eq!(tokenizer.eos_token_id(), 3);

    let mut stream = tokenizer.decode_stream(false);
    let mut chunks = Vec::new();
    for &id in &encoded.ids {
        if let Some(chunk) = stream.step(id).unwrap() {
            assert!(!chunk.is_empty());
            chunks.push(chunk);
        }
    }
    assert_eq!(
        chunks.concat(),
        tokenizer.decode(&encoded.ids, false).unwrap()
    );
    assert_eq!(
        chunks.concat(),
        format!("<bos>{text}<eos>"),
        "expected incremental chunks including special tokens"
    );
    assert!(chunks.len() > 1, "expected incremental chunks");

    let mut skipping = tokenizer.decode_stream(true);
    let mut skipped_text = String::new();
    for &id in &encoded.ids {
        if let Some(chunk) = skipping.step(id).unwrap() {
            skipped_text.push_str(&chunk);
        }
    }
    assert_eq!(skipped_text, tokenizer.decode(&encoded.ids, true).unwrap());
    assert_eq!(skipped_text, text);

    let error = stream.step(320).unwrap_err();
    assert!(matches!(
        error,
        TokenizerError::InvalidTokenId {
            id: 320,
            vocab_size: 320,
            ..
        }
    ));
}
