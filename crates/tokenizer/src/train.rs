//! Streaming byte-level BPE training from a normalized training-split JSONL file.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;
use sha2::{Digest, Sha256};
use tokenizers::AddedToken;
use tokenizers::models::bpe::{BPE, BpeTrainerBuilder};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::{
    DecoderWrapper, NormalizerWrapper, PostProcessorWrapper, PreTokenizerWrapper, Tokenizer,
    TokenizerBuilder, TokenizerImpl,
};

use crate::error::TokenizerError;
use crate::jsonl::parse_story_line;
use crate::metadata::{
    ByteAlphabetMetadata, ModelMetadata, SPECIAL_TOKENS, TOKENIZER_METADATA_FORMAT_VERSION,
    TOKENIZERS_LIBRARY_VERSION, TokenizerArtifactMetadata, TokenizerMetadata,
    TrainingCorpusMetadata, sha256_hex,
};
use crate::tokenizer::LoadedTokenizer;

/// Minimum legal vocabulary size: 4 special tokens plus the 256-symbol byte alphabet.
pub const MINIMUM_VOCAB_SIZE: usize = 260;

const BYTE_LEVEL_ADD_PREFIX_SPACE: bool = false;
const BYTE_LEVEL_TRIM_OFFSETS: bool = true;
const BYTE_LEVEL_USE_REGEX: bool = true;

/// Options for [`train_from_jsonl`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrainOptions {
    /// Requested maximum vocabulary size including special tokens.
    pub vocab_size: usize,
    /// Minimum pair frequency required for a BPE merge.
    pub min_frequency: u64,
    /// Replace existing output artifacts when true.
    pub force: bool,
    /// Show Hugging Face trainer progress output.
    pub show_progress: bool,
}

impl Default for TrainOptions {
    fn default() -> Self {
        Self {
            vocab_size: crate::metadata::DEFAULT_VOCAB_SIZE,
            min_frequency: crate::metadata::DEFAULT_MIN_FREQUENCY,
            force: false,
            show_progress: false,
        }
    }
}

struct StreamState {
    hasher: Sha256,
    source_bytes: u64,
    records: u64,
    story_bytes: u64,
    error: Option<TokenizerError>,
}

struct JsonlStoryIter {
    path: PathBuf,
    reader: BufReader<File>,
    buffer: Vec<u8>,
    line_number: u64,
    state: Arc<Mutex<StreamState>>,
}

impl Iterator for JsonlStoryIter {
    type Item = String;

    fn next(&mut self) -> Option<Self::Item> {
        self.buffer.clear();
        let read = match self.reader.read_until(b'\n', &mut self.buffer) {
            Ok(0) => return None,
            Ok(n) => n,
            Err(error) => {
                {
                    let mut state = match self.state.lock() {
                        Ok(state) => state,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    state.error = Some(TokenizerError::Io {
                        path: self.path.clone(),
                        source: error,
                    });
                }
                return None;
            }
        };
        self.line_number += 1;
        let mut state = match self.state.lock() {
            Ok(state) => state,
            Err(poisoned) => poisoned.into_inner(),
        };
        if state.error.is_some() {
            return None;
        }
        state.source_bytes += read as u64;
        state.hasher.update(&self.buffer);
        match parse_story_line(&self.path, self.line_number, &self.buffer) {
            Ok(story) => {
                state.records += 1;
                state.story_bytes += story.len() as u64;
                drop(state);
                Some(story)
            }
            Err(error) => {
                state.error = Some(error);
                None
            }
        }
    }
}

/// Train a byte-level BPE tokenizer from a normalized training-split JSONL file.
///
/// The source is read once, streaming. Each line must be `{"story": "..."}` with
/// a non-empty story (the Phase 1 normalized format). Outputs `tokenizer.json`
/// and `metadata.json` are written atomically into `output_dir`.
pub fn train_from_jsonl(
    source: &Path,
    output_dir: &Path,
    options: &TrainOptions,
) -> Result<TokenizerMetadata, TokenizerError> {
    validate_options(options)?;
    let source_metadata = fs::metadata(source).map_err(|error| TokenizerError::Io {
        path: source.to_path_buf(),
        source: error,
    })?;
    if !source_metadata.is_file() {
        return Err(TokenizerError::InvalidArgument(format!(
            "training source must be a regular JSONL file: {}",
            source.display()
        )));
    }

    fs::create_dir_all(output_dir).map_err(|error| TokenizerError::Io {
        path: output_dir.to_path_buf(),
        source: error,
    })?;
    let final_tokenizer = output_dir.join("tokenizer.json");
    let final_metadata = output_dir.join("metadata.json");
    if !options.force {
        for path in [&final_tokenizer, &final_metadata] {
            if path.exists() {
                return Err(TokenizerError::OutputExists { path: path.clone() });
            }
        }
    }

    let model = BPE::builder()
        .unk_token("<unk>".to_string())
        .byte_fallback(false)
        .build()
        .map_err(|error| TokenizerError::Library {
            context: "building empty BPE model".to_string(),
            message: error.to_string(),
        })?;
    let byte_level = ByteLevel::new(
        BYTE_LEVEL_ADD_PREFIX_SPACE,
        BYTE_LEVEL_TRIM_OFFSETS,
        BYTE_LEVEL_USE_REGEX,
    );
    let mut tokenizer_impl: TokenizerImpl<
        BPE,
        NormalizerWrapper,
        PreTokenizerWrapper,
        PostProcessorWrapper,
        DecoderWrapper,
    > = TokenizerBuilder::<
        BPE,
        NormalizerWrapper,
        PreTokenizerWrapper,
        PostProcessorWrapper,
        DecoderWrapper,
    >::new()
    .with_model(model)
    .with_normalizer(None::<NormalizerWrapper>)
    .with_pre_tokenizer(Some(PreTokenizerWrapper::from(byte_level)))
    .with_post_processor(None::<PostProcessorWrapper>)
    .with_decoder(Some(DecoderWrapper::from(byte_level)))
    .build()
    .map_err(|error| TokenizerError::Library {
        context: "building tokenizer pipeline".to_string(),
        message: error.to_string(),
    })?;

    let alphabet: HashSet<char> = ByteLevel::alphabet().into_iter().collect();
    let special_tokens: Vec<AddedToken> = SPECIAL_TOKENS
        .iter()
        .map(|token| AddedToken::from(*token, true))
        .collect();
    let mut trainer = BpeTrainerBuilder::new()
        .vocab_size(options.vocab_size)
        .min_frequency(options.min_frequency)
        .show_progress(options.show_progress)
        .special_tokens(special_tokens)
        .initial_alphabet(alphabet)
        .build();

    let reader = File::open(source).map_err(|error| TokenizerError::Io {
        path: source.to_path_buf(),
        source: error,
    })?;
    let state = Arc::new(Mutex::new(StreamState {
        hasher: Sha256::new(),
        source_bytes: 0,
        records: 0,
        story_bytes: 0,
        error: None,
    }));
    let iterator = JsonlStoryIter {
        path: source.to_path_buf(),
        reader: BufReader::new(reader),
        buffer: Vec::new(),
        line_number: 0,
        state: Arc::clone(&state),
    };

    tokenizer_impl
        .train(&mut trainer, iterator)
        .map_err(|error| TokenizerError::Library {
            context: format!("training tokenizer from {}", source.display()),
            message: error.to_string(),
        })?;
    let tokenizer: Tokenizer = tokenizer_impl.into();

    let state = Arc::try_unwrap(state)
        .map_err(|_| {
            TokenizerError::InvalidArgument("training input iterator still referenced".to_string())
        })?
        .into_inner()
        .map_err(|_| {
            TokenizerError::InvalidArgument("training input state lock was poisoned".to_string())
        })?;
    if let Some(error) = state.error {
        return Err(error);
    }
    if state.records == 0 {
        return Err(TokenizerError::EmptyCorpus {
            path: source.to_path_buf(),
        });
    }
    let source_sha256 = hex::encode(state.hasher.clone().finalize());

    let tokenizer_value =
        serde_json::to_value(&tokenizer).map_err(|error| TokenizerError::Json {
            context: "serializing trained tokenizer".to_string(),
            message: error.to_string(),
        })?;
    let schema_version = tokenizer_value
        .get("version")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_string();
    let canonical = canonicalize_json(tokenizer_value);
    let mut tokenizer_bytes =
        serde_json::to_vec_pretty(&canonical).map_err(|error| TokenizerError::Json {
            context: "encoding canonical tokenizer JSON".to_string(),
            message: error.to_string(),
        })?;
    tokenizer_bytes.push(b'\n');

    let unique = format!(
        "{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0)
    );
    let temp_tokenizer = output_dir.join(format!(".tokenizer.json.tmp-{unique}"));
    let temp_metadata = output_dir.join(format!(".metadata.json.tmp-{unique}"));

    let result = write_and_verify_artifacts(
        &temp_tokenizer,
        &temp_metadata,
        &tokenizer_bytes,
        source,
        &state,
        &source_sha256,
        &schema_version,
        options,
    )
    .and_then(|metadata| {
        publish(
            &temp_tokenizer,
            &final_tokenizer,
            &temp_metadata,
            &final_metadata,
        )?;
        Ok(metadata)
    });
    if result.is_err() {
        let _ = fs::remove_file(&temp_tokenizer);
        let _ = fs::remove_file(&temp_metadata);
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn write_and_verify_artifacts(
    temp_tokenizer: &Path,
    temp_metadata: &Path,
    tokenizer_bytes: &[u8],
    source: &Path,
    state: &StreamState,
    source_sha256: &str,
    schema_version: &str,
    options: &TrainOptions,
) -> Result<TokenizerMetadata, TokenizerError> {
    write_bytes(temp_tokenizer, tokenizer_bytes)?;

    let reloaded = LoadedTokenizer::from_file(temp_tokenizer)?;
    let actual_vocab_size = reloaded.vocab_size();
    if actual_vocab_size > options.vocab_size {
        return Err(TokenizerError::InvalidTokenizer {
            path: temp_tokenizer.to_path_buf(),
            message: format!(
                "actual vocabulary size {actual_vocab_size} exceeds configured target {}",
                options.vocab_size
            ),
        });
    }
    let special_tokens: BTreeMap<String, u32> = reloaded.special_tokens().clone();
    for token in SPECIAL_TOKENS {
        if !special_tokens.contains_key(token) {
            return Err(TokenizerError::InvalidTokenizer {
                path: temp_tokenizer.to_path_buf(),
                message: format!("missing special token {token} after reload"),
            });
        }
    }

    let alphabet = ByteLevel::alphabet();
    let mut missing_byte_tokens = Vec::new();
    for character in &alphabet {
        let token = character.to_string();
        if reloaded.token_to_id(&token).is_none() {
            missing_byte_tokens.push(token);
        }
    }
    if !missing_byte_tokens.is_empty() {
        return Err(TokenizerError::InvalidTokenizer {
            path: temp_tokenizer.to_path_buf(),
            message: format!(
                "full byte alphabet is incomplete; missing {} symbol(s)",
                missing_byte_tokens.len()
            ),
        });
    }

    let metadata = TokenizerMetadata {
        format_version: TOKENIZER_METADATA_FORMAT_VERSION,
        tool: "orvaxis-tiny-tokenize".to_string(),
        operation: "train".to_string(),
        tokenizer: TokenizerArtifactMetadata {
            file: "tokenizer.json".to_string(),
            schema_version: schema_version.to_string(),
            bytes: tokenizer_bytes.len() as u64,
            sha256: sha256_hex(tokenizer_bytes),
        },
        model: ModelMetadata {
            algorithm: "BPE".to_string(),
            pretokenizer: "ByteLevel".to_string(),
            normalizer: "none".to_string(),
            decoder: "ByteLevel".to_string(),
            post_processor: "none".to_string(),
            add_prefix_space: BYTE_LEVEL_ADD_PREFIX_SPACE,
            trim_offsets: BYTE_LEVEL_TRIM_OFFSETS,
            use_regex: BYTE_LEVEL_USE_REGEX,
            byte_fallback: false,
            unk_token: "<unk>".to_string(),
            vocab_size_target: options.vocab_size,
            vocab_size_actual: actual_vocab_size,
            min_frequency: options.min_frequency,
            tokenizers_version: TOKENIZERS_LIBRARY_VERSION.to_string(),
        },
        special_tokens,
        vocabulary: reloaded.vocabulary(),
        byte_alphabet: ByteAlphabetMetadata {
            size: alphabet.len(),
            all_single_byte_tokens_present: true,
        },
        training: TrainingCorpusMetadata {
            source: source.to_string_lossy().to_string(),
            source_sha256: source_sha256.to_string(),
            source_bytes: state.source_bytes,
            records: state.records,
            story_bytes: state.story_bytes,
            split_policy: "fitted only on the supplied normalized training-split JSONL; validation data is never read".to_string(),
        },
    };
    let mut metadata_bytes =
        serde_json::to_vec_pretty(&metadata).map_err(|error| TokenizerError::Json {
            context: "serializing tokenizer metadata".to_string(),
            message: error.to_string(),
        })?;
    metadata_bytes.push(b'\n');
    write_bytes(temp_metadata, &metadata_bytes)?;
    Ok(metadata)
}

fn validate_options(options: &TrainOptions) -> Result<(), TokenizerError> {
    if options.vocab_size < MINIMUM_VOCAB_SIZE {
        return Err(TokenizerError::InvalidArgument(format!(
            "vocab_size must be at least {MINIMUM_VOCAB_SIZE} (4 special tokens + 256 byte symbols)"
        )));
    }
    if options.min_frequency == 0 {
        return Err(TokenizerError::InvalidArgument(
            "min_frequency must be at least 1".to_string(),
        ));
    }
    Ok(())
}

fn write_bytes(path: &Path, bytes: &[u8]) -> Result<(), TokenizerError> {
    let mut file = File::create(path).map_err(|error| TokenizerError::Output {
        path: path.to_path_buf(),
        source: error,
    })?;
    file.write_all(bytes)
        .map_err(|error| TokenizerError::Output {
            path: path.to_path_buf(),
            source: error,
        })?;
    file.sync_all().map_err(|error| TokenizerError::Output {
        path: path.to_path_buf(),
        source: error,
    })?;
    Ok(())
}

fn publish(
    temp_tokenizer: &Path,
    final_tokenizer: &Path,
    temp_metadata: &Path,
    final_metadata: &Path,
) -> Result<(), TokenizerError> {
    fs::rename(temp_tokenizer, final_tokenizer).map_err(|error| TokenizerError::Output {
        path: final_tokenizer.to_path_buf(),
        source: error,
    })?;
    if let Err(error) = fs::rename(temp_metadata, final_metadata) {
        let _ = fs::remove_file(final_tokenizer);
        return Err(TokenizerError::Output {
            path: final_metadata.to_path_buf(),
            source: error,
        });
    }
    Ok(())
}

fn canonicalize_json(value: Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut entries: Vec<(String, Value)> = map.into_iter().collect();
            entries.sort_by(|left, right| left.0.cmp(&right.0));
            let mut sorted = serde_json::Map::new();
            for (key, child) in entries {
                sorted.insert(key, canonicalize_json(child));
            }
            Value::Object(sorted)
        }
        Value::Array(items) => Value::Array(items.into_iter().map(canonicalize_json).collect()),
        other => other,
    }
}
