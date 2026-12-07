//! Streaming token-shard preparation from normalized story JSONL files.
//!
//! Each story is encoded once with the loaded tokenizer artifact, wrapped with
//! optional BOS and a mandatory EOS separator, and written as little-endian
//! `u16` token IDs. Shards are split only between complete stories at the
//! configured target token count. Outputs are staged under temporary names and
//! published with the manifest written last.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use oxygpt_tokenizer::{LoadedTokenizer, jsonl::parse_story_line};
use sha2::{Digest, Sha256};

use crate::error::ShardError;
use crate::manifest::{
    EncodingDescriptor, SHARD_BOUNDARY_POLICY, SHARD_MANIFEST_FILE, SHARD_MANIFEST_FORMAT_VERSION,
    ShardEntry, ShardManifest, SourceIdentity, SplitManifest, Splits, TOKEN_BYTE_ORDER,
    TOKEN_BYTES_PER_ID, TOKEN_DTYPE, TokenizerIdentity,
};

/// Default target maximum tokens per shard.
pub const DEFAULT_SHARD_TARGET_TOKENS: u64 = 50_000_000;

/// Options for [`write_shards`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardOptions {
    /// Start a new shard before a complete story would push the shard past this target.
    pub shard_target_tokens: u64,
    /// Insert the artifact's `<bos>` token before every encoded story.
    pub insert_bos: bool,
    /// Replace existing shard/manifest outputs when true.
    pub force: bool,
}

impl Default for ShardOptions {
    fn default() -> Self {
        Self {
            shard_target_tokens: DEFAULT_SHARD_TARGET_TOKENS,
            insert_bos: false,
            force: false,
        }
    }
}

struct TempFiles {
    paths: Vec<PathBuf>,
}

impl TempFiles {
    fn new() -> Self {
        Self { paths: Vec::new() }
    }

    fn track(&mut self, path: PathBuf) {
        self.paths.push(path);
    }

    fn disarm(&mut self) {
        self.paths.clear();
    }
}

impl Drop for TempFiles {
    fn drop(&mut self) {
        for path in &self.paths {
            let _ = fs::remove_file(path);
        }
    }
}

struct ActiveShard {
    index: usize,
    file: String,
    temp_path: PathBuf,
    writer: BufWriter<File>,
    hasher: Sha256,
    tokens: u64,
    bytes: u64,
}

struct FinishedShard {
    entry: ShardEntry,
    temp_path: PathBuf,
    final_path: PathBuf,
}

/// Encode train and validation normalized JSONL sources into binary shards.
pub fn write_shards(
    tokenizer_path: &Path,
    train_source: &Path,
    validation_source: &Path,
    output_dir: &Path,
    options: &ShardOptions,
) -> Result<ShardManifest, ShardError> {
    if options.shard_target_tokens == 0 {
        return Err(ShardError::InvalidArgument(
            "shard_target_tokens must be positive".to_string(),
        ));
    }
    let tokenizer_bytes = fs::read(tokenizer_path).map_err(|source| ShardError::Io {
        path: tokenizer_path.to_path_buf(),
        source,
    })?;
    let loaded = LoadedTokenizer::from_file(tokenizer_path)?;
    let vocab_size = loaded.vocab_size();
    if vocab_size == 0 || vocab_size > 65_536 {
        return Err(ShardError::InvalidArgument(format!(
            "tokenizer vocabulary size {vocab_size} is outside uint16 storage range 1..=65536"
        )));
    }
    let special_tokens = loaded.special_tokens().clone();
    let eos_token_id = *special_tokens
        .get("<eos>")
        .ok_or_else(|| ShardError::InvalidArgument("tokenizer artifact lacks <eos>".to_string()))?;
    let bos_token_id = special_tokens
        .get("<bos>")
        .copied()
        .ok_or_else(|| ShardError::InvalidArgument("tokenizer artifact lacks <bos>".to_string()))?;
    let unk_token_id = loaded.unk_token_id();

    fs::create_dir_all(output_dir).map_err(|source| ShardError::Io {
        path: output_dir.to_path_buf(),
        source,
    })?;
    if !output_dir.is_dir() {
        return Err(ShardError::InvalidArgument(format!(
            "output path is not a directory: {}",
            output_dir.display()
        )));
    }
    if !options.force {
        check_existing_outputs(output_dir)?;
    }

    let unique = format!(
        "{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0)
    );
    let mut temps = TempFiles::new();
    let mut pending_shards: Vec<(PathBuf, PathBuf)> = Vec::new();

    let (train_split, train_pending) = encode_split(
        "train",
        &loaded,
        train_source,
        output_dir,
        options,
        &unique,
        vocab_size,
        bos_token_id,
        eos_token_id,
        unk_token_id,
        &mut temps,
    )?;
    pending_shards.extend(train_pending);

    let (validation_split, validation_pending) = encode_split(
        "validation",
        &loaded,
        validation_source,
        output_dir,
        options,
        &unique,
        vocab_size,
        bos_token_id,
        eos_token_id,
        unk_token_id,
        &mut temps,
    )?;
    pending_shards.extend(validation_pending);

    let manifest = ShardManifest {
        format_version: SHARD_MANIFEST_FORMAT_VERSION,
        tool: "orvaxis-tiny-data".to_string(),
        operation: "shard".to_string(),
        tokenizer: TokenizerIdentity {
            path: tokenizer_path.to_string_lossy().to_string(),
            bytes: tokenizer_bytes.len() as u64,
            sha256: hex::encode(Sha256::digest(&tokenizer_bytes)),
            vocab_size,
            special_tokens,
            eos_token_id,
        },
        encoding: EncodingDescriptor {
            dtype: TOKEN_DTYPE.to_string(),
            byte_order: TOKEN_BYTE_ORDER.to_string(),
            bytes_per_token: TOKEN_BYTES_PER_ID as u32,
            story_separator: "<eos>".to_string(),
            story_separator_id: eos_token_id,
            bos_inserted: options.insert_bos,
            cross_story_attention: true,
            shard_boundary: SHARD_BOUNDARY_POLICY.to_string(),
            shard_target_tokens: options.shard_target_tokens,
            windows_within_shard: true,
        },
        splits: Splits {
            train: train_split,
            validation: validation_split,
        },
    };
    manifest.validate(Path::new(SHARD_MANIFEST_FILE))?;

    let manifest_bytes = manifest.to_json_bytes()?;
    let final_manifest = output_dir.join(SHARD_MANIFEST_FILE);
    let temp_manifest = output_dir.join(format!(".{SHARD_MANIFEST_FILE}.tmp-{unique}"));
    temps.track(temp_manifest.clone());
    write_file_synced(&temp_manifest, &manifest_bytes)?;

    for (temp_path, final_path) in pending_shards {
        fs::rename(&temp_path, &final_path).map_err(|source| ShardError::Output {
            path: final_path,
            source,
        })?;
    }
    fs::rename(&temp_manifest, &final_manifest).map_err(|source| ShardError::Output {
        path: final_manifest,
        source,
    })?;
    if options.force {
        remove_stale_shards(output_dir, &manifest)?;
    }
    temps.disarm();
    Ok(manifest)
}

fn remove_stale_shards(output_dir: &Path, manifest: &ShardManifest) -> Result<(), ShardError> {
    let keep: HashSet<&str> = manifest
        .named_splits()
        .into_iter()
        .flat_map(|(_, split)| split.shards.iter().map(|entry| entry.file.as_str()))
        .collect();
    let entries = fs::read_dir(output_dir).map_err(|source| ShardError::Io {
        path: output_dir.to_path_buf(),
        source,
    })?;
    for entry in entries {
        let entry = entry.map_err(|source| ShardError::Io {
            path: output_dir.to_path_buf(),
            source,
        })?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if is_generated_shard_name(name) && !keep.contains(name) {
            fs::remove_file(entry.path()).map_err(|source| ShardError::Output {
                path: entry.path(),
                source,
            })?;
        }
    }
    Ok(())
}

fn is_generated_shard_name(name: &str) -> bool {
    ["train-", "validation-"].iter().any(|prefix| {
        name.strip_prefix(prefix)
            .and_then(|rest| rest.strip_suffix(".bin"))
            .is_some_and(|digits| {
                !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit())
            })
    })
}

fn check_existing_outputs(output_dir: &Path) -> Result<(), ShardError> {
    let entries = fs::read_dir(output_dir).map_err(|source| ShardError::Io {
        path: output_dir.to_path_buf(),
        source,
    })?;
    for entry in entries {
        let entry = entry.map_err(|source| ShardError::Io {
            path: output_dir.to_path_buf(),
            source,
        })?;
        let name = entry.file_name().to_string_lossy().to_string();
        if name == SHARD_MANIFEST_FILE || is_generated_shard_name(&name) {
            return Err(ShardError::OutputExists { path: entry.path() });
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_split(
    split_name: &str,
    tokenizer: &LoadedTokenizer,
    source: &Path,
    output_dir: &Path,
    options: &ShardOptions,
    unique: &str,
    vocab_size: usize,
    bos_token_id: u32,
    eos_token_id: u32,
    unk_token_id: u32,
    temps: &mut TempFiles,
) -> Result<(SplitManifest, Vec<(PathBuf, PathBuf)>), ShardError> {
    let metadata = fs::metadata(source).map_err(|source_error| ShardError::Io {
        path: source.to_path_buf(),
        source: source_error,
    })?;
    if !metadata.is_file() {
        return Err(ShardError::InvalidArgument(format!(
            "{split_name} source must be a regular JSONL file: {}",
            source.display()
        )));
    }
    let file = File::open(source).map_err(|source_error| ShardError::Io {
        path: source.to_path_buf(),
        source: source_error,
    })?;
    let mut reader = BufReader::with_capacity(1024 * 1024, file);
    let mut line = Vec::new();
    let mut source_hasher = Sha256::new();
    let mut source_bytes = 0u64;
    let mut line_number = 0u64;
    let mut records = 0u64;
    let mut token_count = 0u64;
    let mut unknown_token_count = 0u64;

    let mut entries: Vec<ShardEntry> = Vec::new();
    let mut pending: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut current: Option<ActiveShard> = None;

    loop {
        line.clear();
        let read = reader
            .read_until(b'\n', &mut line)
            .map_err(|source_error| ShardError::Io {
                path: source.to_path_buf(),
                source: source_error,
            })?;
        if read == 0 {
            break;
        }
        line_number += 1;
        source_bytes += read as u64;
        source_hasher.update(&line);
        let story = parse_story_line(source, line_number, &line)?;

        let encoded = tokenizer.encode_ids(&story)?;
        let mut story_tokens = Vec::with_capacity(encoded.len() + 2);
        if options.insert_bos {
            story_tokens.push(u16::try_from(bos_token_id).map_err(|_| {
                ShardError::InvalidArgument(format!("invalid BOS token id {bos_token_id}"))
            })?);
        }
        for id in encoded {
            if id as usize >= vocab_size {
                return Err(ShardError::InvalidArgument(format!(
                    "tokenizer produced token id {id} outside vocabulary size {vocab_size}"
                )));
            }
            if id == unk_token_id {
                unknown_token_count += 1;
            }
            story_tokens.push(u16::try_from(id).map_err(|_| {
                ShardError::InvalidArgument(format!("token id {id} does not fit in uint16"))
            })?);
        }
        story_tokens.push(u16::try_from(eos_token_id).map_err(|_| {
            ShardError::InvalidArgument(format!("invalid EOS token id {eos_token_id}"))
        })?);

        let story_len = story_tokens.len() as u64;
        if let Some(active) = &current
            && active
                .tokens
                .checked_add(story_len)
                .is_none_or(|total| total > options.shard_target_tokens)
        {
            let finished = finish_shard(current.take(), output_dir)?;
            pending.push((finished.temp_path, finished.final_path));
            entries.push(finished.entry);
        }
        if current.is_none() {
            current = Some(begin_shard(
                split_name,
                entries.len(),
                output_dir,
                unique,
                temps,
            )?);
        }
        let active = current.as_mut().ok_or_else(|| {
            ShardError::InvalidArgument("shard writer was not initialized".to_string())
        })?;
        write_tokens(active, &story_tokens)?;
        token_count = token_count.checked_add(story_len).ok_or_else(|| {
            ShardError::InvalidArgument(format!("{split_name} token count overflows u64"))
        })?;
        records += 1;
    }

    if records == 0 {
        return Err(ShardError::EmptySource {
            path: source.to_path_buf(),
        });
    }
    if let Some(active) = current.take() {
        let finished = finish_shard(Some(active), output_dir)?;
        pending.push((finished.temp_path, finished.final_path));
        entries.push(finished.entry);
    }

    let manifest = SplitManifest {
        source: SourceIdentity {
            path: source.to_string_lossy().to_string(),
            bytes: source_bytes,
            sha256: hex::encode(source_hasher.finalize()),
            records,
        },
        token_count,
        unknown_token_count,
        shard_count: entries.len(),
        shards: entries,
    };
    Ok((manifest, pending))
}

fn begin_shard(
    split_name: &str,
    index: usize,
    output_dir: &Path,
    unique: &str,
    temps: &mut TempFiles,
) -> Result<ActiveShard, ShardError> {
    let file = format!("{split_name}-{index:04}.bin");
    let temp_path = output_dir.join(format!(".{file}.tmp-{unique}"));
    let handle = File::create(&temp_path).map_err(|source| ShardError::Output {
        path: temp_path.clone(),
        source,
    })?;
    temps.track(temp_path.clone());
    Ok(ActiveShard {
        index,
        file,
        temp_path,
        writer: BufWriter::with_capacity(256 * 1024, handle),
        hasher: Sha256::new(),
        tokens: 0,
        bytes: 0,
    })
}

fn write_tokens(active: &mut ActiveShard, tokens: &[u16]) -> Result<(), ShardError> {
    let mut bytes = Vec::with_capacity(tokens.len() * 2);
    for token in tokens {
        bytes.extend_from_slice(&token.to_le_bytes());
    }
    active
        .writer
        .write_all(&bytes)
        .map_err(|source| ShardError::Output {
            path: active.temp_path.clone(),
            source,
        })?;
    active.hasher.update(&bytes);
    active.bytes += bytes.len() as u64;
    active.tokens += tokens.len() as u64;
    Ok(())
}

fn finish_shard(
    active: Option<ActiveShard>,
    output_dir: &Path,
) -> Result<FinishedShard, ShardError> {
    let active = active.ok_or_else(|| {
        ShardError::InvalidArgument("attempted to finish an empty shard".to_string())
    })?;
    let file = active
        .writer
        .into_inner()
        .map_err(|error| ShardError::Output {
            path: active.temp_path.clone(),
            source: error.into_error(),
        })?;
    file.sync_all().map_err(|source| ShardError::Output {
        path: active.temp_path.clone(),
        source,
    })?;
    let sha256 = hex::encode(active.hasher.finalize());
    let final_path = output_dir.join(&active.file);
    Ok(FinishedShard {
        entry: ShardEntry {
            index: active.index,
            file: active.file,
            tokens: active.tokens,
            bytes: active.bytes,
            sha256,
        },
        temp_path: active.temp_path,
        final_path,
    })
}

fn write_file_synced(path: &Path, bytes: &[u8]) -> Result<(), ShardError> {
    let mut file = File::create(path).map_err(|source| ShardError::Output {
        path: path.to_path_buf(),
        source,
    })?;
    file.write_all(bytes).map_err(|source| ShardError::Output {
        path: path.to_path_buf(),
        source,
    })?;
    file.sync_all().map_err(|source| ShardError::Output {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(())
}
