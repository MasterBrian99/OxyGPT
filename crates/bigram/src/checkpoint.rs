//! Versioned binary bigram checkpoints with validation and SHA-256 trailers.
//!
//! Format version 1 file layout:
//!
//! ```text
//! magic "ORVXBG01" (8 bytes)
//! header length (little-endian u32, 4 bytes)
//! compact UTF-8 JSON header
//! row-major little-endian float32 weights (vocab_size * vocab_size * 4 bytes)
//! SHA-256 of all preceding bytes (32 bytes)
//! ```
//!
//! The header has exactly the keys `format_version`, `architecture`,
//! `vocab_size`, `dtype`, `byte_order`, and `shape`. Unknown or missing fields,
//! unsupported versions, shape mismatches, truncated or trailing bytes,
//! checksum mismatches, and non-finite weights are rejected. The deterministic
//! header serialization is shared with the Python reference so identical
//! weights produce byte-identical checkpoints in both languages.

use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::BigramError;
use crate::model::{BIGRAM_ARCHITECTURE, BigramModel, MAX_VOCAB_SIZE, validate_vocab_size};

/// 8-byte magic identifying a version-1 bigram checkpoint.
pub const CHECKPOINT_MAGIC: &[u8; 8] = b"ORVXBG01";
/// Supported checkpoint format version.
pub const CHECKPOINT_FORMAT_VERSION: u32 = 1;
/// Checkpoint weight dtype identifier.
pub const CHECKPOINT_DTYPE: &str = "float32";
/// Checkpoint weight byte-order identifier.
pub const CHECKPOINT_BYTE_ORDER: &str = "little";
/// Maximum accepted header size in bytes.
pub const MAX_HEADER_BYTES: usize = 1_048_576;
/// Trailing SHA-256 digest size in bytes.
pub const CHECKSUM_BYTES: usize = 32;

/// Validated checkpoint metadata returned by save, load, and inspect.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CheckpointInfo {
    /// Path of the checkpoint file.
    pub path: PathBuf,
    /// Total file size in bytes.
    pub bytes: u64,
    /// SHA-256 of the complete file.
    pub sha256: String,
    /// SHA-256 of the payload (everything before the trailing digest).
    pub payload_sha256: String,
    /// Header byte length.
    pub header_bytes: u64,
    /// SHA-256 of the little-endian float32 weight bytes.
    pub weights_sha256: String,
    /// Checkpoint format version.
    pub format_version: u32,
    /// Architecture identifier (`bigram`).
    pub architecture: String,
    /// Model vocabulary size.
    pub vocab_size: usize,
    /// Weight dtype (`float32`).
    pub dtype: String,
    /// Weight byte order (`little`).
    pub byte_order: String,
    /// Weight shape `[vocab_size, vocab_size]`.
    pub shape: [usize; 2],
    /// Number of scalar parameters.
    pub parameter_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckpointHeader {
    format_version: u32,
    architecture: String,
    vocab_size: usize,
    dtype: String,
    byte_order: String,
    shape: [usize; 2],
}

/// Save a model checkpoint atomically, rejecting existing outputs unless `force`.
pub fn save_checkpoint(
    model: &BigramModel,
    path: &Path,
    force: bool,
) -> Result<CheckpointInfo, BigramError> {
    if path.exists() && !force {
        return Err(BigramError::OutputExists {
            path: path.to_path_buf(),
        });
    }
    if path.is_dir() {
        return Err(BigramError::InvalidArgument(format!(
            "checkpoint output path is a directory: {}",
            path.display()
        )));
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| BigramError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }

    let vocab_size = model.vocab_size();
    let header = CheckpointHeader {
        format_version: CHECKPOINT_FORMAT_VERSION,
        architecture: BIGRAM_ARCHITECTURE.to_string(),
        vocab_size,
        dtype: CHECKPOINT_DTYPE.to_string(),
        byte_order: CHECKPOINT_BYTE_ORDER.to_string(),
        shape: [vocab_size, vocab_size],
    };
    let header_bytes = serde_json::to_vec(&header).map_err(|error| {
        BigramError::InvalidArgument(format!("failed to serialize checkpoint header: {error}"))
    })?;
    if header_bytes.len() > MAX_HEADER_BYTES {
        return Err(BigramError::InvalidArgument(format!(
            "checkpoint header {} bytes exceeds limit {MAX_HEADER_BYTES}",
            header_bytes.len()
        )));
    }
    let header_len = u32::try_from(header_bytes.len()).map_err(|_| {
        BigramError::InvalidArgument("checkpoint header length does not fit in u32".to_string())
    })?;

    let unique = format!(
        "{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0)
    );
    let temp_path = sibling_temp_path(path, &unique);

    let result = (|| -> Result<CheckpointInfo, BigramError> {
        let file = File::create(&temp_path).map_err(|source| BigramError::Output {
            path: temp_path.clone(),
            source,
        })?;
        let mut writer = BufWriter::new(file);
        let mut payload_hasher = Sha256::new();
        let mut weights_hasher = Sha256::new();

        writer
            .write_all(CHECKPOINT_MAGIC)
            .map_err(|source| BigramError::Output {
                path: temp_path.clone(),
                source,
            })?;
        payload_hasher.update(CHECKPOINT_MAGIC);
        let header_len_bytes = header_len.to_le_bytes();
        writer
            .write_all(&header_len_bytes)
            .map_err(|source| BigramError::Output {
                path: temp_path.clone(),
                source,
            })?;
        payload_hasher.update(header_len_bytes);
        writer
            .write_all(&header_bytes)
            .map_err(|source| BigramError::Output {
                path: temp_path.clone(),
                source,
            })?;
        payload_hasher.update(&header_bytes);

        let mut buffer = Vec::with_capacity(64 * 1024);
        for chunk in model.weights().chunks(4096) {
            buffer.clear();
            for &weight in chunk {
                buffer.extend_from_slice(&weight.to_le_bytes());
            }
            writer
                .write_all(&buffer)
                .map_err(|source| BigramError::Output {
                    path: temp_path.clone(),
                    source,
                })?;
            payload_hasher.update(&buffer);
            weights_hasher.update(&buffer);
        }
        let weights_sha256 = hex::encode(weights_hasher.finalize());
        let payload_digest = payload_hasher.clone().finalize();
        let payload_sha256 = hex::encode(payload_digest);
        writer
            .write_all(&payload_digest)
            .map_err(|source| BigramError::Output {
                path: temp_path.clone(),
                source,
            })?;
        let full_digest = {
            let mut full_hasher = payload_hasher;
            full_hasher.update(payload_digest);
            full_hasher.finalize()
        };
        writer.flush().map_err(|source| BigramError::Output {
            path: temp_path.clone(),
            source,
        })?;
        let file = writer.into_inner().map_err(|error| BigramError::Output {
            path: temp_path.clone(),
            source: error.into_error(),
        })?;
        file.sync_all().map_err(|source| BigramError::Output {
            path: temp_path.clone(),
            source,
        })?;
        drop(file);
        fs::rename(&temp_path, path).map_err(|source| BigramError::Output {
            path: path.to_path_buf(),
            source,
        })?;
        let bytes = 8u64
            + 4
            + header_bytes.len() as u64
            + (model.weights().len() as u64) * 4
            + CHECKSUM_BYTES as u64;
        Ok(CheckpointInfo {
            path: path.to_path_buf(),
            bytes,
            sha256: hex::encode(full_digest),
            payload_sha256,
            header_bytes: header_bytes.len() as u64,
            weights_sha256,
            format_version: CHECKPOINT_FORMAT_VERSION,
            architecture: BIGRAM_ARCHITECTURE.to_string(),
            vocab_size,
            dtype: CHECKPOINT_DTYPE.to_string(),
            byte_order: CHECKPOINT_BYTE_ORDER.to_string(),
            shape: [vocab_size, vocab_size],
            parameter_count: model.parameter_count(),
        })
    })();

    if result.is_err() {
        let _ = fs::remove_file(&temp_path);
    }
    result
}

/// Load and fully validate a bigram checkpoint.
pub fn load_checkpoint(path: &Path) -> Result<BigramModel, BigramError> {
    let (model, _info) = load_checkpoint_with_info(path)?;
    Ok(model)
}

/// Validate a checkpoint and return its metadata without retaining the model.
pub fn inspect_checkpoint(path: &Path) -> Result<CheckpointInfo, BigramError> {
    let (_model, info) = load_checkpoint_with_info(path)?;
    Ok(info)
}

/// Load and fully validate a bigram checkpoint, returning the model and metadata.
pub fn load_checkpoint_with_info(
    path: &Path,
) -> Result<(BigramModel, CheckpointInfo), BigramError> {
    let mut file = File::open(path).map_err(|source| BigramError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let file_len = file
        .metadata()
        .map_err(|source| BigramError::Io {
            path: path.to_path_buf(),
            source,
        })?
        .len();
    let minimum_len = 8 + 4 + CHECKSUM_BYTES as u64;
    if file_len < minimum_len {
        return Err(invalid_checkpoint(
            path,
            format!("file is {file_len} bytes, smaller than minimum {minimum_len}"),
        ));
    }
    let mut prefix = [0u8; 12];
    file.read_exact(&mut prefix)
        .map_err(|source| BigramError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    if &prefix[..8] != CHECKPOINT_MAGIC {
        return Err(invalid_checkpoint(
            path,
            format!(
                "bad magic {:?} (expected {:?})",
                &prefix[..8],
                CHECKPOINT_MAGIC
            ),
        ));
    }
    let header_len = u32::from_le_bytes([prefix[8], prefix[9], prefix[10], prefix[11]]) as usize;
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(invalid_checkpoint(
            path,
            format!("header length {header_len} is outside 1..={MAX_HEADER_BYTES}"),
        ));
    }
    let header_end = 12u64
        .checked_add(header_len as u64)
        .ok_or_else(|| invalid_checkpoint(path, "header end overflows u64".to_string()))?;
    if file_len < header_end + CHECKSUM_BYTES as u64 {
        return Err(invalid_checkpoint(
            path,
            format!("file is truncated inside the header or checksum (length {file_len})"),
        ));
    }
    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes)
        .map_err(|source| BigramError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let header: CheckpointHeader = serde_json::from_slice(&header_bytes)
        .map_err(|error| invalid_checkpoint(path, format!("invalid header JSON: {error}")))?;
    validate_header(path, &header)?;
    let vocab_size = header.vocab_size;
    let weight_count = vocab_size.checked_mul(vocab_size).ok_or_else(|| {
        invalid_checkpoint(
            path,
            format!("weight count for vocab_size {vocab_size} overflows usize"),
        )
    })?;
    let weights_len = weight_count.checked_mul(4).ok_or_else(|| {
        invalid_checkpoint(path, "weight byte length overflows usize".to_string())
    })?;
    let expected_len = header_end
        .checked_add(weights_len as u64)
        .and_then(|value| value.checked_add(CHECKSUM_BYTES as u64))
        .ok_or_else(|| invalid_checkpoint(path, "file length overflows u64".to_string()))?;
    if file_len != expected_len {
        return Err(invalid_checkpoint(
            path,
            format!(
                "file size {file_len} does not match expected size {expected_len} for vocab_size {vocab_size}"
            ),
        ));
    }
    let mut remainder = vec![0u8; weights_len + CHECKSUM_BYTES];
    file.read_exact(&mut remainder)
        .map_err(|source| BigramError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let weights_bytes = &remainder[..weights_len];
    let trailer = &remainder[weights_len..];
    let mut payload_hasher = Sha256::new();
    payload_hasher.update(prefix);
    payload_hasher.update(&header_bytes);
    payload_hasher.update(weights_bytes);
    let payload_digest = payload_hasher.clone().finalize();
    let expected_digest = hex::encode(trailer);
    let actual_digest = hex::encode(payload_digest);
    if trailer != payload_digest.as_slice() {
        return Err(BigramError::ChecksumMismatch {
            path: path.to_path_buf(),
            expected: expected_digest,
            actual: actual_digest,
        });
    }
    payload_hasher.update(trailer);
    let full_sha256 = hex::encode(payload_hasher.finalize());
    let weights_sha256 = hex::encode(Sha256::digest(weights_bytes));

    let mut weights = Vec::with_capacity(weight_count);
    for (position, chunk) in weights_bytes.as_chunks::<4>().0.iter().enumerate() {
        let value = f32::from_le_bytes(*chunk);
        if !value.is_finite() {
            return Err(invalid_checkpoint(
                path,
                format!("weight at flat index {position} is non-finite ({value})"),
            ));
        }
        weights.push(value);
    }
    let model = BigramModel::from_weights(vocab_size, weights)?;
    let info = CheckpointInfo {
        path: path.to_path_buf(),
        bytes: file_len,
        sha256: full_sha256,
        payload_sha256: actual_digest,
        header_bytes: header_len as u64,
        weights_sha256,
        format_version: header.format_version,
        architecture: header.architecture,
        vocab_size,
        dtype: header.dtype,
        byte_order: header.byte_order,
        shape: header.shape,
        parameter_count: weight_count,
    };
    Ok((model, info))
}

fn validate_header(path: &Path, header: &CheckpointHeader) -> Result<(), BigramError> {
    if header.format_version != CHECKPOINT_FORMAT_VERSION {
        return Err(invalid_checkpoint(
            path,
            format!(
                "unsupported format_version {} (expected {CHECKPOINT_FORMAT_VERSION})",
                header.format_version
            ),
        ));
    }
    if header.architecture != BIGRAM_ARCHITECTURE {
        return Err(invalid_checkpoint(
            path,
            format!(
                "unsupported architecture {:?} (expected {BIGRAM_ARCHITECTURE:?})",
                header.architecture
            ),
        ));
    }
    validate_vocab_size(header.vocab_size)
        .map_err(|error| invalid_checkpoint(path, format!("invalid vocab_size: {error}")))?;
    if header.vocab_size > MAX_VOCAB_SIZE {
        return Err(invalid_checkpoint(
            path,
            format!("vocab_size {} exceeds {MAX_VOCAB_SIZE}", header.vocab_size),
        ));
    }
    if header.dtype != CHECKPOINT_DTYPE {
        return Err(invalid_checkpoint(
            path,
            format!(
                "unsupported dtype {:?} (expected {CHECKPOINT_DTYPE:?})",
                header.dtype
            ),
        ));
    }
    if header.byte_order != CHECKPOINT_BYTE_ORDER {
        return Err(invalid_checkpoint(
            path,
            format!(
                "unsupported byte_order {:?} (expected {CHECKPOINT_BYTE_ORDER:?})",
                header.byte_order
            ),
        ));
    }
    if header.shape != [header.vocab_size, header.vocab_size] {
        return Err(invalid_checkpoint(
            path,
            format!(
                "shape {:?} does not match [vocab_size, vocab_size] = [{}, {}]",
                header.shape, header.vocab_size, header.vocab_size
            ),
        ));
    }
    Ok(())
}

fn invalid_checkpoint(path: &Path, message: String) -> BigramError {
    BigramError::InvalidCheckpoint {
        path: path.to_path_buf(),
        message,
    }
}

fn sibling_temp_path(path: &Path, unique: &str) -> PathBuf {
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| "checkpoint".to_string());
    let temp_name = format!(".{file_name}.tmp-{unique}");
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(temp_name),
        _ => PathBuf::from(temp_name),
    }
}
