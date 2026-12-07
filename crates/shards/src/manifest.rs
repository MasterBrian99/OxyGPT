//! Versioned token-shard manifest schema and structural validation.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::ShardError;

/// Version of the shard manifest and binary token format.
pub const SHARD_MANIFEST_FORMAT_VERSION: u32 = 1;

/// Manifest file name inside the processed artifact directory.
pub const SHARD_MANIFEST_FILE: &str = "manifest.json";

/// Token storage dtype for format version 1.
pub const TOKEN_DTYPE: &str = "uint16";

/// Byte order for format version 1 tokens.
pub const TOKEN_BYTE_ORDER: &str = "little";

/// Bytes per stored token for format version 1.
pub const TOKEN_BYTES_PER_ID: u64 = 2;

/// Shard boundaries in format version 1 occur between complete stories.
pub const SHARD_BOUNDARY_POLICY: &str = "story";

/// Required special-token names in the project tokenizer contract.
pub const REQUIRED_SPECIAL_TOKENS: [&str; 4] = ["<pad>", "<unk>", "<bos>", "<eos>"];

/// Complete shard manifest written beside the binary shards.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ShardManifest {
    /// Manifest format version.
    pub format_version: u32,
    /// Producer identifier.
    pub tool: String,
    /// Operation that produced the artifact.
    pub operation: String,
    /// Tokenizer identity and actual special-token mapping.
    pub tokenizer: TokenizerIdentity,
    /// Binary encoding and packing policy.
    pub encoding: EncodingDescriptor,
    /// Separate train and validation shard sets.
    pub splits: Splits,
}

/// Identity of the tokenizer used to encode both splits.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct TokenizerIdentity {
    /// Tokenizer path as supplied when preparing shards.
    pub path: String,
    /// Tokenizer artifact size in bytes.
    pub bytes: u64,
    /// Lowercase hex SHA-256 of tokenizer.json.
    pub sha256: String,
    /// Actual vocabulary size including special tokens.
    pub vocab_size: usize,
    /// Actual special-token name to ID mapping read from the artifact.
    pub special_tokens: BTreeMap<String, u32>,
    /// Actual `<eos>` token ID read from the artifact.
    pub eos_token_id: u32,
}

/// Binary format and packing contract.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EncodingDescriptor {
    /// Unsigned integer dtype name.
    pub dtype: String,
    /// Token byte order.
    pub byte_order: String,
    /// Bytes per token ID.
    pub bytes_per_token: u32,
    /// Story delimiter token string.
    pub story_separator: String,
    /// Story delimiter token ID.
    pub story_separator_id: u32,
    /// Whether `<bos>` was inserted before every story.
    pub bos_inserted: bool,
    /// Whether baseline attention may cross concatenated story boundaries.
    pub cross_story_attention: bool,
    /// Policy for where shards may be split.
    pub shard_boundary: String,
    /// Target maximum tokens per shard before a new complete story starts.
    pub shard_target_tokens: u64,
    /// Whether every loader window must remain inside one shard.
    pub windows_within_shard: bool,
}

/// Separate train and validation splits.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Splits {
    /// Training split shards.
    pub train: SplitManifest,
    /// Held-out validation split shards.
    pub validation: SplitManifest,
}

/// One split's source identity and ordered shards.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SplitManifest {
    /// Source normalized JSONL identity.
    pub source: SourceIdentity,
    /// Total token count across shards, including separators and optional BOS.
    pub token_count: u64,
    /// Encoded tokens equal to `<unk>`; expected to be zero for the byte tokenizer.
    pub unknown_token_count: u64,
    /// Number of shards in this split.
    pub shard_count: usize,
    /// Ordered shard files.
    pub shards: Vec<ShardEntry>,
}

/// Identity of a normalized story JSONL source file.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SourceIdentity {
    /// Source path as supplied when preparing shards.
    pub path: String,
    /// Complete source file size in bytes.
    pub bytes: u64,
    /// Lowercase hex SHA-256 of the complete source file.
    pub sha256: String,
    /// Number of normalized story records encoded.
    pub records: u64,
}

/// One binary token shard.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ShardEntry {
    /// Zero-based shard index within its split.
    pub index: usize,
    /// File name relative to the processed artifact directory.
    pub file: String,
    /// Token count stored in this shard.
    pub tokens: u64,
    /// File size in bytes (`tokens * 2`).
    pub bytes: u64,
    /// Lowercase hex SHA-256 of the complete shard file.
    pub sha256: String,
}

impl SplitManifest {
    /// Return the shard entry at `index`, or a typed out-of-range error.
    pub fn shard(&self, split_name: &str, index: usize) -> Result<&ShardEntry, ShardError> {
        self.shards
            .get(index)
            .ok_or_else(|| ShardError::ShardIndexOutOfBounds {
                split: split_name.to_string(),
                shard: index,
                shard_count: self.shards.len(),
            })
    }
}

impl ShardManifest {
    /// Read, parse, and structurally validate a manifest file.
    pub fn from_file(path: &Path) -> Result<Self, ShardError> {
        let bytes = fs::read(path).map_err(|source| ShardError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let manifest: Self =
            serde_json::from_slice(&bytes).map_err(|error| ShardError::InvalidManifest {
                path: path.to_path_buf(),
                message: format!("JSON parse error: {error}"),
            })?;
        manifest.validate(path)?;
        Ok(manifest)
    }

    /// Serialize as pretty JSON with a trailing newline.
    pub fn to_json_bytes(&self) -> Result<Vec<u8>, ShardError> {
        let mut bytes = serde_json::to_vec_pretty(self).map_err(|error| ShardError::Json {
            context: "serializing shard manifest".to_string(),
            message: error.to_string(),
        })?;
        bytes.push(b'\n');
        Ok(bytes)
    }

    /// Validate every format, consistency, and naming invariant in the manifest.
    pub fn validate(&self, path: &Path) -> Result<(), ShardError> {
        let fail = |message: String| ShardError::InvalidManifest {
            path: path.to_path_buf(),
            message,
        };
        if self.format_version != SHARD_MANIFEST_FORMAT_VERSION {
            return Err(fail(format!(
                "unsupported format_version {} (expected {SHARD_MANIFEST_FORMAT_VERSION})",
                self.format_version
            )));
        }
        if self.tool.trim().is_empty() {
            return Err(fail("`tool` must not be empty".to_string()));
        }
        if self.operation != "shard" {
            return Err(fail(format!(
                "unsupported operation {:?} (expected \"shard\")",
                self.operation
            )));
        }

        validate_tokenizer(&self.tokenizer, &fail)?;
        validate_encoding(&self.encoding, &self.tokenizer, &fail)?;

        let mut file_names = HashSet::new();
        validate_split("train", &self.splits.train, &mut file_names, &fail)?;
        validate_split(
            "validation",
            &self.splits.validation,
            &mut file_names,
            &fail,
        )?;
        Ok(())
    }

    /// Iterate over the named splits in deterministic train/validation order.
    pub fn named_splits(&self) -> [(&'static str, &SplitManifest); 2] {
        [
            ("train", &self.splits.train),
            ("validation", &self.splits.validation),
        ]
    }
}

fn validate_tokenizer(
    tokenizer: &TokenizerIdentity,
    fail: &impl Fn(String) -> ShardError,
) -> Result<(), ShardError> {
    if tokenizer.path.is_empty() {
        return Err(fail("tokenizer path must not be empty".to_string()));
    }
    if tokenizer.bytes == 0 {
        return Err(fail("tokenizer bytes must be positive".to_string()));
    }
    if !is_lower_hex_sha256(&tokenizer.sha256) {
        return Err(fail(format!(
            "tokenizer sha256 must be 64 lowercase hex characters, got {:?}",
            tokenizer.sha256
        )));
    }
    if tokenizer.vocab_size == 0 || tokenizer.vocab_size > 65_536 {
        return Err(fail(format!(
            "tokenizer vocab_size {} is outside uint16 storage range 1..=65536",
            tokenizer.vocab_size
        )));
    }
    let mut seen_ids = HashSet::new();
    for required in REQUIRED_SPECIAL_TOKENS {
        if !tokenizer.special_tokens.contains_key(required) {
            return Err(fail(format!("missing required special token {required}")));
        }
    }
    for (name, &id) in &tokenizer.special_tokens {
        if id as usize >= tokenizer.vocab_size {
            return Err(fail(format!(
                "special token {name} id {id} is outside vocab_size {}",
                tokenizer.vocab_size
            )));
        }
        if !seen_ids.insert(id) {
            return Err(fail(format!(
                "special token id {id} is mapped more than once"
            )));
        }
    }
    let eos = tokenizer
        .special_tokens
        .get("<eos>")
        .copied()
        .ok_or_else(|| fail("missing <eos> mapping".to_string()))?;
    if tokenizer.eos_token_id != eos {
        return Err(fail(format!(
            "eos_token_id {} does not match special_tokens[<eos>] {}",
            tokenizer.eos_token_id, eos
        )));
    }
    Ok(())
}

fn validate_encoding(
    encoding: &EncodingDescriptor,
    tokenizer: &TokenizerIdentity,
    fail: &impl Fn(String) -> ShardError,
) -> Result<(), ShardError> {
    if encoding.dtype != TOKEN_DTYPE {
        return Err(fail(format!(
            "unsupported dtype {:?} (expected {TOKEN_DTYPE:?})",
            encoding.dtype
        )));
    }
    if encoding.byte_order != TOKEN_BYTE_ORDER {
        return Err(fail(format!(
            "unsupported byte_order {:?} (expected {TOKEN_BYTE_ORDER:?})",
            encoding.byte_order
        )));
    }
    if u64::from(encoding.bytes_per_token) != TOKEN_BYTES_PER_ID {
        return Err(fail(format!(
            "bytes_per_token {} must equal {TOKEN_BYTES_PER_ID}",
            encoding.bytes_per_token
        )));
    }
    if encoding.story_separator != "<eos>" {
        return Err(fail(format!(
            "unsupported story_separator {:?} (expected \"<eos>\")",
            encoding.story_separator
        )));
    }
    if encoding.story_separator_id != tokenizer.eos_token_id {
        return Err(fail(format!(
            "story_separator_id {} does not match tokenizer eos_token_id {}",
            encoding.story_separator_id, tokenizer.eos_token_id
        )));
    }
    if encoding.bos_inserted && !tokenizer.special_tokens.contains_key("<bos>") {
        return Err(fail(
            "bos_inserted is true but tokenizer metadata lacks <bos>".to_string(),
        ));
    }
    if !encoding.cross_story_attention {
        return Err(fail(
            "format version 1 requires cross_story_attention = true".to_string(),
        ));
    }
    if encoding.shard_boundary != SHARD_BOUNDARY_POLICY {
        return Err(fail(format!(
            "unsupported shard_boundary {:?} (expected {SHARD_BOUNDARY_POLICY:?})",
            encoding.shard_boundary
        )));
    }
    if encoding.shard_target_tokens == 0 {
        return Err(fail("shard_target_tokens must be positive".to_string()));
    }
    if !encoding.windows_within_shard {
        return Err(fail(
            "format version 1 requires windows_within_shard = true".to_string(),
        ));
    }
    Ok(())
}

fn validate_split(
    name: &str,
    split: &SplitManifest,
    file_names: &mut HashSet<String>,
    fail: &impl Fn(String) -> ShardError,
) -> Result<(), ShardError> {
    if split.source.path.is_empty() {
        return Err(fail(format!("split {name} source path must not be empty")));
    }
    if split.source.bytes == 0 {
        return Err(fail(format!("split {name} source bytes must be positive")));
    }
    if !is_lower_hex_sha256(&split.source.sha256) {
        return Err(fail(format!(
            "split {name} source sha256 must be 64 lowercase hex characters"
        )));
    }
    if split.source.records == 0 {
        return Err(fail(format!(
            "split {name} must contain at least one story"
        )));
    }
    if split.token_count == 0 {
        return Err(fail(format!("split {name} token_count must be positive")));
    }
    if split.unknown_token_count > split.token_count {
        return Err(fail(format!(
            "split {name} unknown_token_count {} exceeds token_count {}",
            split.unknown_token_count, split.token_count
        )));
    }
    if split.shards.is_empty() {
        return Err(fail(format!(
            "split {name} must contain at least one shard"
        )));
    }
    if split.shard_count != split.shards.len() {
        return Err(fail(format!(
            "split {name} shard_count {} does not match {} shard entries",
            split.shard_count,
            split.shards.len()
        )));
    }
    let mut total_tokens = 0u64;
    for (position, shard) in split.shards.iter().enumerate() {
        if shard.index != position {
            return Err(fail(format!(
                "split {name} shard entry {position} has index {}",
                shard.index
            )));
        }
        if !is_safe_shard_filename(&shard.file) {
            return Err(fail(format!(
                "split {name} shard {position} has unsafe file name {:?}",
                shard.file
            )));
        }
        if !file_names.insert(shard.file.clone()) {
            return Err(fail(format!(
                "duplicate shard file name {:?} across splits",
                shard.file
            )));
        }
        if shard.tokens == 0 {
            return Err(fail(format!(
                "split {name} shard {position} must contain at least one token"
            )));
        }
        let expected_bytes = shard
            .tokens
            .checked_mul(TOKEN_BYTES_PER_ID)
            .ok_or_else(|| {
                fail(format!(
                    "split {name} shard {position} byte size overflows u64"
                ))
            })?;
        if shard.bytes != expected_bytes {
            return Err(fail(format!(
                "split {name} shard {position} bytes {} does not equal tokens {} * {TOKEN_BYTES_PER_ID}",
                shard.bytes, shard.tokens
            )));
        }
        if !is_lower_hex_sha256(&shard.sha256) {
            return Err(fail(format!(
                "split {name} shard {position} sha256 must be 64 lowercase hex characters"
            )));
        }
        total_tokens = total_tokens
            .checked_add(shard.tokens)
            .ok_or_else(|| fail(format!("split {name} token sum overflows u64")))?;
    }
    if total_tokens != split.token_count {
        return Err(fail(format!(
            "split {name} token_count {} does not match shard sum {}",
            split.token_count, total_tokens
        )));
    }
    Ok(())
}

/// Return true for a lowercase 64-character hexadecimal SHA-256 digest.
pub fn is_lower_hex_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn is_safe_shard_filename(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('.')
        && !name.contains('/')
        && !name.contains('\\')
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha_and_filename_validation() {
        assert!(is_lower_hex_sha256(&"a".repeat(64)));
        assert!(!is_lower_hex_sha256(&"A".repeat(64)));
        assert!(!is_lower_hex_sha256("abc"));
        assert!(is_safe_shard_filename("train-0000.bin"));
        assert!(!is_safe_shard_filename("../train-0000.bin"));
        assert!(!is_safe_shard_filename(".hidden.bin"));
        assert!(!is_safe_shard_filename("sub/train.bin"));
    }
}
