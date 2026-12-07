//! Read-only memory-mapped access to validated binary token shards.
//!
//! Shard files store little-endian unsigned 16-bit token IDs. Access is safe
//! at the API boundary: shard indices, token ranges, window sizes, and token
//! vocabulary bounds are validated before values are returned.

use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::{Mmap, MmapOptions};
use sha2::{Digest, Sha256};

use crate::error::ShardError;
use crate::manifest::{
    SHARD_MANIFEST_FILE, ShardEntry, ShardManifest, SplitManifest, TOKEN_BYTES_PER_ID,
};

/// Data splits stored in a processed shard artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Split {
    /// Training split.
    Train,
    /// Held-out validation split.
    Validation,
}

impl Split {
    /// Manifest split name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Validation => "validation",
        }
    }

    /// Parse a manifest split name.
    pub fn parse(value: &str) -> Result<Self, ShardError> {
        match value {
            "train" => Ok(Self::Train),
            "validation" => Ok(Self::Validation),
            other => Err(ShardError::InvalidArgument(format!(
                "unknown split {other:?} (expected \"train\" or \"validation\")"
            ))),
        }
    }
}

/// Options controlling shard artifact opening.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpenOptions {
    /// Verify shard SHA-256 checksums and every token ID while opening.
    pub verify_integrity: bool,
}

impl Default for OpenOptions {
    fn default() -> Self {
        Self {
            verify_integrity: true,
        }
    }
}

/// A window position: a starting token inside one shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Window {
    /// Zero-based shard index within the selected split.
    pub shard: usize,
    /// Zero-based starting token index within the shard.
    pub start: u64,
}

/// Inputs and shifted targets for one window with shape `[T]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowSample {
    /// Tokens `[start, start + T)`.
    pub inputs: Vec<u16>,
    /// Tokens `[start + 1, start + T + 1)`.
    pub targets: Vec<u16>,
}

/// Row-major batch of shifted input/target windows with shape `[B, T]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Batch {
    /// Batch size `B`.
    pub batch_size: usize,
    /// Context length `T`.
    pub context_length: usize,
    /// Flattened input IDs in row-major `[B, T]` order.
    pub inputs: Vec<u16>,
    /// Flattened target IDs in row-major `[B, T]` order, shifted by one token.
    pub targets: Vec<u16>,
}

#[derive(Debug)]
struct MappedShard {
    path: PathBuf,
    map: Mmap,
    tokens: u64,
}

impl MappedShard {
    fn token_at(&self, index: u64) -> u16 {
        let start = (index * TOKEN_BYTES_PER_ID) as usize;
        u16::from_le_bytes([self.map[start], self.map[start + 1]])
    }
}

#[derive(Debug)]
struct RuntimeSplits {
    train: Vec<MappedShard>,
    validation: Vec<MappedShard>,
}

/// Validated shard manifest and read-only memory maps for both splits.
#[derive(Debug)]
pub struct ShardSet {
    directory: PathBuf,
    manifest: ShardManifest,
    runtime: RuntimeSplits,
}

impl ShardSet {
    /// Open a processed artifact directory with integrity verification enabled.
    pub fn open(directory: &Path) -> Result<Self, ShardError> {
        Self::open_with_options(directory, OpenOptions::default())
    }

    /// Open a processed artifact directory with explicit verification options.
    pub fn open_with_options(directory: &Path, options: OpenOptions) -> Result<Self, ShardError> {
        let manifest_path = directory.join(SHARD_MANIFEST_FILE);
        let manifest = ShardManifest::from_file(&manifest_path)?;
        let vocab_size = manifest.tokenizer.vocab_size;
        let train = open_split(
            "train",
            &manifest.splits.train,
            directory,
            vocab_size,
            options.verify_integrity,
        )?;
        let validation = open_split(
            "validation",
            &manifest.splits.validation,
            directory,
            vocab_size,
            options.verify_integrity,
        )?;
        Ok(Self {
            directory: directory.to_path_buf(),
            manifest,
            runtime: RuntimeSplits { train, validation },
        })
    }

    /// Processed artifact directory path.
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// Validated manifest.
    pub fn manifest(&self) -> &ShardManifest {
        &self.manifest
    }

    /// Reader for the requested split.
    pub fn split(&self, split: Split) -> SplitReader<'_> {
        let (manifest, shards) = match split {
            Split::Train => (&self.manifest.splits.train, &self.runtime.train),
            Split::Validation => (&self.manifest.splits.validation, &self.runtime.validation),
        };
        SplitReader {
            split,
            manifest,
            shards,
            vocab_size: self.manifest.tokenizer.vocab_size,
        }
    }

    /// Reader for the training split.
    pub fn train(&self) -> SplitReader<'_> {
        self.split(Split::Train)
    }

    /// Reader for the validation split.
    pub fn validation(&self) -> SplitReader<'_> {
        self.split(Split::Validation)
    }
}

/// Read-only access to one split's shards, windows, batches, and token ranges.
#[derive(Debug, Clone, Copy)]
pub struct SplitReader<'a> {
    split: Split,
    manifest: &'a SplitManifest,
    shards: &'a [MappedShard],
    vocab_size: usize,
}

impl<'a> SplitReader<'a> {
    /// Selected split.
    pub fn split(&self) -> Split {
        self.split
    }

    /// Split manifest metadata.
    pub fn manifest(&self) -> &SplitManifest {
        self.manifest
    }

    /// Number of shards in this split.
    pub fn shard_count(&self) -> usize {
        self.manifest.shards.len()
    }

    /// Total token count across all shards.
    pub fn token_count(&self) -> u64 {
        self.manifest.token_count
    }

    /// Token count of one shard.
    pub fn shard_tokens(&self, shard: usize) -> Result<u64, ShardError> {
        self.shards
            .get(shard)
            .map(|mapped| mapped.tokens)
            .ok_or_else(|| self.shard_index_error(shard))
    }

    /// Read a validated contiguous token range from one shard.
    pub fn read_tokens(
        &self,
        shard: usize,
        start: u64,
        length: u64,
    ) -> Result<Vec<u16>, ShardError> {
        let mapped = self
            .shards
            .get(shard)
            .ok_or_else(|| self.shard_index_error(shard))?;
        let end = start
            .checked_add(length)
            .ok_or_else(|| ShardError::TokenRangeOutOfBounds {
                split: self.split.as_str().to_string(),
                shard,
                start,
                length,
                shard_tokens: mapped.tokens,
            })?;
        if end > mapped.tokens {
            return Err(ShardError::TokenRangeOutOfBounds {
                split: self.split.as_str().to_string(),
                shard,
                start,
                length,
                shard_tokens: mapped.tokens,
            });
        }
        let capacity = usize::try_from(length).map_err(|_| {
            ShardError::InvalidArgument(format!("token length {length} does not fit in usize"))
        })?;
        let mut tokens = Vec::with_capacity(capacity);
        for position in start..end {
            let token = mapped.token_at(position);
            if usize::from(token) >= self.vocab_size {
                return Err(ShardError::InvalidTokenId {
                    path: mapped.path.clone(),
                    position,
                    id: u32::from(token),
                    vocab_size: self.vocab_size,
                });
            }
            tokens.push(token);
        }
        Ok(tokens)
    }

    /// Read one window of `T + 1` tokens and split it into shifted x/y arrays.
    ///
    /// Both returned arrays have length `T`. The target at index `i` is the
    /// token immediately after the input at index `i`.
    pub fn window(
        &self,
        shard: usize,
        start: u64,
        context_length: usize,
    ) -> Result<WindowSample, ShardError> {
        if context_length == 0 {
            return Err(ShardError::InvalidArgument(
                "context_length must be at least 1".to_string(),
            ));
        }
        let mapped = self
            .shards
            .get(shard)
            .ok_or_else(|| self.shard_index_error(shard))?;
        let context = u64::try_from(context_length).map_err(|_| {
            ShardError::InvalidArgument(format!(
                "context_length {context_length} does not fit in u64"
            ))
        })?;
        let needed = context
            .checked_add(1)
            .ok_or_else(|| ShardError::WindowOutOfBounds {
                split: self.split.as_str().to_string(),
                shard,
                start,
                context_length,
                shard_tokens: mapped.tokens,
            })?;
        let end = start.checked_add(needed);
        if end.is_none_or(|end| end > mapped.tokens) {
            return Err(ShardError::WindowOutOfBounds {
                split: self.split.as_str().to_string(),
                shard,
                start,
                context_length,
                shard_tokens: mapped.tokens,
            });
        }
        let tokens = self.read_tokens(shard, start, needed)?;
        let inputs = tokens[..context_length].to_vec();
        let targets = tokens[1..].to_vec();
        Ok(WindowSample { inputs, targets })
    }

    /// Load explicit windows into one row-major `[B, T]` batch.
    pub fn batch(&self, windows: &[Window], context_length: usize) -> Result<Batch, ShardError> {
        if windows.is_empty() {
            return Err(ShardError::InvalidArgument(
                "batch must contain at least one window".to_string(),
            ));
        }
        if context_length == 0 {
            return Err(ShardError::InvalidArgument(
                "context_length must be at least 1".to_string(),
            ));
        }
        let total = windows.len().checked_mul(context_length).ok_or_else(|| {
            ShardError::InvalidArgument("batch shape overflows usize".to_string())
        })?;
        let mut inputs = Vec::with_capacity(total);
        let mut targets = Vec::with_capacity(total);
        for window in windows {
            let sample = self.window(window.shard, window.start, context_length)?;
            inputs.extend_from_slice(&sample.inputs);
            targets.extend_from_slice(&sample.targets);
        }
        Ok(Batch {
            batch_size: windows.len(),
            context_length,
            inputs,
            targets,
        })
    }

    /// Build the deterministic fixed evaluation window iterator.
    ///
    /// Each shard yields starts `0, T, 2T, ...` while `start + T + 1` fits.
    /// The trailing tokens that cannot fill a complete `T + 1` window are
    /// intentionally excluded and documented by the iterator bounds.
    pub fn fixed_windows(&self, context_length: usize) -> Result<FixedWindows<'a>, ShardError> {
        if context_length == 0 {
            return Err(ShardError::InvalidArgument(
                "context_length must be at least 1".to_string(),
            ));
        }
        let context = u64::try_from(context_length).map_err(|_| {
            ShardError::InvalidArgument(format!(
                "context_length {context_length} does not fit in u64"
            ))
        })?;
        let has_any = self
            .manifest
            .shards
            .iter()
            .any(|shard| shard.tokens > context);
        if !has_any {
            return Err(ShardError::NoEligibleWindows {
                split: self.split.as_str().to_string(),
                context_length,
            });
        }
        Ok(FixedWindows {
            reader: *self,
            context,
            shard: 0,
            next_start: 0,
        })
    }

    fn shard_index_error(&self, shard: usize) -> ShardError {
        ShardError::ShardIndexOutOfBounds {
            split: self.split.as_str().to_string(),
            shard,
            shard_count: self.shards.len(),
        }
    }
}

/// Deterministic iterator over all fixed evaluation windows in shard order.
#[derive(Debug, Clone)]
pub struct FixedWindows<'a> {
    reader: SplitReader<'a>,
    context: u64,
    shard: usize,
    next_start: u64,
}

impl Iterator for FixedWindows<'_> {
    type Item = Window;

    fn next(&mut self) -> Option<Self::Item> {
        while self.shard < self.reader.manifest.shards.len() {
            let tokens = self.reader.manifest.shards[self.shard].tokens;
            if tokens > self.context {
                let max_start = tokens - self.context - 1;
                if self.next_start <= max_start {
                    let window = Window {
                        shard: self.shard,
                        start: self.next_start,
                    };
                    self.next_start += self.context;
                    return Some(window);
                }
            }
            self.shard += 1;
            self.next_start = 0;
        }
        None
    }
}

fn open_split(
    name: &str,
    split: &SplitManifest,
    directory: &Path,
    vocab_size: usize,
    verify_integrity: bool,
) -> Result<Vec<MappedShard>, ShardError> {
    let mut shards = Vec::with_capacity(split.shards.len());
    for entry in &split.shards {
        let path = directory.join(&entry.file);
        let mapped = open_shard(&path, entry, name, vocab_size, verify_integrity)?;
        shards.push(mapped);
    }
    Ok(shards)
}

fn open_shard(
    path: &Path,
    entry: &ShardEntry,
    split_name: &str,
    vocab_size: usize,
    verify_integrity: bool,
) -> Result<MappedShard, ShardError> {
    let file = File::open(path).map_err(|source| ShardError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let metadata = file.metadata().map_err(|source| ShardError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if !metadata.is_file() {
        return Err(ShardError::InvalidShard {
            path: path.to_path_buf(),
            message: format!(
                "split {split_name} shard {} is not a regular file",
                entry.index
            ),
        });
    }
    if metadata.len() != entry.bytes {
        return Err(ShardError::InvalidShard {
            path: path.to_path_buf(),
            message: format!(
                "file size {} does not match manifest bytes {} for split {split_name} shard {}",
                metadata.len(),
                entry.bytes,
                entry.index
            ),
        });
    }

    // SAFETY: The shard is opened read-only, its size was checked against the
    // validated manifest, and callers must not modify or truncate artifact
    // files while the mapping is alive. All access through the mapping is
    // read-only and bounds-checked by the shard reader.
    let map = unsafe { MmapOptions::new().map(&file) }.map_err(|source| ShardError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if map.len() as u64 != entry.bytes {
        return Err(ShardError::InvalidShard {
            path: path.to_path_buf(),
            message: format!(
                "mapped size {} does not match manifest bytes {}",
                map.len(),
                entry.bytes
            ),
        });
    }

    if verify_integrity {
        verify_checksum(&map, path, entry)?;
        verify_token_range(&map, path, vocab_size)?;
    }

    Ok(MappedShard {
        path: path.to_path_buf(),
        map,
        tokens: entry.tokens,
    })
}

fn verify_checksum(map: &[u8], path: &Path, entry: &ShardEntry) -> Result<(), ShardError> {
    let actual = hex::encode(Sha256::digest(map));
    if actual != entry.sha256 {
        return Err(ShardError::ChecksumMismatch {
            path: path.to_path_buf(),
            expected: entry.sha256.clone(),
            actual,
        });
    }
    Ok(())
}

fn verify_token_range(map: &[u8], path: &Path, vocab_size: usize) -> Result<(), ShardError> {
    if vocab_size >= 65_536 {
        return Ok(());
    }
    let (chunks, remainder) = map.as_chunks::<2>();
    if !remainder.is_empty() {
        return Err(ShardError::InvalidShard {
            path: path.to_path_buf(),
            message: format!(
                "shard byte length {} is not divisible by {TOKEN_BYTES_PER_ID}",
                map.len()
            ),
        });
    }
    for (position, chunk) in chunks.iter().enumerate() {
        let token = u16::from_le_bytes(*chunk);
        if usize::from(token) >= vocab_size {
            return Err(ShardError::InvalidTokenId {
                path: path.to_path_buf(),
                position: position as u64,
                id: u32::from(token),
                vocab_size,
            });
        }
    }
    Ok(())
}

/// Validate a manifest and all shard files without retaining mappings.
///
/// With `verify_integrity` enabled this checks file sizes, SHA-256 checksums,
/// and every token ID range. Otherwise only sizes and manifest consistency are
/// checked.
pub fn verify_processed_directory(
    directory: &Path,
    verify_integrity: bool,
) -> Result<ShardManifest, ShardError> {
    let manifest_path = directory.join(SHARD_MANIFEST_FILE);
    let manifest = ShardManifest::from_file(&manifest_path)?;
    let vocab_size = manifest.tokenizer.vocab_size;
    for (name, split) in manifest.named_splits() {
        for entry in &split.shards {
            let path = directory.join(&entry.file);
            let _mapped = open_shard(&path, entry, name, vocab_size, verify_integrity)?;
        }
    }
    Ok(manifest)
}
