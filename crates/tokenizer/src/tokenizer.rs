//! Loading, validating, encoding, and decoding the saved tokenizer artifact.

use std::collections::BTreeMap;
use std::path::Path;

use tokenizers::{
    DecodeStream, DecoderWrapper, ModelWrapper, NormalizerWrapper, PostProcessorWrapper,
    PreTokenizerWrapper, Tokenizer,
};

use crate::error::TokenizerError;
use crate::metadata::SPECIAL_TOKENS;

/// Options controlling special-token insertion around encoded text.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EncodeOptions {
    /// Insert the artifact's `<bos>` token ID before encoded IDs.
    pub add_bos: bool,
    /// Append the artifact's `<eos>` token ID after encoded IDs.
    pub add_eos: bool,
}

/// Detailed encoding result used by CLIs and diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedText {
    /// Token IDs produced by the tokenizer.
    pub ids: Vec<u32>,
    /// Token strings corresponding to each ID.
    pub tokens: Vec<String>,
}

/// A validated tokenizer loaded from `tokenizer.json`.
#[derive(Debug, Clone)]
pub struct LoadedTokenizer {
    tokenizer: Tokenizer,
    special_tokens: BTreeMap<String, u32>,
    bos_token_id: u32,
    eos_token_id: u32,
    unk_token_id: u32,
    vocab_size: usize,
}

impl LoadedTokenizer {
    /// Load and validate a tokenizer file against the project special-token contract.
    pub fn from_file(path: &Path) -> Result<Self, TokenizerError> {
        let tokenizer = Tokenizer::from_file(path).map_err(|error| TokenizerError::Library {
            context: format!("loading tokenizer {}", path.display()),
            message: error.to_string(),
        })?;
        Self::from_tokenizer(tokenizer, path)
    }

    /// Wrap an in-memory tokenizer after validating required special tokens.
    pub fn from_tokenizer(tokenizer: Tokenizer, path: &Path) -> Result<Self, TokenizerError> {
        let vocab_size = tokenizer.get_vocab_size(true);
        let mut special_tokens = BTreeMap::new();
        for token in SPECIAL_TOKENS {
            let id =
                tokenizer
                    .token_to_id(token)
                    .ok_or_else(|| TokenizerError::InvalidTokenizer {
                        path: path.to_path_buf(),
                        message: format!("missing required special token {token}"),
                    })?;
            special_tokens.insert(token.to_string(), id);
        }
        let unk_token_id = special_tokens["<unk>"];
        let bos_token_id = special_tokens["<bos>"];
        let eos_token_id = special_tokens["<eos>"];
        Ok(Self {
            tokenizer,
            special_tokens,
            bos_token_id,
            eos_token_id,
            unk_token_id,
            vocab_size,
        })
    }

    /// Actual special-token name to ID mapping read from the loaded artifact.
    pub fn special_tokens(&self) -> &BTreeMap<String, u32> {
        &self.special_tokens
    }

    /// Actual `<unk>` token ID read from the loaded artifact.
    pub fn unk_token_id(&self) -> u32 {
        self.unk_token_id
    }

    /// Actual `<eos>` token ID read from the loaded artifact.
    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    /// Complete token-string to ID vocabulary mapping read from the loaded artifact.
    pub fn vocabulary(&self) -> BTreeMap<String, u32> {
        self.tokenizer.get_vocab(true).into_iter().collect()
    }

    /// Vocabulary size including added special tokens.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Look up a token string by ID.
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.tokenizer.id_to_token(id)
    }

    /// Look up a token ID by string.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.token_to_id(token)
    }

    /// Number of raw UTF-8 data bytes represented by one token ID.
    ///
    /// The byte-level BPE artifact stores merge tokens as GPT-2 byte-level
    /// Unicode strings, which can split a multi-byte UTF-8 character across
    /// tokens. This inverts that display mapping to count the underlying
    /// bytes actually encoded by the token without requiring UTF-8 validity of
    /// an individual token. Project special tokens contribute zero bytes.
    pub fn token_byte_len(&self, id: u32) -> Result<usize, TokenizerError> {
        if self.special_tokens.values().any(|&special| special == id) {
            return Ok(0);
        }
        let token = self.id_to_token(id).ok_or(TokenizerError::InvalidTokenId {
            position: 0,
            id,
            vocab_size: self.vocab_size,
        })?;
        let mut bytes = 0usize;
        for character in token.chars() {
            if byte_level_byte(character).is_none() {
                return Err(TokenizerError::Library {
                    context: format!("measuring raw bytes of token id {id}"),
                    message: format!(
                        "token string {token:?} contains non-byte-level character {character:?}"
                    ),
                });
            }
            bytes += 1;
        }
        Ok(bytes)
    }

    /// Access the underlying Hugging Face tokenizer for read-only inspection.
    pub fn inner(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Encode text to token IDs, optionally inserting BOS/EOS from the artifact.
    pub fn encode(
        &self,
        text: &str,
        options: EncodeOptions,
    ) -> Result<EncodedText, TokenizerError> {
        let encoding =
            self.tokenizer
                .encode(text, false)
                .map_err(|error| TokenizerError::Library {
                    context: "encoding text".to_string(),
                    message: error.to_string(),
                })?;
        let mut ids = encoding.get_ids().to_vec();
        let mut tokens = encoding.get_tokens().to_vec();
        if options.add_bos {
            ids.insert(0, self.bos_token_id);
            tokens.insert(0, "<bos>".to_string());
        }
        if options.add_eos {
            ids.push(self.eos_token_id);
            tokens.push("<eos>".to_string());
        }
        Ok(EncodedText { ids, tokens })
    }

    /// Encode text to token IDs without special wrapping.
    ///
    /// This avoids constructing token strings when only IDs are needed.
    pub fn encode_ids(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let encoding =
            self.tokenizer
                .encode(text, false)
                .map_err(|error| TokenizerError::Library {
                    context: "encoding text".to_string(),
                    message: error.to_string(),
                })?;
        Ok(encoding.get_ids().to_vec())
    }

    /// Start an incremental decoder that buffers incomplete UTF-8 token bytes.
    ///
    /// Each call to [`LoadedDecodeStream::step`] returns only newly decodable
    /// text, preserving decoder state across tokens. This is suitable for
    /// streaming generated token IDs to an output sink.
    pub fn decode_stream(&self, skip_special_tokens: bool) -> LoadedDecodeStream<'_> {
        LoadedDecodeStream {
            tokenizer: &self.tokenizer,
            inner: self.tokenizer.decode_stream(skip_special_tokens),
            vocab_size: self.vocab_size,
            position: 0,
        }
    }

    /// Validate IDs and decode them back to text.
    ///
    /// Out-of-range token IDs are rejected before calling the decoder.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, TokenizerError> {
        for (position, &id) in ids.iter().enumerate() {
            if self.tokenizer.id_to_token(id).is_none() {
                return Err(TokenizerError::InvalidTokenId {
                    position,
                    id,
                    vocab_size: self.vocab_size,
                });
            }
        }
        self.tokenizer
            .decode(ids, skip_special_tokens)
            .map_err(|error| TokenizerError::Library {
                context: "decoding token ids".to_string(),
                message: error.to_string(),
            })
    }
}

/// Whether a byte is mapped to its identical Unicode scalar in GPT-2 byte-level
/// encoding. All other bytes are remapped to scalar values starting at 256.
fn printable_byte_level(byte: u16) -> bool {
    matches!(byte, 33..=126 | 161..=172 | 174..=255)
}

/// Invert the GPT-2 byte-level Unicode mapping for one token-string character.
fn byte_level_byte(character: char) -> Option<u8> {
    let scalar = character as u32;
    if scalar <= 255 && printable_byte_level(scalar as u16) {
        return Some(scalar as u8);
    }
    if scalar >= 256 {
        let target = (scalar - 256) as usize;
        let mut index = 0usize;
        for byte in 0..=255u16 {
            if !printable_byte_level(byte) {
                if index == target {
                    return Some(byte as u8);
                }
                index += 1;
            }
        }
    }
    None
}

/// Stateful incremental text decoder for a validated tokenizer.
///
/// Byte-level BPE tokens can contain partial UTF-8 bytes. This wrapper buffers
/// those bytes until a complete string can be emitted and validates every ID.
pub struct LoadedDecodeStream<'a> {
    tokenizer: &'a Tokenizer,
    inner: DecodeStream<
        'a,
        ModelWrapper,
        NormalizerWrapper,
        PreTokenizerWrapper,
        PostProcessorWrapper,
        DecoderWrapper,
    >,
    vocab_size: usize,
    position: usize,
}

impl LoadedDecodeStream<'_> {
    /// Feed one token ID and return newly decoded text, if enough bytes are available.
    pub fn step(&mut self, id: u32) -> Result<Option<String>, TokenizerError> {
        if self.tokenizer.id_to_token(id).is_none() {
            return Err(TokenizerError::InvalidTokenId {
                position: self.position,
                id,
                vocab_size: self.vocab_size,
            });
        }
        self.position += 1;
        self.inner
            .step(id)
            .map_err(|error| TokenizerError::Library {
                context: format!("decoding token id {id} in stream"),
                message: error.to_string(),
            })
    }
}
