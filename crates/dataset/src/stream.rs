//! Streaming reader for JSON arrays of TinyStories records.
//!
//! Records are decoded one at a time with `serde_json::Value` so record-level
//! schema problems can be counted and reported without aborting the whole scan.
//! Syntactically invalid JSON, a truncated file, or a non-array top level fails
//! with a clear error.

use std::fmt;
use std::io::{Read, Write};
use std::path::Path;

use serde::de::{self, Deserializer as _, SeqAccess, Visitor};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::error::DatasetError;

/// A structurally valid story record with its optional TinyStories metadata.
#[derive(Debug, Clone)]
pub struct StoryRecord {
    /// Decoded `story` text, unmodified.
    pub story: String,
    /// Optional `source` field (for example `GPT-4` or `GPT-3.5`).
    pub source: Option<String>,
    /// Whether an object-valued `instruction` field was present.
    pub has_instruction: bool,
    /// Whether a string-valued `summary` field was present.
    pub has_summary: bool,
    /// Top-level keys other than `story`, `instruction`, `summary`, `source`.
    pub unknown_fields: Vec<String>,
}

/// Result of validating one JSON record.
#[derive(Debug, Clone)]
pub enum RecordOutcome {
    /// Record has a string `story` and valid optional field types.
    Valid(StoryRecord),
    /// Record did not match the expected story-object schema.
    Malformed(String),
}

/// Stream every element of a JSON array from a reader.
///
/// `on_record` receives the zero-based record index and either a validated
/// record or a malformed-record reason. A non-zero callback error aborts the
/// scan and is returned unchanged.
pub fn stream_json_array<R, F>(path: &Path, reader: R, mut on_record: F) -> Result<(), DatasetError>
where
    R: Read,
    F: FnMut(u64, RecordOutcome) -> Result<(), DatasetError>,
{
    let mut deserializer = serde_json::Deserializer::from_reader(reader);
    let mut callback_error: Option<DatasetError> = None;
    let mut index: u64 = 0;
    let visitor = ArrayVisitor {
        path,
        index: &mut index,
        on_record: &mut on_record,
        callback_error: &mut callback_error,
    };
    let result = deserializer.deserialize_seq(visitor);
    if let Some(error) = callback_error {
        return Err(error);
    }
    match result {
        Ok(()) => {}
        Err(error) => return Err(json_error(path, &error)),
    }
    deserializer.end().map_err(|error| json_error(path, &error))
}

fn json_error(path: &Path, error: &serde_json::Error) -> DatasetError {
    DatasetError::InvalidJson {
        path: path.to_path_buf(),
        message: format!("{error} (line {}, column {})", error.line(), error.column()),
    }
}

struct ArrayVisitor<'a, F> {
    path: &'a Path,
    index: &'a mut u64,
    on_record: &'a mut F,
    callback_error: &'a mut Option<DatasetError>,
}

impl<'de, 'a, F> Visitor<'de> for ArrayVisitor<'a, F>
where
    F: FnMut(u64, RecordOutcome) -> Result<(), DatasetError>,
{
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "a JSON array of TinyStories objects")
    }

    fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        loop {
            let next = sequence.next_element::<Value>();
            let value = match next {
                Ok(Some(value)) => value,
                Ok(None) => break,
                Err(error) => return Err(error),
            };
            let record_index = *self.index;
            *self.index += 1;
            let outcome = validate_record(value);
            if let Err(error) = (self.on_record)(record_index, outcome) {
                *self.callback_error = Some(error);
                return Err(de::Error::custom(format_args!(
                    "record callback failed for {}",
                    self.path.display()
                )));
            }
        }
        Ok(())
    }
}

fn validate_record(value: Value) -> RecordOutcome {
    let Value::Object(object) = value else {
        return RecordOutcome::Malformed(format!(
            "record is {}, expected object",
            value_type_name(&value)
        ));
    };

    let story = match object.get("story") {
        None => return RecordOutcome::Malformed("missing required field `story`".to_string()),
        Some(Value::String(story)) => story.clone(),
        Some(other) => {
            return RecordOutcome::Malformed(format!(
                "field `story` must be a string, found {}",
                value_type_name(other)
            ));
        }
    };

    let source = match object.get("source") {
        None => None,
        Some(Value::String(source)) => Some(source.clone()),
        Some(other) => {
            return RecordOutcome::Malformed(format!(
                "field `source` must be a string, found {}",
                value_type_name(other)
            ));
        }
    };

    let has_summary = match object.get("summary") {
        None => false,
        Some(Value::String(_)) => true,
        Some(other) => {
            return RecordOutcome::Malformed(format!(
                "field `summary` must be a string, found {}",
                value_type_name(other)
            ));
        }
    };

    let has_instruction = match object.get("instruction") {
        None => false,
        Some(Value::Object(_)) => true,
        Some(other) => {
            return RecordOutcome::Malformed(format!(
                "field `instruction` must be an object, found {}",
                value_type_name(other)
            ));
        }
    };

    let mut unknown_fields = Vec::new();
    for key in object.keys() {
        if !matches!(key.as_str(), "story" | "source" | "summary" | "instruction") {
            unknown_fields.push(key.clone());
        }
    }
    unknown_fields.sort();

    RecordOutcome::Valid(StoryRecord {
        story,
        source,
        has_instruction,
        has_summary,
        unknown_fields,
    })
}

fn value_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// Read wrapper that hashes every byte returned to the caller.
pub struct HashingReader<R> {
    inner: R,
    hasher: Sha256,
    bytes: u64,
}

impl<R: Read> HashingReader<R> {
    /// Wrap a reader.
    pub fn new(inner: R) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
            bytes: 0,
        }
    }

    /// Drain any remaining bytes and return total bytes and SHA-256 digest.
    pub fn finish(mut self) -> std::io::Result<(u64, [u8; 32], R)> {
        std::io::copy(&mut self, &mut std::io::sink())?;
        let digest: [u8; 32] = self.hasher.finalize().into();
        Ok((self.bytes, digest, self.inner))
    }
}

impl<R: Read> Read for HashingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let read = self.inner.read(buf)?;
        self.hasher.update(&buf[..read]);
        self.bytes += read as u64;
        Ok(read)
    }
}

/// Write wrapper that hashes every byte written.
pub struct HashingWriter<W> {
    inner: W,
    hasher: Sha256,
    bytes: u64,
}

impl<W: Write> HashingWriter<W> {
    /// Wrap a writer.
    pub fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
            bytes: 0,
        }
    }

    /// Flush the writer and return bytes written, digest, and inner writer.
    pub fn finish(mut self) -> std::io::Result<(u64, [u8; 32], W)> {
        self.inner.flush()?;
        let digest: [u8; 32] = self.hasher.finalize().into();
        Ok((self.bytes, digest, self.inner))
    }
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let written = self.inner.write(buf)?;
        self.hasher.update(&buf[..written]);
        self.bytes += written as u64;
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// SHA-256 of a story string, used for duplicate and holdout grouping.
pub fn story_digest(story: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(story.as_bytes());
    hasher.finalize().into()
}
