//! Strict streaming parser for Phase 1 normalized story JSONL files.

use std::path::Path;

use serde::Deserialize;

use crate::error::TokenizerError;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StoryLine {
    story: String,
}

/// Remove a trailing LF or CRLF from a raw input line.
pub(crate) fn strip_line_ending(line: &[u8]) -> &[u8] {
    let line = line.strip_suffix(b"\n").unwrap_or(line);
    line.strip_suffix(b"\r").unwrap_or(line)
}

/// Parse one `{"story": "..."}` JSONL line, rejecting malformed or empty stories.
///
/// `raw_line` may include a trailing LF or CRLF line ending. The story text is
/// returned unchanged.
pub fn parse_story_line(
    path: &Path,
    line_number: u64,
    raw_line: &[u8],
) -> Result<String, TokenizerError> {
    let line = strip_line_ending(raw_line);
    if line.is_empty() {
        return Err(TokenizerError::InvalidJsonLine {
            path: path.to_path_buf(),
            line: line_number,
            message: "empty line".to_string(),
        });
    }
    let parsed: StoryLine =
        serde_json::from_slice(line).map_err(|error| TokenizerError::InvalidJsonLine {
            path: path.to_path_buf(),
            line: line_number,
            message: format!("{error} (column {})", error.column()),
        })?;
    if parsed.story.is_empty() {
        return Err(TokenizerError::InvalidRecord {
            path: path.to_path_buf(),
            line: line_number,
            message: "`story` is the empty string".to_string(),
        });
    }
    Ok(parsed.story)
}
