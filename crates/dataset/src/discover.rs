//! Discover the concrete files of a local TinyStories dataset.

use std::fs;
use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::error::DatasetError;

/// Kind of supported local dataset layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    /// A directory of `dataNN.json` files, as shipped in `TinyStories_all_data`.
    TinyStoriesAllDataDirectory,
    /// A single JSON file containing an array of story objects.
    JsonArrayFile,
}

impl SourceKind {
    /// Stable human-readable description used in reports.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TinyStoriesAllDataDirectory => "tiny_stories_all_data_directory",
            Self::JsonArrayFile => "json_array_file",
        }
    }
}

/// A resolved dataset source ready for streaming.
#[derive(Debug, Clone)]
pub struct SourceLayout {
    /// Path originally requested by the caller.
    pub requested_path: PathBuf,
    /// Directory or file that actually contains the JSON data.
    pub data_path: PathBuf,
    /// Detected layout kind.
    pub kind: SourceKind,
    /// Ordered input files (natural numeric order for `dataNN.json`).
    pub files: Vec<PathBuf>,
    /// Optional sibling `.tar.gz` archive observed next to the data directory.
    pub sibling_archive: Option<ArchiveInfo>,
}

/// Metadata for an unmodified sibling archive, if present.
#[derive(Debug, Clone, Serialize)]
pub struct ArchiveInfo {
    /// File name only; no absolute machine path.
    pub name: String,
    /// Size in bytes.
    pub bytes: u64,
    /// The archive was not extracted, modified, or used directly as input.
    pub used_as_input: bool,
}

/// Locate and validate a local TinyStories dataset without modifying it.
///
/// Accepts either a directory containing `dataNN.json` files, a parent
/// directory with exactly one such subdirectory (for example `tinystories/`
/// containing `TinyStories_all_data/`), or a single JSON array file.
pub fn discover_source(source: &Path) -> Result<SourceLayout, DatasetError> {
    let metadata = fs::metadata(source).map_err(|e| DatasetError::Io {
        path: source.to_path_buf(),
        source: e,
    })?;

    if metadata.is_file() {
        require_json_extension(source)?;
        return Ok(SourceLayout {
            requested_path: source.to_path_buf(),
            data_path: source.to_path_buf(),
            kind: SourceKind::JsonArrayFile,
            files: vec![source.to_path_buf()],
            sibling_archive: None,
        });
    }

    if !metadata.is_dir() {
        return Err(DatasetError::Unsupported {
            path: source.to_path_buf(),
            reason: "path is neither a regular file nor a directory".to_string(),
        });
    }

    let direct = find_data_files(source)?;
    let (data_path, files) = if direct.is_empty() {
        let mut candidates = Vec::new();
        let entries = fs::read_dir(source).map_err(|e| DatasetError::Io {
            path: source.to_path_buf(),
            source: e,
        })?;
        for entry in entries {
            let entry = entry.map_err(|e| DatasetError::Io {
                path: source.to_path_buf(),
                source: e,
            })?;
            let path = entry.path();
            if path.is_dir() {
                let found = find_data_files(&path)?;
                if !found.is_empty() {
                    candidates.push((path, found));
                }
            }
        }
        match candidates.len() {
            0 => {
                return Err(DatasetError::Unsupported {
                    path: source.to_path_buf(),
                    reason: "no dataNN.json files found directly or in a single subdirectory"
                        .to_string(),
                });
            }
            1 => candidates.remove(0),
            n => {
                return Err(DatasetError::Unsupported {
                    path: source.to_path_buf(),
                    reason: format!(
                        "ambiguous dataset root: {n} subdirectories contain dataNN.json files"
                    ),
                });
            }
        }
    } else {
        (source.to_path_buf(), direct)
    };

    if !data_path.is_dir() {
        return Err(DatasetError::Unsupported {
            path: data_path,
            reason: "resolved dataset data path is not a directory".to_string(),
        });
    }

    for file in &files {
        require_json_extension(file)?;
    }

    let sibling_archive = find_sibling_archive(&data_path)?;

    Ok(SourceLayout {
        requested_path: source.to_path_buf(),
        data_path,
        kind: SourceKind::TinyStoriesAllDataDirectory,
        files,
        sibling_archive,
    })
}

fn require_json_extension(path: &Path) -> Result<(), DatasetError> {
    if path.extension().and_then(|e| e.to_str()) == Some("json") {
        Ok(())
    } else {
        Err(DatasetError::Unsupported {
            path: path.to_path_buf(),
            reason: "only JSON array inputs (.json) are supported".to_string(),
        })
    }
}

fn find_data_files(dir: &Path) -> Result<Vec<PathBuf>, DatasetError> {
    let entries = fs::read_dir(dir).map_err(|e| DatasetError::Io {
        path: dir.to_path_buf(),
        source: e,
    })?;
    let mut numbered = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| DatasetError::Io {
            path: dir.to_path_buf(),
            source: e,
        })?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if let Some(index) = data_file_index(name) {
            numbered.push((index, name.to_string(), path));
        }
    }
    numbered.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    // Reject ambiguous numeric collisions such as data1.json and data01.json.
    for pair in numbered.windows(2) {
        if pair[0].0 == pair[1].0 {
            return Err(DatasetError::Unsupported {
                path: dir.to_path_buf(),
                reason: format!(
                    "duplicate data file index {}: {} and {}",
                    pair[0].0, pair[0].1, pair[1].1
                ),
            });
        }
    }
    Ok(numbered.into_iter().map(|(_, _, path)| path).collect())
}

/// Parse `data<digits>.json` into its numeric index.
fn data_file_index(name: &str) -> Option<u64> {
    let rest = name.strip_prefix("data")?.strip_suffix(".json")?;
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    rest.parse::<u64>().ok()
}

fn find_sibling_archive(data_path: &Path) -> Result<Option<ArchiveInfo>, DatasetError> {
    let Some(parent) = data_path.parent() else {
        return Ok(None);
    };
    let Some(dir_name) = data_path.file_name().and_then(|n| n.to_str()) else {
        return Ok(None);
    };
    let expected = format!("{dir_name}.tar.gz");
    let candidate = parent.join(&expected);
    match fs::metadata(&candidate) {
        Ok(meta) if meta.is_file() => Ok(Some(ArchiveInfo {
            name: expected,
            bytes: meta.len(),
            used_as_input: false,
        })),
        Ok(_) => Ok(None),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(DatasetError::Io {
            path: candidate,
            source: e,
        }),
    }
}

/// Return a path suitable for display in reports: relative file name for
/// files inside the resolved source, otherwise the path as supplied.
pub fn relative_file_name(path: &Path, base: &Path) -> String {
    if let Ok(relative) = path.strip_prefix(base)
        && !relative.as_os_str().is_empty()
    {
        return relative.to_string_lossy().replace('\\', "/");
    }
    if let Some(name) = path.file_name() {
        return name.to_string_lossy().to_string();
    }
    path.to_string_lossy().replace('\\', "/")
}
