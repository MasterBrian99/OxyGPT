//! External subjective assessment schema and explicit missing-value reporting.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::context::sha256_file;
use crate::prompts::{Prompt, PromptSuite};

/// Version of the optional assessment input file schema.
pub const ASSESSMENT_FORMAT_VERSION: u32 = 1;

/// Dimensions every complete qualitative assessment records.
pub const REQUIRED_DIMENSIONS: [&str; 5] = [
    "repetition",
    "grammar",
    "character_consistency",
    "creativity",
    "appropriate_endings",
];

/// One subjective dimension rating and its supporting notes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DimensionAssessment {
    /// Subjective integer rating from 1 (weak) to 5 (strong).
    pub rating: u8,
    /// Non-empty supporting observation for this dimension.
    pub notes: String,
}

/// Optional per-prompt subjective dimension observations.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Dimensions {
    /// Absence of verbatim or near-verbatim loops (1 = pervasive, 5 = none).
    pub repetition: Option<DimensionAssessment>,
    /// Grammar and sentence fluency (1 = largely broken, 5 = grammatical).
    pub grammar: Option<DimensionAssessment>,
    /// Consistency of names, characters, and objects (1 = inconsistent, 5 = consistent).
    pub character_consistency: Option<DimensionAssessment>,
    /// Imaginative simple-story content (1 = none, 5 = engaging).
    pub creativity: Option<DimensionAssessment>,
    /// Whether the story reaches a clear appropriate ending within budget.
    pub appropriate_endings: Option<DimensionAssessment>,
}

impl Dimensions {
    /// Convert to a deterministic output map containing every required key.
    pub fn to_map(&self) -> BTreeMap<String, Option<DimensionAssessment>> {
        BTreeMap::from([
            ("repetition".to_string(), self.repetition.clone()),
            ("grammar".to_string(), self.grammar.clone()),
            (
                "character_consistency".to_string(),
                self.character_consistency.clone(),
            ),
            ("creativity".to_string(), self.creativity.clone()),
            (
                "appropriate_endings".to_string(),
                self.appropriate_endings.clone(),
            ),
        ])
    }

    /// List required dimension names that are absent.
    pub fn missing(&self) -> Vec<String> {
        self.to_map()
            .into_iter()
            .filter_map(|(name, value)| value.is_none().then_some(name))
            .collect()
    }
}

/// Subjective assessment for one prompt in a suite.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromptAssessment {
    /// Must match a prompt identifier in the evaluated suite.
    pub prompt_id: String,
    /// Optional overall observation.
    #[serde(default)]
    pub notes: Option<String>,
    /// Per-dimension subjective ratings; omitted dimensions remain unassessed.
    #[serde(default)]
    pub dimensions: Dimensions,
}

/// Optional external assessment file; never produced automatically by the tool.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssessmentFile {
    /// Assessment schema version.
    pub format_version: u32,
    /// Must be `true`; marks these observations as subjective.
    pub subjective: bool,
    /// Non-empty identity of the assessor.
    pub assessor: String,
    /// Optional description of how observations were produced.
    #[serde(default)]
    pub method: Option<String>,
    /// Optional date or timestamp supplied by the assessor.
    #[serde(default)]
    pub assessed_at: Option<String>,
    /// Per-prompt subjective observations.
    pub assessments: Vec<PromptAssessment>,
}

impl AssessmentFile {
    /// Read and structurally validate an assessment file.
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("reading assessment file {}", path.display()))?;
        let assessment: Self = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing assessment file {}", path.display()))?;
        assessment.validate()?;
        Ok(assessment)
    }

    /// Validate version, subjective marker, ratings, and required non-empty text.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.format_version == ASSESSMENT_FORMAT_VERSION,
            "unsupported assessment format_version {} (expected {})",
            self.format_version,
            ASSESSMENT_FORMAT_VERSION
        );
        ensure!(
            self.subjective,
            "assessment file must set subjective = true"
        );
        ensure!(
            !self.assessor.trim().is_empty(),
            "assessment assessor must not be empty"
        );
        if let Some(method) = &self.method {
            ensure!(
                !method.trim().is_empty(),
                "assessment method must not be empty"
            );
        }
        if let Some(assessed_at) = &self.assessed_at {
            ensure!(
                !assessed_at.trim().is_empty(),
                "assessment assessed_at must not be empty"
            );
        }
        let mut seen = std::collections::BTreeSet::new();
        for assessment in &self.assessments {
            ensure!(
                !assessment.prompt_id.trim().is_empty(),
                "assessment prompt_id must not be empty"
            );
            ensure!(
                seen.insert(assessment.prompt_id.as_str()),
                "duplicate assessment for prompt {:?}",
                assessment.prompt_id
            );
            if let Some(notes) = &assessment.notes {
                ensure!(
                    !notes.trim().is_empty(),
                    "assessment notes for prompt {:?} must not be empty when present",
                    assessment.prompt_id
                );
            }
            for (name, value) in assessment.dimensions.to_map() {
                if let Some(value) = value {
                    ensure!(
                        (1..=5).contains(&value.rating),
                        "assessment {}.{name} rating {} must be in 1..=5",
                        assessment.prompt_id,
                        value.rating
                    );
                    ensure!(
                        !value.notes.trim().is_empty(),
                        "assessment {}.{name} notes must not be empty",
                        assessment.prompt_id
                    );
                }
            }
        }
        Ok(())
    }
}

/// Identity of an assessment file included in a report.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssessmentIdentity {
    /// Path supplied to the CLI.
    pub path: String,
    /// SHA-256 of the assessment file bytes.
    pub sha256: String,
}

impl AssessmentIdentity {
    /// Build an identity record for an assessment file.
    pub fn from_file(path: &Path) -> Result<Self> {
        Ok(Self {
            path: path.to_string_lossy().to_string(),
            sha256: sha256_file(path)
                .with_context(|| format!("hashing assessment file {}", path.display()))?,
        })
    }
}

/// Serialized assessment for one prompt, with all required dimension keys present.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptAssessmentOut {
    /// Prompt identifier.
    pub prompt_id: String,
    /// Always `true`; these observations are subjective.
    pub subjective: bool,
    /// Optional overall observation.
    pub notes: Option<String>,
    /// All required dimensions; unassessed entries are explicit JSON `null`.
    pub dimensions: BTreeMap<String, Option<DimensionAssessment>>,
    /// Required dimension names missing for this prompt.
    pub missing_dimensions: Vec<String>,
}

/// Missing dimensions for one assessed prompt.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MissingDimensions {
    /// Prompt identifier.
    pub prompt_id: String,
    /// Required dimensions not assessed for this prompt.
    pub dimensions: Vec<String>,
}

/// Explicit qualitative section attached to a prompt-suite report.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QualitativeReport {
    /// Always `true`; qualitative ratings are subjective observations.
    pub subjective: bool,
    /// `not_assessed`, `partially_assessed`, or `assessed`.
    pub status: String,
    /// Explanation of how missing and subjective data are handled.
    pub note: String,
    /// Required dimension names in canonical order.
    pub required_dimensions: Vec<String>,
    /// Supplied assessment file identity, if any.
    pub assessment_file: Option<AssessmentIdentity>,
    /// Assessor identity from the assessment file, if supplied.
    pub assessor: Option<String>,
    /// Assessment method from the assessment file, if supplied.
    pub method: Option<String>,
    /// Assessment timestamp from the assessment file, if supplied.
    pub assessed_at: Option<String>,
    /// Supplied subjective assessments in suite order.
    pub assessments: Vec<PromptAssessmentOut>,
    /// Suite prompt identifiers with no supplied assessment.
    pub missing_prompt_ids: Vec<String>,
    /// Assessed prompts with one or more missing dimensions.
    pub missing_dimensions: Vec<MissingDimensions>,
}

/// Merge an optional external assessment file with suite results.
///
/// The function never invents ratings. Unsupplied prompts or dimensions are
/// listed explicitly and represented as missing/null so downstream summaries
/// cannot mistake them for measured quality.
pub fn build_qualitative_report(
    suite: &PromptSuite,
    identity: Option<AssessmentIdentity>,
    assessment: Option<&AssessmentFile>,
) -> Result<QualitativeReport> {
    let mut assessments_out = Vec::new();
    let mut missing_prompt_ids = Vec::new();
    let mut missing_dimensions = Vec::new();
    let note = "Subjective qualitative ratings are supplied externally and never inferred \
                or fabricated by this tool; unsupplied prompts and dimensions are listed explicitly."
        .to_string();

    let Some(assessment) = assessment else {
        return Ok(QualitativeReport {
            subjective: true,
            status: "not_assessed".to_string(),
            note,
            required_dimensions: REQUIRED_DIMENSIONS
                .iter()
                .map(|dimension| dimension.to_string())
                .collect(),
            assessment_file: identity,
            assessor: None,
            method: None,
            assessed_at: None,
            assessments: Vec::new(),
            missing_prompt_ids: suite
                .prompts
                .iter()
                .map(|prompt| prompt.id.clone())
                .collect(),
            missing_dimensions,
        });
    };
    assessment.validate()?;
    let known: std::collections::BTreeSet<&str> = suite
        .prompts
        .iter()
        .map(|prompt| prompt.id.as_str())
        .collect();
    for item in &assessment.assessments {
        ensure!(
            known.contains(item.prompt_id.as_str()),
            "assessment references unknown prompt id {:?}",
            item.prompt_id
        );
    }
    let by_id: BTreeMap<&str, &PromptAssessment> = assessment
        .assessments
        .iter()
        .map(|item| (item.prompt_id.as_str(), item))
        .collect();
    for prompt in &suite.prompts {
        let Some(item) = by_id.get(prompt.id.as_str()) else {
            missing_prompt_ids.push(prompt.id.clone());
            continue;
        };
        let dimensions = item.dimensions.to_map();
        let missing = item.dimensions.missing();
        if !missing.is_empty() {
            missing_dimensions.push(MissingDimensions {
                prompt_id: prompt.id.clone(),
                dimensions: missing.clone(),
            });
        }
        assessments_out.push(PromptAssessmentOut {
            prompt_id: prompt.id.clone(),
            subjective: true,
            notes: item.notes.clone(),
            dimensions,
            missing_dimensions: missing,
        });
    }
    let status = if assessments_out.is_empty() {
        "not_assessed"
    } else if missing_prompt_ids.is_empty() && missing_dimensions.is_empty() {
        "assessed"
    } else {
        "partially_assessed"
    };
    Ok(QualitativeReport {
        subjective: true,
        status: status.to_string(),
        note,
        required_dimensions: REQUIRED_DIMENSIONS
            .iter()
            .map(|dimension| dimension.to_string())
            .collect(),
        assessment_file: identity,
        assessor: Some(assessment.assessor.clone()),
        method: assessment.method.clone(),
        assessed_at: assessment.assessed_at.clone(),
        assessments: assessments_out,
        missing_prompt_ids,
        missing_dimensions,
    })
}

/// Return the canonical dimension order used in documentation and tests.
pub fn required_dimensions() -> Vec<&'static str> {
    REQUIRED_DIMENSIONS.to_vec()
}

/// Helper used by tests to build a fully assessed example from a suite.
pub fn example_assessment(
    suite: &PromptSuite,
    assessor: &str,
    rating: u8,
) -> Result<AssessmentFile> {
    let assessment = AssessmentFile {
        format_version: ASSESSMENT_FORMAT_VERSION,
        subjective: true,
        assessor: assessor.to_string(),
        method: Some("visible fixture assessment".to_string()),
        assessed_at: Some("2026-12-23".to_string()),
        assessments: suite
            .prompts
            .iter()
            .map(|Prompt { id, .. }| PromptAssessment {
                prompt_id: id.clone(),
                notes: Some("fixture note".to_string()),
                dimensions: Dimensions {
                    repetition: Some(DimensionAssessment {
                        rating,
                        notes: "fixture repetition".to_string(),
                    }),
                    grammar: Some(DimensionAssessment {
                        rating,
                        notes: "fixture grammar".to_string(),
                    }),
                    character_consistency: Some(DimensionAssessment {
                        rating,
                        notes: "fixture consistency".to_string(),
                    }),
                    creativity: Some(DimensionAssessment {
                        rating,
                        notes: "fixture creativity".to_string(),
                    }),
                    appropriate_endings: Some(DimensionAssessment {
                        rating,
                        notes: "fixture endings".to_string(),
                    }),
                },
            })
            .collect(),
    };
    assessment.validate()?;
    Ok(assessment)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompts::Prompt;

    fn suite() -> PromptSuite {
        PromptSuite {
            format_version: 1,
            suite: "unit".into(),
            prompts: vec![
                Prompt {
                    id: "a".into(),
                    text: "Alpha".into(),
                },
                Prompt {
                    id: "b".into(),
                    text: "Beta".into(),
                },
            ],
        }
    }

    #[test]
    fn reports_missing_assessment_without_fabricating_values() {
        let suite = suite();
        let report = build_qualitative_report(&suite, None, None).unwrap();
        assert_eq!(report.status, "not_assessed");
        assert!(report.assessments.is_empty());
        assert_eq!(report.missing_prompt_ids, vec!["a", "b"]);
        assert!(report.assessment_file.is_none());
        assert_eq!(report.required_dimensions.len(), 5);
    }

    #[test]
    fn partial_and_full_assessments_mark_missing_entries() {
        let suite = suite();
        let partial = AssessmentFile {
            format_version: 1,
            subjective: true,
            assessor: "tester".into(),
            method: None,
            assessed_at: None,
            assessments: vec![PromptAssessment {
                prompt_id: "a".into(),
                notes: None,
                dimensions: Dimensions {
                    repetition: Some(DimensionAssessment {
                        rating: 4,
                        notes: "rare repetition".into(),
                    }),
                    ..Default::default()
                },
            }],
        };
        partial.validate().unwrap();
        let report = build_qualitative_report(&suite, None, Some(&partial)).unwrap();
        assert_eq!(report.status, "partially_assessed");
        assert_eq!(report.missing_prompt_ids, vec!["b"]);
        assert_eq!(report.assessments.len(), 1);
        let first = &report.assessments[0];
        assert_eq!(first.prompt_id, "a");
        assert!(first.dimensions["repetition"].is_some());
        assert!(first.dimensions["grammar"].is_none());
        assert_eq!(first.missing_dimensions.len(), 4);
        assert_eq!(report.missing_dimensions.len(), 1);
        assert_eq!(report.missing_dimensions[0].prompt_id, "a");

        let full = example_assessment(&suite, "tester", 3).unwrap();
        let report = build_qualitative_report(&suite, None, Some(&full)).unwrap();
        assert_eq!(report.status, "assessed");
        assert!(report.missing_prompt_ids.is_empty());
        assert!(report.missing_dimensions.is_empty());
        assert_eq!(report.assessments.len(), 2);
        assert!(report.assessments.iter().all(|item| {
            REQUIRED_DIMENSIONS
                .iter()
                .all(|dimension| item.dimensions[*dimension].is_some())
        }));
    }

    #[test]
    fn rejects_invalid_assessment_contracts() {
        let suite = suite();
        let base = example_assessment(&suite, "tester", 3).unwrap();

        let mut not_subjective = base.clone();
        not_subjective.subjective = false;
        assert!(not_subjective.validate().is_err());

        let mut bad_rating = base.clone();
        bad_rating.assessments[0]
            .dimensions
            .grammar
            .as_mut()
            .unwrap()
            .rating = 6;
        assert!(bad_rating.validate().is_err());

        let mut empty_notes = base.clone();
        empty_notes.assessments[0]
            .dimensions
            .repetition
            .as_mut()
            .unwrap()
            .notes = " ".into();
        assert!(empty_notes.validate().is_err());

        let mut empty_assessor = base.clone();
        empty_assessor.assessor = " ".into();
        assert!(empty_assessor.validate().is_err());

        let mut unknown_prompt = base.clone();
        unknown_prompt.assessments[0].prompt_id = "missing".into();
        assert!(build_qualitative_report(&suite, None, Some(&unknown_prompt)).is_err());

        let mut duplicate = base;
        duplicate.assessments.push(duplicate.assessments[0].clone());
        assert!(duplicate.validate().is_err());

        let unknown_dimension: Result<Dimensions> =
            serde_json::from_str(r#"{"grammar":{"rating":3,"notes":"ok"},"humor":null}"#)
                .map_err(Into::into);
        assert!(unknown_dimension.is_err());
    }

    #[test]
    fn assessment_json_round_trips_with_explicit_null_missing_dimensions() {
        let suite = suite();
        let full = example_assessment(&suite, "tester", 5).unwrap();
        let json = serde_json::to_string(&full).unwrap();
        let parsed: AssessmentFile = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, full);
        let report = build_qualitative_report(&suite, None, Some(&parsed)).unwrap();
        let value = serde_json::to_value(&report).unwrap();
        for assessment in value["assessments"].as_array().unwrap() {
            for dimension in REQUIRED_DIMENSIONS {
                assert!(assessment["dimensions"].get(dimension).is_some());
            }
        }
    }
}
