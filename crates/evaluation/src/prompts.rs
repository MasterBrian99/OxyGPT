//! Fixed prompt suite loading, sampling settings, and deterministic prompt runs.

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use oxygpt_inference::{GenerateOptions, generate_streaming};
use oxygpt_model::Decoder;
use oxygpt_tokenizer::LoadedTokenizer;
use serde::{Deserialize, Serialize};

use crate::context::{BackendInfo, HardwareInfo, MemoryInfo, sha256_file};
use crate::heldout::{EVALUATION_TOOL, HELDOUT_REPORT_FORMAT_VERSION};
use crate::identity::BundleIdentity;
use crate::qualitative::QualitativeReport;

/// Version of the fixed prompt suite file schema.
pub const PROMPT_SUITE_FORMAT_VERSION: u32 = 1;

/// One fixed prompt in a reproducible assessment suite.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Prompt {
    /// Stable identifier used to attach assessments.
    pub id: String,
    /// Prompt text encoded with the bundle tokenizer.
    pub text: String,
}

/// Fixed prompt suite loaded from a versioned JSON file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromptSuite {
    /// Suite schema version.
    pub format_version: u32,
    /// Suite name recorded in reports.
    pub suite: String,
    /// Ordered prompts evaluated in the suite.
    pub prompts: Vec<Prompt>,
}

impl PromptSuite {
    /// Read and validate a fixed prompt suite file.
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("reading prompt suite {}", path.display()))?;
        let suite: Self = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing prompt suite {}", path.display()))?;
        suite.validate()?;
        Ok(suite)
    }

    /// Validate version, names, and uniqueness before running or accepting assessments.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.format_version == PROMPT_SUITE_FORMAT_VERSION,
            "unsupported prompt suite format_version {} (expected {})",
            self.format_version,
            PROMPT_SUITE_FORMAT_VERSION
        );
        ensure!(
            !self.suite.trim().is_empty(),
            "prompt suite name must not be empty"
        );
        ensure!(
            !self.prompts.is_empty(),
            "prompt suite must contain at least one prompt"
        );
        let mut seen = std::collections::BTreeSet::new();
        for (index, prompt) in self.prompts.iter().enumerate() {
            ensure!(
                !prompt.id.trim().is_empty(),
                "prompt {index} id must not be empty"
            );
            ensure!(
                seen.insert(prompt.id.as_str()),
                "duplicate prompt id {:?}",
                prompt.id
            );
            ensure!(
                !prompt.text.is_empty(),
                "prompt {:?} text must not be empty",
                prompt.id
            );
        }
        Ok(())
    }

    /// Find a prompt by its stable identifier.
    pub fn prompt(&self, id: &str) -> Option<&Prompt> {
        self.prompts.iter().find(|prompt| prompt.id == id)
    }
}

/// Sampling settings recorded in reports and reproducible across runs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SamplingSettings {
    /// `greedy` when `seed` is `None`, otherwise `sampled`.
    pub mode: String,
    /// Maximum number of new tokens generated per prompt.
    pub max_new_tokens: usize,
    /// Seed enabling deterministic categorical sampling; `None` means greedy.
    pub seed: Option<u64>,
    /// Sampling temperature in logit space.
    pub temperature: f64,
    /// Optional top-k filter.
    pub top_k: Option<usize>,
    /// Optional top-p nucleus probability.
    pub top_p: Option<f64>,
    /// Effective EOS token ID, if any.
    pub eos_token: Option<u32>,
}

impl SamplingSettings {
    /// Validate options and derive the mode label.
    pub fn from_options(options: &GenerateOptions) -> Result<Self> {
        options.validate()?;
        Ok(Self {
            mode: if options.seed.is_some() {
                "sampled".to_string()
            } else {
                "greedy".to_string()
            },
            max_new_tokens: options.max_new_tokens,
            seed: options.seed,
            temperature: options.temperature,
            top_k: options.top_k,
            top_p: options.top_p,
            eos_token: options.eos_token,
        })
    }

    /// Convert recorded settings back into generation options.
    pub fn to_options(&self) -> GenerateOptions {
        GenerateOptions {
            max_new_tokens: self.max_new_tokens,
            seed: self.seed,
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            eos_token: self.eos_token,
        }
    }

    /// Validate fields loaded from JSON or constructed by a caller.
    pub fn validate(&self) -> Result<()> {
        let expected_mode = if self.seed.is_some() {
            "sampled"
        } else {
            "greedy"
        };
        ensure!(
            self.mode == expected_mode,
            "mode {:?} is inconsistent with seed {:?}",
            self.mode,
            self.seed
        );
        self.to_options().validate()
    }
}

/// Generated output and timing for one fixed prompt.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PromptResult {
    /// Stable prompt identifier.
    pub id: String,
    /// Prompt text as written in the suite.
    pub prompt_text: String,
    /// Token IDs produced by encoding the prompt.
    pub prompt_token_ids: Vec<u32>,
    /// Newly generated token IDs (EOS included when emitted).
    pub generated_token_ids: Vec<u32>,
    /// Decoded newly generated continuation text with special tokens skipped.
    pub generated_text: String,
    /// Decoded prompt followed by generated text with special tokens skipped.
    pub full_text: String,
    /// `eos`, `max_new_tokens`, or `context_limit`.
    pub stop_reason: String,
    /// Number of newly generated tokens.
    pub generated_tokens: usize,
    /// Seconds from generation start until the first generated token, when any.
    pub time_to_first_token_seconds: Option<f64>,
    /// Seconds spent inside the generation call.
    pub generation_seconds: f64,
    /// Generated tokens divided by `generation_seconds` (0 when no token was generated).
    pub tokens_per_second: f64,
}

/// Run every prompt in `suite` with validated generation options.
pub fn run_prompt_suite(
    model: &Decoder,
    tokenizer: &LoadedTokenizer,
    suite: &PromptSuite,
    options: &GenerateOptions,
) -> Result<Vec<PromptResult>> {
    suite.validate()?;
    options.validate()?;
    let context = model.config().context;
    let vocab_size = model.config().vocab_size;
    ensure!(
        tokenizer.vocab_size() == vocab_size,
        "tokenizer vocabulary {} differs from model vocabulary {vocab_size}",
        tokenizer.vocab_size()
    );
    if let Some(eos) = options.eos_token {
        ensure!(
            (eos as usize) < vocab_size,
            "eos token id {eos} is outside vocabulary size {vocab_size}"
        );
    }
    let mut results = Vec::with_capacity(suite.prompts.len());
    for prompt in &suite.prompts {
        let prompt_token_ids = tokenizer
            .encode_ids(&prompt.text)
            .with_context(|| format!("encoding prompt {:?}", prompt.id))?;
        ensure!(
            !prompt_token_ids.is_empty(),
            "prompt {:?} encoded to zero tokens",
            prompt.id
        );
        ensure!(
            prompt_token_ids.len() <= context,
            "prompt {:?} length {} exceeds model context {context}",
            prompt.id,
            prompt_token_ids.len()
        );
        let started = Instant::now();
        let mut first_token_seconds = None;
        let generation = generate_streaming(model, &prompt_token_ids, options, |_token| {
            if first_token_seconds.is_none() {
                first_token_seconds = Some(started.elapsed().as_secs_f64());
            }
            Ok(())
        })
        .with_context(|| format!("generating prompt {:?}", prompt.id))?;
        let generation_seconds = started.elapsed().as_secs_f64();
        let generated_text = tokenizer
            .decode(&generation.generated_token_ids, true)
            .with_context(|| format!("decoding generated tokens for prompt {:?}", prompt.id))?;
        let full_text = tokenizer
            .decode(&generation.token_ids(), true)
            .with_context(|| format!("decoding full text for prompt {:?}", prompt.id))?;
        let generated_tokens = generation.generated_token_ids.len();
        let tokens_per_second = if generation_seconds > 0.0 {
            generated_tokens as f64 / generation_seconds
        } else {
            0.0
        };
        results.push(PromptResult {
            id: prompt.id.clone(),
            prompt_text: prompt.text.clone(),
            prompt_token_ids,
            generated_token_ids: generation.generated_token_ids,
            generated_text,
            full_text,
            stop_reason: generation.stop_reason.as_str().to_string(),
            generated_tokens,
            time_to_first_token_seconds: first_token_seconds,
            generation_seconds,
            tokens_per_second,
        });
    }
    Ok(results)
}

/// Identity of a fixed prompt suite file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuiteIdentity {
    /// Path supplied to the CLI.
    pub path: String,
    /// SHA-256 of the suite file bytes.
    pub sha256: String,
    /// Suite name inside the file.
    pub name: String,
}

impl SuiteIdentity {
    /// Build identity for a suite file path and parsed suite.
    pub fn from_file(path: &Path, suite: &PromptSuite) -> Result<Self> {
        Ok(Self {
            path: path.to_string_lossy().to_string(),
            sha256: sha256_file(path)
                .with_context(|| format!("hashing prompt suite {}", path.display()))?,
            name: suite.suite.clone(),
        })
    }
}

/// Aggregate timing for a prompt suite run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PromptTiming {
    /// Wall seconds spent loading and validating the bundle.
    pub load_seconds: f64,
    /// Sum of per-prompt generation call seconds.
    pub generation_seconds_sum: f64,
    /// Total newly generated tokens across all prompts.
    pub total_generated_tokens: usize,
    /// Total generated tokens divided by `generation_seconds_sum`.
    pub aggregate_tokens_per_second: f64,
}

/// Complete versioned fixed-prompt evaluation report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PromptSuiteReport {
    /// Report schema version.
    pub format_version: u32,
    /// Producing tool identifier.
    pub tool: String,
    /// Operation name.
    pub operation: String,
    /// Loaded bundle identity.
    pub bundle: BundleIdentity,
    /// Fixed suite identity.
    pub suite: SuiteIdentity,
    /// Sampling settings used for every prompt.
    pub settings: SamplingSettings,
    /// Host hardware information.
    pub hardware: HardwareInfo,
    /// Selected backend and precision.
    pub backend: BackendInfo,
    /// Measured aggregate timing.
    pub timing: PromptTiming,
    /// Measured process and artifact memory values.
    pub memory: MemoryInfo,
    /// Per-prompt generated outputs in suite order.
    pub results: Vec<PromptResult>,
    /// Explicitly separated subjective assessments or missing-status markers.
    pub qualitative: QualitativeReport,
}

impl PromptSuiteReport {
    /// Assemble a versioned prompt suite report from measured parts.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        bundle: BundleIdentity,
        suite: SuiteIdentity,
        settings: SamplingSettings,
        hardware: HardwareInfo,
        backend: BackendInfo,
        load_seconds: f64,
        results: Vec<PromptResult>,
        qualitative: QualitativeReport,
        memory: MemoryInfo,
    ) -> Result<Self> {
        let generation_seconds_sum = results
            .iter()
            .map(|result| result.generation_seconds)
            .sum::<f64>();
        let total_generated_tokens = results
            .iter()
            .map(|result| result.generated_tokens)
            .sum::<usize>();
        let aggregate_tokens_per_second = if generation_seconds_sum > 0.0 {
            total_generated_tokens as f64 / generation_seconds_sum
        } else {
            0.0
        };
        Ok(Self {
            format_version: HELDOUT_REPORT_FORMAT_VERSION,
            tool: EVALUATION_TOOL.to_string(),
            operation: "prompt_suite".to_string(),
            bundle,
            suite,
            settings,
            hardware,
            backend,
            timing: PromptTiming {
                load_seconds,
                generation_seconds_sum,
                total_generated_tokens,
                aggregate_tokens_per_second,
            },
            memory,
            results,
            qualitative,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_sampling_settings_round_trip() {
        let greedy = GenerateOptions {
            max_new_tokens: 8,
            ..Default::default()
        };
        let settings = SamplingSettings::from_options(&greedy).unwrap();
        assert_eq!(settings.mode, "greedy");
        settings.validate().unwrap();
        assert_eq!(settings.to_options(), greedy);

        let sampled = GenerateOptions {
            max_new_tokens: 8,
            seed: Some(42),
            temperature: 0.8,
            top_k: Some(16),
            top_p: Some(0.9),
            eos_token: Some(3),
        };
        let settings = SamplingSettings::from_options(&sampled).unwrap();
        assert_eq!(settings.mode, "sampled");
        settings.validate().unwrap();
        assert_eq!(settings.to_options(), sampled);

        let mut bad = settings.clone();
        bad.mode = "greedy".to_string();
        assert!(bad.validate().is_err());
        let mut bad = settings;
        bad.temperature = 0.0;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn validates_prompt_suite_files() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let suite = PromptSuite::from_file(&root.join("configs/eval-prompts.json")).unwrap();
        assert_eq!(suite.format_version, 1);
        assert_eq!(suite.prompts.len(), 4);
        assert_eq!(suite.prompts[0].id, "dog_max");
        assert_eq!(suite.prompts[3].id, "bird_fly");
        suite.validate().unwrap();

        let invalid = PromptSuite {
            format_version: 2,
            suite: "bad".into(),
            prompts: vec![Prompt {
                id: "a".into(),
                text: "b".into(),
            }],
        };
        assert!(invalid.validate().is_err());
        let duplicate = PromptSuite {
            format_version: 1,
            suite: "dup".into(),
            prompts: vec![
                Prompt {
                    id: "a".into(),
                    text: "b".into(),
                },
                Prompt {
                    id: "a".into(),
                    text: "c".into(),
                },
            ],
        };
        assert!(duplicate.validate().is_err());
        let empty = PromptSuite {
            format_version: 1,
            suite: "empty".into(),
            prompts: vec![],
        };
        assert!(empty.validate().is_err());
    }
}
