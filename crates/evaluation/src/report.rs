//! Reproducible experiment summaries, SVG plots, and Markdown reports.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::bench::{InferenceBenchReport, TrainingBenchReport};
use crate::heldout::{EVALUATION_TOOL, HELDOUT_REPORT_FORMAT_VERSION, HeldoutReport};
use crate::identity::BundleIdentity;
use crate::prompts::PromptSuiteReport;

/// One input report supplied to the summarizer.
#[derive(Clone, Debug)]
pub struct SummaryInput {
    /// Report path or identifier used in provenance tables.
    pub path: String,
    /// SHA-256 of the input report file bytes.
    pub sha256: String,
    /// Parsed JSON value.
    pub value: Value,
}

/// Provenance entry for a report contributing to a summary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SummarySource {
    /// Report operation name.
    pub operation: String,
    /// Report path or identifier.
    pub path: String,
    /// SHA-256 of the report file bytes.
    pub sha256: String,
}

/// One parsed evaluation report.
#[derive(Clone, Debug)]
pub enum ParsedReport {
    /// Held-out loss/perplexity report.
    Heldout(HeldoutReport),
    /// Fixed prompt suite report.
    Prompts(PromptSuiteReport),
    /// Inference benchmark report.
    Inference(InferenceBenchReport),
    /// Bounded training benchmark report.
    Training(TrainingBenchReport),
}

impl ParsedReport {
    /// Report operation name.
    pub fn operation(&self) -> &'static str {
        match self {
            Self::Heldout(_) => "heldout_evaluation",
            Self::Prompts(_) => "prompt_suite",
            Self::Inference(_) => "inference_benchmark",
            Self::Training(_) => "training_benchmark",
        }
    }

    /// Bundle/model identity shared by report kinds that load a portable bundle.
    pub fn bundle(&self) -> Option<&BundleIdentity> {
        match self {
            Self::Heldout(report) => Some(&report.bundle),
            Self::Prompts(report) => Some(&report.bundle),
            Self::Inference(report) => Some(&report.bundle),
            Self::Training(_) => None,
        }
    }
}

/// Strictly parse one report JSON value by its recorded operation.
pub fn parse_report(value: Value) -> Result<ParsedReport> {
    ensure!(
        value.get("format_version").and_then(Value::as_u64)
            == Some(u64::from(HELDOUT_REPORT_FORMAT_VERSION)),
        "unsupported or missing report format_version"
    );
    ensure!(
        value.get("tool").and_then(Value::as_str) == Some(EVALUATION_TOOL),
        "unexpected report tool identifier"
    );
    let operation = value
        .get("operation")
        .and_then(Value::as_str)
        .context("report is missing string operation")?;
    match operation {
        "heldout_evaluation" => Ok(ParsedReport::Heldout(
            serde_json::from_value(value).context("parsing heldout_evaluation report")?,
        )),
        "prompt_suite" => Ok(ParsedReport::Prompts(
            serde_json::from_value(value).context("parsing prompt_suite report")?,
        )),
        "inference_benchmark" => Ok(ParsedReport::Inference(
            serde_json::from_value(value).context("parsing inference_benchmark report")?,
        )),
        "training_benchmark" => Ok(ParsedReport::Training(
            serde_json::from_value(value).context("parsing training_benchmark report")?,
        )),
        other => anyhow::bail!("unsupported report operation {other:?}"),
    }
}

/// Summary entry for one distinct model bundle.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SummaryModel {
    /// Human-readable label derived from the bundle directory name.
    pub label: String,
    /// Bundle identity transcribed from inputs.
    pub bundle: Option<BundleIdentity>,
    /// Training config summary for report sets without a portable bundle.
    #[serde(default)]
    pub training_config: Option<Value>,
    /// Held-out evaluation report, if supplied.
    pub heldout: Option<HeldoutReport>,
    /// Fixed prompt suite report, if supplied.
    pub prompt_suite: Option<PromptSuiteReport>,
    /// Inference benchmark report, if supplied.
    pub inference_benchmark: Option<InferenceBenchReport>,
    /// Training benchmark report, if supplied.
    pub training_benchmark: Option<TrainingBenchReport>,
    /// Report operations not present for this model.
    pub missing_operations: Vec<String>,
    /// Input provenance entries for this model.
    pub sources: Vec<SummarySource>,
}

/// Complete machine-readable summary document.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SummaryDocument {
    /// Summary schema version.
    pub format_version: u32,
    /// Producing tool identifier.
    pub tool: String,
    /// Operation name.
    pub operation: String,
    /// All source reports.
    pub sources: Vec<SummarySource>,
    /// Per-model grouped report results.
    pub models: Vec<SummaryModel>,
    /// Explicit interpretation and missing-data notes.
    pub notes: Vec<String>,
}

/// Rendered summary artifacts produced in memory.
#[derive(Clone, Debug)]
pub struct SummaryArtifacts {
    /// Pretty JSON summary document with trailing newline.
    pub summary_json: String,
    /// Human-readable Markdown summary.
    pub summary_markdown: String,
    /// Deterministic SVG plots keyed by filename.
    pub plots: BTreeMap<String, String>,
    /// Structured summary document.
    pub document: SummaryDocument,
}

fn derive_label(bundle: &BundleIdentity) -> String {
    let path = Path::new(&bundle.path);
    let candidate = if path.file_name().and_then(|name| name.to_str()) == Some("bundle") {
        path.parent()
            .and_then(|parent| parent.file_name())
            .and_then(|name| name.to_str())
    } else {
        path.file_name().and_then(|name| name.to_str())
    };
    candidate
        .filter(|name| !name.trim().is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            format!(
                "model-{}",
                &bundle.model_sha256[..8.min(bundle.model_sha256.len())]
            )
        })
}

struct Accumulator {
    bundle: Option<BundleIdentity>,
    training_config: Option<Value>,
    label: String,
    heldout: Option<HeldoutReport>,
    prompt_suite: Option<PromptSuiteReport>,
    inference: Option<InferenceBenchReport>,
    training: Option<TrainingBenchReport>,
    sources: Vec<SummarySource>,
}

/// Group parsed reports by model, validate consistency, and render summaries and plots.
pub fn build_summary(inputs: &[SummaryInput]) -> Result<SummaryArtifacts> {
    ensure!(!inputs.is_empty(), "at least one input report is required");
    let mut global_sources = Vec::new();
    let mut parsed = Vec::new();
    for input in inputs {
        let report = parse_report(input.value.clone())
            .with_context(|| format!("parsing report {}", input.path))?;
        let source = SummarySource {
            operation: report.operation().to_string(),
            path: input.path.clone(),
            sha256: input.sha256.clone(),
        };
        global_sources.push(source.clone());
        parsed.push((source, report));
    }

    let mut accumulators: BTreeMap<String, Accumulator> = BTreeMap::new();
    for (source, report) in parsed {
        match report {
            ParsedReport::Heldout(value) => {
                let key = value.bundle.model_sha256.clone();
                let acc = accumulators.entry(key).or_insert_with(|| Accumulator {
                    label: derive_label(&value.bundle),
                    bundle: Some(value.bundle.clone()),
                    training_config: None,
                    heldout: None,
                    prompt_suite: None,
                    inference: None,
                    training: None,
                    sources: Vec::new(),
                });
                ensure_consistent_bundle(acc, &value.bundle)?;
                ensure!(
                    acc.heldout.is_none(),
                    "duplicate heldout_evaluation report for model {}",
                    value.bundle.model_sha256
                );
                acc.heldout = Some(value);
                acc.sources.push(source);
            }
            ParsedReport::Prompts(value) => {
                let key = value.bundle.model_sha256.clone();
                let acc = accumulators.entry(key).or_insert_with(|| Accumulator {
                    label: derive_label(&value.bundle),
                    bundle: Some(value.bundle.clone()),
                    training_config: None,
                    heldout: None,
                    prompt_suite: None,
                    inference: None,
                    training: None,
                    sources: Vec::new(),
                });
                ensure_consistent_bundle(acc, &value.bundle)?;
                ensure!(
                    acc.prompt_suite.is_none(),
                    "duplicate prompt_suite report for model {}",
                    value.bundle.model_sha256
                );
                acc.prompt_suite = Some(value);
                acc.sources.push(source);
            }
            ParsedReport::Inference(value) => {
                let key = value.bundle.model_sha256.clone();
                let acc = accumulators.entry(key).or_insert_with(|| Accumulator {
                    label: derive_label(&value.bundle),
                    bundle: Some(value.bundle.clone()),
                    training_config: None,
                    heldout: None,
                    prompt_suite: None,
                    inference: None,
                    training: None,
                    sources: Vec::new(),
                });
                ensure_consistent_bundle(acc, &value.bundle)?;
                ensure!(
                    acc.inference.is_none(),
                    "duplicate inference_benchmark report for model {}",
                    value.bundle.model_sha256
                );
                acc.inference = Some(value);
                acc.sources.push(source);
            }
            ParsedReport::Training(value) => {
                let key = format!("training:{}", value.config_sha256);
                let acc = accumulators.entry(key).or_insert_with(|| Accumulator {
                    label: format!(
                        "training-bench-{}",
                        &value.config_sha256[..8.min(value.config_sha256.len())]
                    ),
                    bundle: None,
                    training_config: Some(serde_json::json!({
                        "config_path": value.config_path,
                        "parameters": value.parameters,
                        "dataset_manifest_sha256": value.dataset.manifest_file_sha256,
                    })),
                    heldout: None,
                    prompt_suite: None,
                    inference: None,
                    training: None,
                    sources: Vec::new(),
                });
                ensure!(
                    acc.training.is_none(),
                    "duplicate training_benchmark report for config {}",
                    value.config_sha256
                );
                acc.training = Some(value);
                acc.sources.push(source);
            }
        }
    }

    let mut models = Vec::new();
    let mut used_labels = BTreeMap::<String, usize>::new();
    for (_, acc) in accumulators {
        let mut label = acc.label;
        let count = used_labels.entry(label.clone()).or_default();
        *count += 1;
        if *count > 1 {
            let suffix = acc
                .bundle
                .as_ref()
                .map(|bundle| &bundle.model_sha256[..8.min(bundle.model_sha256.len())])
                .or_else(|| {
                    acc.training
                        .as_ref()
                        .map(|report| &report.config_sha256[..8.min(report.config_sha256.len())])
                })
                .unwrap_or("unknown");
            label = format!("{label}-{suffix}");
        }
        let mut missing = Vec::new();
        for (operation, present) in [
            ("heldout_evaluation", acc.heldout.is_some()),
            ("prompt_suite", acc.prompt_suite.is_some()),
            ("inference_benchmark", acc.inference.is_some()),
            ("training_benchmark", acc.training.is_some()),
        ] {
            if !present {
                missing.push(operation.to_string());
            }
        }
        models.push(SummaryModel {
            label,
            bundle: acc.bundle,
            training_config: acc.training_config,
            heldout: acc.heldout,
            prompt_suite: acc.prompt_suite,
            inference_benchmark: acc.inference,
            training_benchmark: acc.training,
            missing_operations: missing,
            sources: acc.sources,
        });
    }
    models.sort_by(|a, b| {
        let key = |model: &SummaryModel| {
            let params = model
                .bundle
                .as_ref()
                .map(|bundle| bundle.parameters)
                .unwrap_or(0);
            let tokens = model
                .bundle
                .as_ref()
                .map(|bundle| bundle.training_tokens)
                .unwrap_or(0);
            (params, tokens, model.label.clone())
        };
        key(a).cmp(&key(b))
    });

    let notes = summary_notes(&models);
    let document = SummaryDocument {
        format_version: HELDOUT_REPORT_FORMAT_VERSION,
        tool: EVALUATION_TOOL.to_string(),
        operation: "summary".to_string(),
        sources: global_sources,
        models,
        notes,
    };
    let summary_json = pretty_json(&document)?;
    let summary_markdown = render_markdown(&document);
    let plots = render_plots(&document);
    Ok(SummaryArtifacts {
        summary_json,
        summary_markdown,
        plots,
        document,
    })
}

fn ensure_consistent_bundle(acc: &Accumulator, bundle: &BundleIdentity) -> Result<()> {
    let Some(existing) = &acc.bundle else {
        return Ok(());
    };
    ensure!(
        existing.model_sha256 == bundle.model_sha256
            && existing.parameters == bundle.parameters
            && existing.training_tokens == bundle.training_tokens
            && existing.step == bundle.step
            && existing.dataset_manifest_sha256 == bundle.dataset_manifest_sha256
            && existing.tokenizer.sha256 == bundle.tokenizer.sha256,
        "conflicting bundle identity for model {}",
        bundle.model_sha256
    );
    Ok(())
}

fn pretty_json<T: Serialize>(value: &T) -> Result<String> {
    let mut json = serde_json::to_string_pretty(value)?;
    json.push('\n');
    Ok(json)
}

fn summary_notes(models: &[SummaryModel]) -> Vec<String> {
    let mut notes = vec![
        "Values are transcribed from the input reports; missing values are not estimated or filled.".to_string(),
        "Held-out metrics are deterministic for identical model, data, settings, and backend; timings and memory are measured host-dependent values.".to_string(),
        "Qualitative assessments are subjective external observations and are never computed by the evaluation tool.".to_string(),
    ];
    let parameters: std::collections::BTreeSet<usize> = models
        .iter()
        .filter_map(|model| model.bundle.as_ref().map(|bundle| bundle.parameters))
        .collect();
    let tokens: std::collections::BTreeSet<u64> = models
        .iter()
        .filter_map(|model| model.bundle.as_ref().map(|bundle| bundle.training_tokens))
        .collect();
    if parameters.len() > 1 || tokens.len() > 1 {
        notes.push(
            "Model comparison is confounded: inputs differ in parameter count and/or training token budget, so results are not a controlled architecture/budget comparison."
                .to_string(),
        );
    }
    let backends: std::collections::BTreeSet<String> = models
        .iter()
        .filter_map(|model| {
            model
                .heldout
                .as_ref()
                .map(|report| report.backend.backend.clone())
        })
        .collect();
    if backends.len() > 1 {
        notes.push(
            "Held-out evaluations used different backends; numerical and timing differences may reflect backend and hardware."
                .to_string(),
        );
    }
    for model in models {
        if let Some(report) = &model.heldout {
            let checks = &report.identity_checks;
            if !checks.tokenizer_sha256_matches_dataset
                || !checks.tokenizer_contract_matches_dataset
                || !checks.bundle_dataset_manifest_matches
            {
                notes.push(format!(
                    "{} held-out identity checks: tokenizer_sha256_matches_dataset={}, tokenizer_contract_matches_dataset={}, bundle_dataset_manifest_matches={}.",
                    model.label,
                    checks.tokenizer_sha256_matches_dataset,
                    checks.tokenizer_contract_matches_dataset,
                    checks.bundle_dataset_manifest_matches
                ));
            }
        }
    }
    notes
}

fn markdown_cell(value: &str) -> String {
    value.replace('|', "\\|").replace(['\n', '\r'], " ")
}

fn fmt_opt(value: Option<f64>, digits: usize) -> String {
    value
        .map(|value| format!("{value:.digits$}"))
        .unwrap_or_else(|| "n/a".to_string())
}

fn fmt_bytes(option: Option<u64>) -> String {
    option
        .map(|bytes| format!("{:.1} MiB", bytes as f64 / (1024.0 * 1024.0)))
        .unwrap_or_else(|| "n/a".to_string())
}

fn render_markdown(document: &SummaryDocument) -> String {
    let mut out = String::new();
    out.push_str("# Evaluation summary\n\n");
    out.push_str(&format!(
        "Generated by `{}` from {} input report(s); summary schema version {}.\n\n",
        document.tool,
        document.sources.len(),
        document.format_version
    ));
    out.push_str("## Sources\n\n");
    out.push_str("| Operation | Report | SHA-256 |\n|---|---|---|\n");
    for source in &document.sources {
        out.push_str(&format!(
            "| {} | {} | `{}` |\n",
            source.operation,
            markdown_cell(&source.path),
            source.sha256
        ));
    }
    out.push_str("\n## Models\n\n");
    out.push_str("| Label | Architecture | Parameters | Training tokens | Step | Model SHA-256 | Missing operations |\n|---|---|---:|---:|---:|---|---|\n");
    for model in &document.models {
        if let Some(bundle) = &model.bundle {
            out.push_str(&format!(
                "| {} | {} | {} | {} | {} | `{}` | {} |\n",
                markdown_cell(&model.label),
                bundle.architecture,
                bundle.parameters,
                bundle.training_tokens,
                bundle.step,
                bundle.model_sha256,
                markdown_cell(&model.missing_operations.join(", "))
            ));
        } else {
            out.push_str(&format!(
                "| {} | training benchmark | n/a | n/a | n/a | n/a | {} |\n",
                markdown_cell(&model.label),
                markdown_cell(&model.missing_operations.join(", "))
            ));
        }
    }

    out.push_str("\n## Held-out validation\n\n");
    out.push_str("| Model | Split | Windows | Context | Valid tokens | Text bytes | Loss | Perplexity | Bits/byte | Eval seconds | Tokens/s | Peak RSS | Identity checks |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n");
    for model in &document.models {
        match &model.heldout {
            Some(report) => {
                let checks = &report.identity_checks;
                let checks_text = if checks.tokenizer_compatible() && checks.bundle_dataset_manifest_matches {
                    "all matched".to_string()
                } else {
                    format!(
                        "tokenizer={}, manifest={}",
                        checks.tokenizer_compatible(),
                        checks.bundle_dataset_manifest_matches
                    )
                };
                let bytes = (report.metrics.text_bytes > 0)
                    .then(|| report.metrics.nll_bits / report.metrics.text_bytes as f64);
                out.push_str(&format!(
                    "| {} | {} | {} | {} | {} | {} | {:.6} | {:.6} | {} | {:.6} | {:.1} | {} | {} |\n",
                    markdown_cell(&model.label),
                    report.dataset.split,
                    report.metrics.windows,
                    report.settings.context_length,
                    report.metrics.valid_tokens,
                    report.metrics.text_bytes,
                    report.metrics.loss,
                    report.metrics.perplexity,
                    fmt_opt(bytes, 6),
                    report.timing.evaluate_seconds,
                    report.timing.tokens_per_second,
                    fmt_bytes(report.memory.peak_rss_bytes),
                    checks_text
                ));
            }
            None => out.push_str(&format!(
                "| {} | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | not included |\n",
                markdown_cell(&model.label)
            )),
        }
    }
    out.push_str("\nBits per byte is `total NLL bits / raw UTF-8 text bytes` over the predicted target tokens; it is only comparable for equivalent held-out text and tokenizers.\n");

    out.push_str("\n## Fixed prompt suite\n\n");
    out.push_str("| Model | Suite | Mode | Seed | Max new tokens | Prompts | Generated tokens | Aggregate tokens/s | Qualitative status | Missing prompts | Peak RSS |\n|---|---|---|---|---:|---:|---:|---:|---|---|---|\n");
    for model in &document.models {
        match &model.prompt_suite {
            Some(report) => {
                let missing_prompts = if report.qualitative.missing_prompt_ids.is_empty() {
                    "-".to_string()
                } else {
                    report.qualitative.missing_prompt_ids.join(", ")
                };
                out.push_str(&format!(
                    "| {} | {} | {} | {} | {} | {} | {} | {:.1} | {} | {} | {} |\n",
                    markdown_cell(&model.label),
                    markdown_cell(&report.suite.name),
                    report.settings.mode,
                    report
                        .settings
                        .seed
                        .map(|seed| seed.to_string())
                        .unwrap_or_else(|| "n/a".to_string()),
                    report.settings.max_new_tokens,
                    report.results.len(),
                    report.timing.total_generated_tokens,
                    report.timing.aggregate_tokens_per_second,
                    report.qualitative.status,
                    markdown_cell(&missing_prompts),
                    fmt_bytes(report.memory.peak_rss_bytes)
                ));
            }
            None => out.push_str(&format!(
                "| {} | n/a | n/a | n/a | n/a | n/a | n/a | n/a | not included | n/a | n/a |\n",
                markdown_cell(&model.label)
            )),
        }
    }
    out.push_str(
        "\nSubjective qualitative ratings (1 = weak, 5 = strong; `n/a` means not assessed):\n\n",
    );
    out.push_str("| Model | Prompt | Repetition | Grammar | Character consistency | Creativity | Appropriate endings |\n|---|---|---:|---:|---:|---:|---:|\n");
    for model in &document.models {
        if let Some(report) = &model.prompt_suite {
            if report.qualitative.assessments.is_empty() {
                out.push_str(&format!(
                    "| {} | all prompts | n/a | n/a | n/a | n/a | n/a |\n",
                    markdown_cell(&model.label)
                ));
            } else {
                for assessment in &report.qualitative.assessments {
                    let rating = |name: &str| {
                        assessment.dimensions[name]
                            .as_ref()
                            .map(|dimension| dimension.rating.to_string())
                            .unwrap_or_else(|| "n/a".to_string())
                    };
                    out.push_str(&format!(
                        "| {} | {} | {} | {} | {} | {} | {} |\n",
                        markdown_cell(&model.label),
                        markdown_cell(&assessment.prompt_id),
                        rating("repetition"),
                        rating("grammar"),
                        rating("character_consistency"),
                        rating("creativity"),
                        rating("appropriate_endings")
                    ));
                }
            }
        }
    }
    out.push_str("\n### Fixed-prompt outputs\n\n");
    for model in &document.models {
        if let Some(report) = &model.prompt_suite {
            out.push_str(&format!("#### {}\n\n", markdown_cell(&model.label)));
            for result in &report.results {
                out.push_str(&format!(
                    "- `{}` (stop `{}`, {} tokens, {:.3} s):\n\n",
                    result.id,
                    result.stop_reason,
                    result.generated_tokens,
                    result.generation_seconds
                ));
                for line in result.generated_text.split('\n') {
                    out.push_str(&format!("  > {line}\n"));
                }
                out.push('\n');
            }
        }
    }

    out.push_str("## Inference benchmark\n\n");
    out.push_str("| Model | Prompt | Mode | Seed | Max new tokens | Warmup | Reps | Median TTFT (s) | Median generation (s) | Median tokens/s | Mean tokens/s | Repeat identical | Peak RSS |\n|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|\n");
    for model in &document.models {
        match &model.inference_benchmark {
            Some(report) => {
                let prompt_preview: String = report.benchmark.prompt.chars().take(32).collect();
                out.push_str(&format!(
                    "| {} | {} | {} | {} | {} | {} | {} | {} | {:.6} | {:.1} | {:.1} | {} | {} |\n",
                    markdown_cell(&model.label),
                    markdown_cell(&format!("{prompt_preview}…")),
                    report.settings.mode,
                    report
                        .settings
                        .seed
                        .map(|seed| seed.to_string())
                        .unwrap_or_else(|| "n/a".to_string()),
                    report.settings.max_new_tokens,
                    report.benchmark.warmup_runs,
                    report.benchmark.runs.len(),
                    fmt_opt(report.benchmark.summary.median_time_to_first_token_seconds, 6),
                    report.benchmark.summary.median_generation_seconds,
                    report.benchmark.summary.median_tokens_per_second,
                    report.benchmark.summary.mean_tokens_per_second,
                    report.benchmark.repeat_tokens_identical,
                    fmt_bytes(report.memory.peak_rss_bytes)
                ));
            }
            None => out.push_str(&format!(
                "| {} | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | not included | n/a |\n",
                markdown_cell(&model.label)
            )),
        }
    }
    out.push_str("\nInference timing includes full current-context recomputation (no KV cache). Median throughput is generated tokens / end-to-end generation seconds across measured repetitions.\n");

    out.push_str("\n## Training benchmark\n\n");
    out.push_str("| Model/Config | Config | Updates | Tokens | Median update (s) | Median tokens/s | Mean tokens/s | Peak RSS | Scope |\n|---|---|---:|---:|---:|---:|---:|---|---|\n");
    for model in &document.models {
        match &model.training_benchmark {
            Some(report) => out.push_str(&format!(
                "| {} | {} | {} | {} | {:.6} | {:.1} | {:.1} | {} | {} |\n",
                markdown_cell(&model.label),
                markdown_cell(&report.config_path),
                report.summary.updates,
                report.summary.tokens,
                report.summary.median_update_seconds,
                report.summary.median_tokens_per_second,
                report.summary.mean_tokens_per_second,
                fmt_bytes(report.memory.peak_rss_bytes),
                markdown_cell(&report.measurement_scope)
            )),
            None => out.push_str(&format!(
                "| {} | n/a | n/a | n/a | n/a | n/a | n/a | n/a | not included |\n",
                markdown_cell(&model.label)
            )),
        }
    }

    out.push_str("\n## Notes and missing data\n\n");
    for note in &document.notes {
        out.push_str(&format!("- {note}\n"));
    }
    out
}

struct Bar<'a> {
    label: &'a str,
    value: Option<f64>,
    display: String,
}

fn escape_xml(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn svg_bar_chart(title: &str, subtitle: &str, y_label: &str, bars: &[Bar<'_>]) -> String {
    let width = 760.0f64;
    let height = 440.0f64;
    let left = 90.0f64;
    let right = 30.0f64;
    let top = 86.0f64;
    let bottom = 86.0f64;
    let plot_width = width - left - right;
    let plot_height = height - top - bottom;
    let max_value = bars
        .iter()
        .filter_map(|bar| bar.value)
        .filter(|value| value.is_finite())
        .fold(0.0f64, f64::max);
    let scale_max = if max_value > 0.0 { max_value } else { 1.0 };
    let mut svg = String::new();
    svg.push_str(&format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" role=\"img\">\n"
    ));
    svg.push_str(&format!(
        "  <rect width=\"{width}\" height=\"{height}\" fill=\"#ffffff\"/>\n"
    ));
    svg.push_str(&format!(
        "  <text x=\"{}\" y=\"30\" font-family=\"monospace\" font-size=\"18\" font-weight=\"bold\" fill=\"#111111\">{}</text>\n",
        left,
        escape_xml(title)
    ));
    svg.push_str(&format!(
        "  <text x=\"{}\" y=\"52\" font-family=\"monospace\" font-size=\"11\" fill=\"#444444\">{}</text>\n",
        left,
        escape_xml(subtitle)
    ));
    for tick in 0..=4 {
        let fraction = tick as f64 / 4.0;
        let value = scale_max * fraction;
        let y = top + plot_height - plot_height * fraction;
        svg.push_str(&format!(
            "  <line x1=\"{left}\" y1=\"{y:.2}\" x2=\"{:.2}\" y2=\"{y:.2}\" stroke=\"#dddddd\" stroke-width=\"1\"/>\n",
            width - right
        ));
        svg.push_str(&format!(
            "  <text x=\"{:.2}\" y=\"{:.2}\" font-family=\"monospace\" font-size=\"10\" text-anchor=\"end\" fill=\"#555555\">{value:.4}</text>\n",
            left - 8.0,
            y + 3.0
        ));
    }
    svg.push_str(&format!(
        "  <line x1=\"{left}\" y1=\"{:.2}\" x2=\"{left}\" y2=\"{top}\" stroke=\"#333333\" stroke-width=\"1.5\"/>\n",
        top + plot_height
    ));
    svg.push_str(&format!(
        "  <line x1=\"{left}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"#333333\" stroke-width=\"1.5\"/>\n",
        top + plot_height,
        width - right,
        top + plot_height
    ));
    svg.push_str(&format!(
        "  <text transform=\"translate(22,{:.2}) rotate(-90)\" font-family=\"monospace\" font-size=\"12\" text-anchor=\"middle\" fill=\"#222222\">{}</text>\n",
        top + plot_height / 2.0,
        escape_xml(y_label)
    ));
    if bars.is_empty() {
        svg.push_str(&format!(
            "  <text x=\"{:.2}\" y=\"{:.2}\" font-family=\"monospace\" font-size=\"14\" text-anchor=\"middle\" fill=\"#666666\">no data</text>\n",
            left + plot_width / 2.0,
            top + plot_height / 2.0
        ));
    } else {
        let slot = plot_width / bars.len() as f64;
        let bar_width = (slot * 0.56).clamp(24.0, 130.0);
        for (index, bar) in bars.iter().enumerate() {
            let center = left + slot * (index as f64 + 0.5);
            let x = center - bar_width / 2.0;
            let (bar_height, fill, value_y) = match bar.value {
                Some(value) if value.is_finite() && value >= 0.0 => {
                    let height = plot_height * value / scale_max;
                    (height, "#4c78a8", top + plot_height - height - 8.0)
                }
                _ => (0.0, "#bbbbbb", top + plot_height - 8.0),
            };
            if bar_height > 0.0 {
                svg.push_str(&format!(
                    "  <rect x=\"{x:.2}\" y=\"{:.2}\" width=\"{bar_width:.2}\" height=\"{bar_height:.2}\" fill=\"{fill}\"/>\n",
                    top + plot_height - bar_height
                ));
            } else {
                svg.push_str(&format!(
                    "  <rect x=\"{x:.2}\" y=\"{:.2}\" width=\"{bar_width:.2}\" height=\"18\" fill=\"#eeeeee\" stroke=\"#999999\" stroke-dasharray=\"4 3\"/>\n",
                    top + plot_height - 18.0
                ));
            }
            svg.push_str(&format!(
                "  <text x=\"{center:.2}\" y=\"{value_y:.2}\" font-family=\"monospace\" font-size=\"11\" text-anchor=\"middle\" fill=\"#111111\">{}</text>\n",
                escape_xml(&bar.display)
            ));
            svg.push_str(&format!(
                "  <text x=\"{center:.2}\" y=\"{:.2}\" font-family=\"monospace\" font-size=\"11\" text-anchor=\"middle\" fill=\"#222222\">{}</text>\n",
                top + plot_height + 20.0,
                escape_xml(bar.label)
            ));
        }
    }
    svg.push_str("</svg>\n");
    svg
}

fn render_plots(document: &SummaryDocument) -> BTreeMap<String, String> {
    let loss_bars: Vec<Bar<'_>> = document
        .models
        .iter()
        .map(|model| Bar {
            label: &model.label,
            value: model.heldout.as_ref().map(|report| report.metrics.loss),
            display: model
                .heldout
                .as_ref()
                .map(|report| format!("{:.6}", report.metrics.loss))
                .unwrap_or_else(|| "not evaluated".to_string()),
        })
        .collect();
    let perplexity_bars: Vec<Bar<'_>> = document
        .models
        .iter()
        .map(|model| Bar {
            label: &model.label,
            value: model
                .heldout
                .as_ref()
                .map(|report| report.metrics.perplexity),
            display: model
                .heldout
                .as_ref()
                .map(|report| format!("{:.3}", report.metrics.perplexity))
                .unwrap_or_else(|| "not evaluated".to_string()),
        })
        .collect();
    let bpb_bars: Vec<Bar<'_>> = document
        .models
        .iter()
        .map(|model| Bar {
            label: &model.label,
            value: model
                .heldout
                .as_ref()
                .and_then(|report| report.metrics.bits_per_byte),
            display: model
                .heldout
                .as_ref()
                .and_then(|report| report.metrics.bits_per_byte)
                .map(|value| format!("{value:.4}"))
                .unwrap_or_else(|| "n/a".to_string()),
        })
        .collect();
    let throughput_bars: Vec<Bar<'_>> = document
        .models
        .iter()
        .map(|model| {
            let value = model
                .inference_benchmark
                .as_ref()
                .map(|report| report.benchmark.summary.median_tokens_per_second);
            Bar {
                label: &model.label,
                value,
                display: value
                    .map(|value| format!("{value:.1}"))
                    .unwrap_or_else(|| "not benchmarked".to_string()),
            }
        })
        .collect();
    let memory_bars: Vec<Bar<'_>> = document
        .models
        .iter()
        .map(|model| {
            let peak = [
                model
                    .heldout
                    .as_ref()
                    .and_then(|report| report.memory.peak_rss_bytes),
                model
                    .prompt_suite
                    .as_ref()
                    .and_then(|report| report.memory.peak_rss_bytes),
                model
                    .inference_benchmark
                    .as_ref()
                    .and_then(|report| report.memory.peak_rss_bytes),
                model
                    .training_benchmark
                    .as_ref()
                    .and_then(|report| report.memory.peak_rss_bytes),
            ]
            .into_iter()
            .flatten()
            .max();
            Bar {
                label: &model.label,
                value: peak.map(|bytes| bytes as f64 / (1024.0 * 1024.0)),
                display: peak
                    .map(|bytes| format!("{:.1} MiB", bytes as f64 / (1024.0 * 1024.0)))
                    .unwrap_or_else(|| "n/a".to_string()),
            }
        })
        .collect();
    let training_bars: Vec<Bar<'_>> = document
        .models
        .iter()
        .map(|model| {
            let value = model
                .training_benchmark
                .as_ref()
                .map(|report| report.summary.median_tokens_per_second);
            Bar {
                label: &model.label,
                value,
                display: value
                    .map(|value| format!("{value:.1}"))
                    .unwrap_or_else(|| "not benchmarked".to_string()),
            }
        })
        .collect();
    BTreeMap::from([
        (
            "validation_loss.svg".to_string(),
            svg_bar_chart(
                "Held-out validation loss",
                "Measured mean cross-entropy (nats/token); fixed windows from input reports; lower is better",
                "loss (nats/token)",
                &loss_bars,
            ),
        ),
        (
            "validation_perplexity.svg".to_string(),
            svg_bar_chart(
                "Held-out validation perplexity",
                "exp(loss) from the same measured fixed windows; lower is better",
                "perplexity",
                &perplexity_bars,
            ),
        ),
        (
            "validation_bits_per_byte.svg".to_string(),
            svg_bar_chart(
                "Held-out bits per byte",
                "Total NLL bits divided by raw UTF-8 target bytes; only comparable on equivalent held-out text",
                "bits / byte",
                &bpb_bars,
            ),
        ),
        (
            "inference_throughput.svg".to_string(),
            svg_bar_chart(
                "Inference throughput",
                "Median end-to-end generated tokens/s across measured repetitions; no KV cache",
                "generated tokens / s",
                &throughput_bars,
            ),
        ),
        (
            "peak_memory.svg".to_string(),
            svg_bar_chart(
                "Peak process resident memory",
                "Maximum recorded kernel VmHWM across reports for each model; host RSS only, not VRAM",
                "peak RSS (MiB)",
                &memory_bars,
            ),
        ),
        (
            "training_throughput.svg".to_string(),
            svg_bar_chart(
                "Bounded training throughput",
                "Median update tokens/s from included training_benchmark reports only; not full training curves",
                "training tokens / s",
                &training_bars,
            ),
        ),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn svg_escapes_labels_and_marks_missing_values() {
        let svg = svg_bar_chart(
            "Test <title> & plot",
            "sub",
            "axis",
            &[
                Bar {
                    label: "a&b",
                    value: Some(2.0),
                    display: "2.0".into(),
                },
                Bar {
                    label: "missing",
                    value: None,
                    display: "n/a".into(),
                },
            ],
        );
        assert!(svg.contains("Test &lt;title&gt; &amp; plot"));
        assert!(svg.contains("a&amp;b"));
        assert!(svg.contains("n/a"));
        assert!(svg.contains("</svg>"));
        assert!(svg.contains("#4c78a8"));
    }

    #[test]
    fn rejects_unknown_reports() {
        let value = serde_json::json!({"format_version": 1, "tool": "orvaxis-tiny-eval", "operation": "bogus"});
        assert!(parse_report(value).is_err());
        let value = serde_json::json!({"format_version": 2, "tool": "orvaxis-tiny-eval", "operation": "heldout_evaluation"});
        assert!(parse_report(value).is_err());
    }
}
