//! Reproducible held-out evaluation, fixed prompt suites, benchmarks, and
//! experiment summaries for portable OxyGPT decoder bundles.

pub mod bench;
pub mod context;
pub mod heldout;
pub mod identity;
pub mod metrics;
pub mod prompts;
pub mod qualitative;
pub mod report;

pub use bench::{
    InferenceBenchOptions, InferenceBenchReport, InferenceBenchRun, InferenceBenchSummary,
    InferenceBenchmark, TrainBenchSummary, TrainBenchUpdate, TrainingBenchReport,
    benchmark_inference,
};
pub use context::{
    BURN_VERSION, BackendInfo, HardwareInfo, MemoryInfo, ProcessMemory, sha256_file, sha256_hex,
};
pub use heldout::{
    EVALUATION_TOOL, HELDOUT_REPORT_FORMAT_VERSION, HeldoutOptions, HeldoutReport, HeldoutResult,
    HeldoutSettings, HeldoutTiming, WindowSpec, evaluate_heldout, select_fixed_windows,
    validate_bundle_dataset_tokenizer, validation_reader,
};
pub use identity::{BundleIdentity, DatasetIdentity, IdentityChecks, SourceIdentity};
pub use metrics::{LN_2, LossMetrics, cross_entropy_sum};
pub use prompts::{
    PROMPT_SUITE_FORMAT_VERSION, Prompt, PromptResult, PromptSuite, PromptSuiteReport,
    PromptTiming, SamplingSettings, SuiteIdentity, run_prompt_suite,
};
pub use qualitative::{
    ASSESSMENT_FORMAT_VERSION, AssessmentFile, AssessmentIdentity, DimensionAssessment, Dimensions,
    MissingDimensions, PromptAssessment, PromptAssessmentOut, QualitativeReport,
    REQUIRED_DIMENSIONS, build_qualitative_report, required_dimensions,
};
pub use report::{
    ParsedReport, SummaryArtifacts, SummaryDocument, SummaryInput, SummaryModel, SummarySource,
    build_summary, parse_report,
};
