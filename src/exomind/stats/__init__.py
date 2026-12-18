"""Statistical significance testing and hypothesis evaluation for ExoMind."""

from exomind.stats.significance import (
    ArmSummary,
    BootstrapCI,
    HypothesisEvaluation,
    PairedComparisonResult,
    WilcoxonResult,
    aggregate_by_dialogue,
    apply_holm_bonferroni,
    bootstrap_ci,
    evaluate_h1a,
    evaluate_h1b,
    load_jsonl,
    paired_bootstrap_diff_ci,
    paired_wilcoxon_test,
    run_paired_comparisons,
    summarize_arm_metrics,
)

__all__ = [
    "ArmSummary",
    "BootstrapCI",
    "HypothesisEvaluation",
    "PairedComparisonResult",
    "WilcoxonResult",
    "aggregate_by_dialogue",
    "apply_holm_bonferroni",
    "bootstrap_ci",
    "evaluate_h1a",
    "evaluate_h1b",
    "load_jsonl",
    "paired_bootstrap_diff_ci",
    "paired_wilcoxon_test",
    "run_paired_comparisons",
    "summarize_arm_metrics",
]
