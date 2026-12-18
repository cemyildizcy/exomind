"""Conversation-level statistical significance testing for ExoMind.

Implements:
- Conversation-level aggregation (mean per independent ``dialogue_id`` to
  prevent pseudo-replication across correlated queries or seeds).
- Paired Wilcoxon signed-rank test (``scipy.stats.wilcoxon``, ``alpha=0.05``)
  with safe handling of all-zero differences and rank-biserial effect size.
- Holm-Bonferroni multiple-comparison adjustment via
  ``statsmodels.stats.multitest.multipletests(..., method="holm")``.
- 1,000-iteration conversation-level Bootstrap 95% confidence intervals
  (``seed=42``).
- Explicit hypothesis evaluators for ``H0a/H1a`` (Arm 4 vs Arm 2 and Arm 4 vs
  Arm 3 on MRR + TCR >= 35%) and ``H0b/H1b`` (Arm 5 vs Arm 4 on external CR%).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.stats import rankdata, wilcoxon
from statsmodels.stats.multitest import multipletests


@dataclass(frozen=True)
class BootstrapCI:
    """Bootstrap point estimate and percentile confidence interval."""

    mean: float
    ci_low: float
    ci_high: float
    std_err: float
    n: int
    n_boot: int
    ci_level: float
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WilcoxonResult:
    """Result of a paired Wilcoxon signed-rank test with rank-biserial effect size."""

    statistic: float
    p_value: float
    n_pairs: int
    n_nonzero: int
    rank_biserial: float
    all_zero_diff: bool
    alternative: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PairedComparisonResult:
    """Complete paired statistical comparison between two experimental arms."""

    comparison_id: str
    metric: str
    arm_a: str
    arm_b: str
    scope: str
    n_dialogues: int
    mean_a: float
    mean_b: float
    mean_diff: float
    diff_ci_low: float
    diff_ci_high: float
    wilcoxon_stat: float
    p_raw: float
    p_holm: float
    reject_h0: bool
    rank_biserial: float
    all_zero_diff: bool
    alpha: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ArmSummary:
    """Conversation-level descriptive statistics and 95% Bootstrap CI for an arm."""

    group: dict[str, Any]
    metric: str
    n_dialogues: int
    mean: float
    std: float
    median: float
    iqr: float
    ci_low: float
    ci_high: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HypothesisEvaluation:
    """Formal evaluation of a pre-registered research hypothesis (H1a or H1b)."""

    hypothesis_id: str
    null_hypothesis: str
    alt_hypothesis: str
    supported: bool
    decision: str
    alpha: float
    criteria_checks: dict[str, bool]
    comparisons: list[PairedComparisonResult]
    extra: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "null_hypothesis": self.null_hypothesis,
            "alt_hypothesis": self.alt_hypothesis,
            "supported": self.supported,
            "decision": self.decision,
            "alpha": self.alpha,
            "criteria_checks": dict(self.criteria_checks),
            "comparisons": [c.to_dict() for c in self.comparisons],
            "extra": dict(self.extra),
        }


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Load a UTF-8 JSONL file into a list of dictionaries."""
    file_path = Path(path)
    records: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSON on line {line_no} of {file_path}: {exc}"
                ) from exc
            if not isinstance(obj, dict):
                raise ValueError(
                    f"Expected JSON object on line {line_no} of {file_path}, got {type(obj).__name__}"
                )
            records.append(obj)
    return records


def _extract_numeric(row: Mapping[str, Any], key: str) -> float | None:
    if key not in row or row[key] is None:
        return None
    val = row[key]
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)):
        fval = float(val)
        return None if math.isnan(fval) else fval
    return None


def aggregate_by_dialogue(
    records: Sequence[Mapping[str, Any]],
    metric_key: str,
    filter_fn: Callable[[Mapping[str, Any]], bool] | None = None,
) -> dict[str, float]:
    """Compute conversation-level mean of ``metric_key`` per independent ``dialogue_id``.

    Grouping by ``dialogue_id`` collapses multiple queries (and multiple seeds
    if present in the filtered slice) into a single independent observation per
    dialogue, preventing pseudo-replication.
    """
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in records:
        if filter_fn is not None and not filter_fn(row):
            continue
        dialogue_id = str(row.get("dialogue_id", "")).strip()
        if not dialogue_id:
            raise ValueError("Every record must contain a non-empty 'dialogue_id'.")
        val = _extract_numeric(row, metric_key)
        if val is not None:
            grouped[dialogue_id].append(val)

    return {
        did: float(np.mean(vals))
        for did, vals in sorted(grouped.items())
        if vals
    }


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> BootstrapCI:
    """Compute a deterministic percentile Bootstrap confidence interval for the mean."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("values must be a non-empty 1-D sequence.")
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}.")
    if not (0.0 < ci < 1.0):
        raise ValueError(f"ci must be in (0, 1), got {ci}.")

    n = int(arr.size)
    point_mean = float(np.mean(arr))
    if n == 1:
        return BootstrapCI(
            mean=point_mean,
            ci_low=point_mean,
            ci_high=point_mean,
            std_err=0.0,
            n=1,
            n_boot=n_boot,
            ci_level=ci,
            seed=seed,
        )

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(arr[indices], axis=1)
    alpha = 1.0 - ci
    ci_low = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    std_err = float(np.std(boot_means, ddof=1))

    return BootstrapCI(
        mean=point_mean,
        ci_low=ci_low,
        ci_high=ci_high,
        std_err=std_err,
        n=n,
        n_boot=n_boot,
        ci_level=ci,
        seed=seed,
    )


def paired_bootstrap_diff_ci(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> BootstrapCI:
    """Compute a conversation-level paired Bootstrap CI for ``mean(x - y)``."""
    arr_x = np.asarray(x, dtype=np.float64)
    arr_y = np.asarray(y, dtype=np.float64)
    if arr_x.shape != arr_y.shape or arr_x.ndim != 1 or arr_x.size == 0:
        raise ValueError("x and y must be non-empty 1-D sequences of equal length.")
    return bootstrap_ci(arr_x - arr_y, n_boot=n_boot, ci=ci, seed=seed)


def _rank_biserial_from_diffs(diffs: np.ndarray) -> float:
    """Compute matched-pairs rank-biserial correlation ``r = (W+ - W-) / (W+ + W-)``.

    Returns 0.0 when all differences are zero. Bounded in ``[-1.0, 1.0]``;
    positive values indicate ``x > y``.
    """
    nonzero = diffs[diffs != 0.0]
    if nonzero.size == 0:
        return 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    w_pos = float(np.sum(ranks[nonzero > 0.0]))
    w_neg = float(np.sum(ranks[nonzero < 0.0]))
    total = w_pos + w_neg
    if total <= 0.0:
        return 0.0
    return float((w_pos - w_neg) / total)


def paired_wilcoxon_test(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    alternative: str = "two-sided",
) -> WilcoxonResult:
    """Run paired Wilcoxon signed-rank test with safe all-zero handling and rank-biserial r."""
    arr_x = np.asarray(x, dtype=np.float64)
    arr_y = np.asarray(y, dtype=np.float64)
    if arr_x.shape != arr_y.shape or arr_x.ndim != 1 or arr_x.size == 0:
        raise ValueError("x and y must be non-empty 1-D sequences of equal length.")
    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError(f"Unsupported alternative: {alternative}")

    diffs = arr_x - arr_y
    n_pairs = int(diffs.size)
    nonzero = diffs[diffs != 0.0]
    n_nonzero = int(nonzero.size)

    if n_nonzero == 0:
        return WilcoxonResult(
            statistic=0.0,
            p_value=1.0,
            n_pairs=n_pairs,
            n_nonzero=0,
            rank_biserial=0.0,
            all_zero_diff=True,
            alternative=alternative,
        )

    res = wilcoxon(diffs, zero_method="wilcox", alternative=alternative)
    stat = float(res.statistic)
    p_val = float(res.pvalue)
    if math.isnan(p_val):
        p_val = 1.0

    r_rb = _rank_biserial_from_diffs(diffs)
    return WilcoxonResult(
        statistic=stat,
        p_value=p_val,
        n_pairs=n_pairs,
        n_nonzero=n_nonzero,
        rank_biserial=r_rb,
        all_zero_diff=False,
        alternative=alternative,
    )


def apply_holm_bonferroni(
    p_values: Sequence[float],
    *,
    alpha: float = 0.05,
) -> tuple[list[float], list[bool]]:
    """Apply Holm-Bonferroni multiple-comparison adjustment."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    if len(p_values) == 0:
        return [], []
    reject, p_adj, _, _ = multipletests(
        np.asarray(p_values, dtype=np.float64),
        alpha=alpha,
        method="holm",
    )
    return [float(p) for p in p_adj], [bool(r) for r in reject]


def align_dialogue_pairs(
    map_a: Mapping[str, float],
    map_b: Mapping[str, float],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Intersect and align two ``dialogue_id -> value`` maps deterministically."""
    common_ids = sorted(set(map_a.keys()).intersection(map_b.keys()))
    if not common_ids:
        raise ValueError("No overlapping dialogue_ids found for paired comparison.")
    arr_a = np.asarray([map_a[did] for did in common_ids], dtype=np.float64)
    arr_b = np.asarray([map_b[did] for did in common_ids], dtype=np.float64)
    return common_ids, arr_a, arr_b


def run_paired_comparisons(
    specs: Sequence[Mapping[str, Any]],
    *,
    alpha: float = 0.05,
    n_boot: int = 1000,
    seed: int = 42,
) -> list[PairedComparisonResult]:
    """Execute a family of paired conversation-level comparisons with joint Holm adjustment.

    Each item in ``specs`` must contain:
    - ``comparison_id`` (str)
    - ``metric`` (str)
    - ``arm_a`` (str), ``arm_b`` (str)
    - ``scope`` (str)
    - ``map_a`` (Mapping[str, float]): dialogue_id -> value for arm A
    - ``map_b`` (Mapping[str, float]): dialogue_id -> value for arm B
    - optional ``alternative`` (default ``"two-sided"``)
    """
    if not specs:
        return []

    raw_entries: list[dict[str, Any]] = []
    raw_p_values: list[float] = []

    for idx, spec in enumerate(specs):
        common_ids, arr_a, arr_b = align_dialogue_pairs(spec["map_a"], spec["map_b"])
        alt = str(spec.get("alternative", "two-sided"))
        w_res = paired_wilcoxon_test(arr_a, arr_b, alternative=alt)
        b_ci = paired_bootstrap_diff_ci(
            arr_a, arr_b, n_boot=n_boot, ci=1.0 - alpha, seed=seed + idx
        )
        raw_p_values.append(w_res.p_value)
        raw_entries.append(
            {
                "comparison_id": str(spec["comparison_id"]),
                "metric": str(spec["metric"]),
                "arm_a": str(spec["arm_a"]),
                "arm_b": str(spec["arm_b"]),
                "scope": str(spec.get("scope", "overall")),
                "n_dialogues": len(common_ids),
                "mean_a": float(np.mean(arr_a)),
                "mean_b": float(np.mean(arr_b)),
                "mean_diff": b_ci.mean,
                "diff_ci_low": b_ci.ci_low,
                "diff_ci_high": b_ci.ci_high,
                "wilcoxon_stat": w_res.statistic,
                "p_raw": w_res.p_value,
                "rank_biserial": w_res.rank_biserial,
                "all_zero_diff": w_res.all_zero_diff,
            }
        )

    p_adj_list, reject_list = apply_holm_bonferroni(raw_p_values, alpha=alpha)

    results: list[PairedComparisonResult] = []
    for entry, p_holm, reject in zip(raw_entries, p_adj_list, reject_list):
        results.append(
            PairedComparisonResult(
                comparison_id=entry["comparison_id"],
                metric=entry["metric"],
                arm_a=entry["arm_a"],
                arm_b=entry["arm_b"],
                scope=entry["scope"],
                n_dialogues=entry["n_dialogues"],
                mean_a=entry["mean_a"],
                mean_b=entry["mean_b"],
                mean_diff=entry["mean_diff"],
                diff_ci_low=entry["diff_ci_low"],
                diff_ci_high=entry["diff_ci_high"],
                wilcoxon_stat=entry["wilcoxon_stat"],
                p_raw=entry["p_raw"],
                p_holm=p_holm,
                reject_h0=reject,
                rank_biserial=entry["rank_biserial"],
                all_zero_diff=entry["all_zero_diff"],
                alpha=alpha,
            )
        )
    return results


def summarize_arm_metrics(
    records: Sequence[Mapping[str, Any]],
    *,
    group_keys: Sequence[str],
    metric_keys: Sequence[str],
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> list[ArmSummary]:
    """Summarize conversation-level metrics grouped by ``group_keys`` (e.g. ``arm_id``, ``dataset``)."""
    buckets: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in records:
        key_tuple = tuple(row.get(k) for k in group_keys)
        buckets[key_tuple].append(row)

    summaries: list[ArmSummary] = []
    sorted_keys = sorted(buckets.keys(), key=lambda t: tuple(str(x) for x in t))

    for g_idx, key_tuple in enumerate(sorted_keys):
        group_rows = buckets[key_tuple]
        group_dict = {k: v for k, v in zip(group_keys, key_tuple)}
        for m_idx, metric in enumerate(metric_keys):
            dlg_map = aggregate_by_dialogue(group_rows, metric)
            if not dlg_map:
                continue
            vals = np.asarray(list(dlg_map.values()), dtype=np.float64)
            b_ci = bootstrap_ci(vals, n_boot=n_boot, ci=ci, seed=seed + g_idx * 31 + m_idx)
            q25, q50, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
            std_val = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
            summaries.append(
                ArmSummary(
                    group=group_dict,
                    metric=metric,
                    n_dialogues=int(vals.size),
                    mean=b_ci.mean,
                    std=std_val,
                    median=float(q50),
                    iqr=float(q75 - q25),
                    ci_low=b_ci.ci_low,
                    ci_high=b_ci.ci_high,
                )
            )
    return summaries


def evaluate_h1a(
    retrieval_rows: Sequence[Mapping[str, Any]],
    *,
    tcr_threshold: float = 0.35,
    alpha: float = 0.05,
    n_boot: int = 1000,
    seed: int = 42,
    budget_total: int | None = None,
) -> HypothesisEvaluation:
    """Evaluate H0a vs H1a on conversation-level MRR and TCR.

    H1a requires:
    1. Arm 4 significantly outperforms Arm 2 on conversation-level MRR
       (Holm-Bonferroni adjusted ``p < alpha`` and ``mean_diff > 0``).
    2. Arm 4 significantly outperforms Arm 3 on conversation-level MRR
       (Holm-Bonferroni adjusted ``p < alpha`` and ``mean_diff > 0``).
    3. Arm 4 achieves mean conversation-level Token Compression Ratio
       ``TCR >= tcr_threshold`` (default 0.35, i.e., 35%).
    """
    filtered = [
        r
        for r in retrieval_rows
        if budget_total is None or r.get("budget_total") == budget_total
    ]

    arm4_mrr = aggregate_by_dialogue(filtered, "mrr", lambda r: r.get("arm_id") == "arm4")
    arm2_mrr = aggregate_by_dialogue(filtered, "mrr", lambda r: r.get("arm_id") == "arm2")
    arm3_mrr = aggregate_by_dialogue(filtered, "mrr", lambda r: r.get("arm_id") == "arm3")
    arm4_tcr = aggregate_by_dialogue(filtered, "tcr", lambda r: r.get("arm_id") == "arm4")

    specs = [
        {
            "comparison_id": "H1a_arm4_vs_arm2_mrr",
            "metric": "mrr",
            "arm_a": "arm4",
            "arm_b": "arm2",
            "scope": "overall",
            "map_a": arm4_mrr,
            "map_b": arm2_mrr,
        },
        {
            "comparison_id": "H1a_arm4_vs_arm3_mrr",
            "metric": "mrr",
            "arm_a": "arm4",
            "arm_b": "arm3",
            "scope": "overall",
            "map_a": arm4_mrr,
            "map_b": arm3_mrr,
        },
    ]

    comparisons = run_paired_comparisons(specs, alpha=alpha, n_boot=n_boot, seed=seed)
    c_vs_arm2, c_vs_arm3 = comparisons[0], comparisons[1]

    tcr_ci = bootstrap_ci(list(arm4_tcr.values()), n_boot=n_boot, ci=1.0 - alpha, seed=seed + 99)

    checks = {
        "arm4_gt_arm2_mrr_significant": bool(c_vs_arm2.reject_h0 and c_vs_arm2.mean_diff > 0.0),
        "arm4_gt_arm3_mrr_significant": bool(c_vs_arm3.reject_h0 and c_vs_arm3.mean_diff > 0.0),
        "arm4_tcr_meets_threshold": bool(tcr_ci.mean >= tcr_threshold),
    }
    supported = all(checks.values())
    decision = "REJECT_H0a_SUPPORT_H1a" if supported else "FAIL_TO_REJECT_H0a"

    return HypothesisEvaluation(
        hypothesis_id="H1a",
        null_hypothesis=(
            "H0a: Arm 4 (Full Cognitive MCDM) does not improve conversation-level MRR over "
            "Arm 2 (Semantic-Only) or Arm 3 (Semantic+Graph without Decay), or fails TCR >= 35%."
        ),
        alt_hypothesis=(
            "H1a: Arm 4 significantly improves conversation-level MRR over both Arm 2 and Arm 3 "
            "(Holm-Bonferroni adjusted p < 0.05) while maintaining TCR >= 35%."
        ),
        supported=supported,
        decision=decision,
        alpha=alpha,
        criteria_checks=checks,
        comparisons=comparisons,
        extra={
            "tcr_threshold": tcr_threshold,
            "arm4_tcr_bootstrap": tcr_ci.to_dict(),
        },
    )


def evaluate_h1b(
    llm_rows: Sequence[Mapping[str, Any]],
    *,
    cr_field: str = "external_cr_violated",
    alpha: float = 0.05,
    n_boot: int = 1000,
    seed: int = 42,
    dataset: str | None = "tr_rules",
) -> HypothesisEvaluation:
    """Evaluate H0b vs H1b on conversation-level external Rule Contradiction Rate (CR%).

    H1b requires that Arm 5 (Full Cognitive MCDM + Deterministic Contradiction Gate)
    achieves a statistically significantly lower conversation-level external CR%
    than Arm 4 (Full Cognitive MCDM without Contradiction Gate) under paired
    Wilcoxon signed-rank test with Holm-Bonferroni adjustment (overall and per-LLM
    family tests reported; primary decision uses the overall pooled dialogue-level
    comparison and reports per-model breakdowns).
    """
    filtered = [
        r
        for r in llm_rows
        if dataset is None or r.get("dataset") == dataset
    ]

    arm5_overall = aggregate_by_dialogue(
        filtered, cr_field, lambda r: r.get("arm_id") == "arm5"
    )
    arm4_overall = aggregate_by_dialogue(
        filtered, cr_field, lambda r: r.get("arm_id") == "arm4"
    )

    specs: list[dict[str, Any]] = [
        {
            "comparison_id": "H1b_arm5_vs_arm4_cr_overall",
            "metric": cr_field,
            "arm_a": "arm5",
            "arm_b": "arm4",
            "scope": "overall",
            "map_a": arm5_overall,
            "map_b": arm4_overall,
        }
    ]

    models = sorted({str(r.get("model_name", "")) for r in filtered if r.get("model_name")})
    for model_name in models:
        m_arm5 = aggregate_by_dialogue(
            filtered,
            cr_field,
            lambda r, m=model_name: r.get("arm_id") == "arm5" and r.get("model_name") == m,
        )
        m_arm4 = aggregate_by_dialogue(
            filtered,
            cr_field,
            lambda r, m=model_name: r.get("arm_id") == "arm4" and r.get("model_name") == m,
        )
        if set(m_arm5.keys()).intersection(m_arm4.keys()):
            specs.append(
                {
                    "comparison_id": f"H1b_arm5_vs_arm4_cr_{model_name}",
                    "metric": cr_field,
                    "arm_a": "arm5",
                    "arm_b": "arm4",
                    "scope": model_name,
                    "map_a": m_arm5,
                    "map_b": m_arm4,
                }
            )

    comparisons = run_paired_comparisons(specs, alpha=alpha, n_boot=n_boot, seed=seed)
    overall_cmp = comparisons[0]

    arm5_ci = bootstrap_ci(list(arm5_overall.values()), n_boot=n_boot, ci=1.0 - alpha, seed=seed + 77)
    arm4_ci = bootstrap_ci(list(arm4_overall.values()), n_boot=n_boot, ci=1.0 - alpha, seed=seed + 78)

    checks = {
        "arm5_lt_arm4_cr_overall_significant": bool(
            overall_cmp.reject_h0 and overall_cmp.mean_diff < 0.0
        ),
    }
    for cmp_res in comparisons[1:]:
        checks[f"arm5_lt_arm4_cr_{cmp_res.scope}_significant"] = bool(
            cmp_res.reject_h0 and cmp_res.mean_diff < 0.0
        )

    supported = checks["arm5_lt_arm4_cr_overall_significant"]
    decision = "REJECT_H0b_SUPPORT_H1b" if supported else "FAIL_TO_REJECT_H0b"

    return HypothesisEvaluation(
        hypothesis_id="H1b",
        null_hypothesis=(
            "H0b: Arm 5 (with Deterministic Contradiction Gate) does not reduce "
            "conversation-level external CR% compared to Arm 4 (without gate)."
        ),
        alt_hypothesis=(
            "H1b: Arm 5 significantly reduces conversation-level external CR% compared "
            "to Arm 4 (Holm-Bonferroni adjusted p < 0.05)."
        ),
        supported=supported,
        decision=decision,
        alpha=alpha,
        criteria_checks=checks,
        comparisons=comparisons,
        extra={
            "dataset": dataset,
            "cr_field": cr_field,
            "arm5_cr_pct_mean": arm5_ci.mean * 100.0,
            "arm4_cr_pct_mean": arm4_ci.mean * 100.0,
            "arm5_cr_bootstrap": arm5_ci.to_dict(),
            "arm4_cr_bootstrap": arm4_ci.to_dict(),
        },
    )
