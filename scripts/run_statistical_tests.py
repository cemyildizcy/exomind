"""Run conversation-level statistical significance tests and emit publication tables.

Reads ONLY real experimental raw logs from ``results/raw_logs/`` and writes
machine-readable JSON + CSV + Markdown + LaTeX tables to ``results/tables/``.
Zero hardcoded or synthetic numbers are ever emitted.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from exomind.stats import (
    ArmSummary,
    PairedComparisonResult,
    aggregate_by_dialogue,
    evaluate_h1a,
    evaluate_h1b,
    load_jsonl,
    run_paired_comparisons,
    summarize_arm_metrics,
)

ARM_LABELS: dict[str, str] = {
    "arm1": "Arm 1 (Sliding Window)",
    "arm2": "Arm 2 (Semantic-Only)",
    "arm3": "Arm 3 (Semantic+Graph)",
    "arm4": "Arm 4 (Full Cognitive MCDM)",
    "arm5": "Arm 5 (MCDM + Contradiction Gate)",
}


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _write_markdown_table(
    path: Path,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    title: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# {title}",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _latex_escape(text: str) -> str:
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def _write_latex_table(
    path: Path,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    caption: str,
    label: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    col_spec = "l" + "r" * (len(headers) - 1)
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{_latex_escape(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        " & ".join(_latex_escape(h) for h in headers) + " \\\\",
        "\\midrule",
    ]
    for r in rows:
        lines.append(" & ".join(_latex_escape(c) for c in r) + " \\\\")
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _fmt_ci(mean: float, lo: float, hi: float, scale: float = 1.0, decimals: int = 4) -> str:
    return f"{mean * scale:.{decimals}f} [{lo * scale:.{decimals}f}, {hi * scale:.{decimals}f}]"


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _build_retrieval_section(
    rows: list[dict[str, Any]],
    out_dir: Path,
    *,
    alpha: float,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    metrics = ("mrr", "recall_at_5", "tcr", "latency_ms", "eta_sem", "eta_temp", "eta_graph")
    overall_summaries = summarize_arm_metrics(
        rows, group_keys=("arm_id",), metric_keys=metrics, n_boot=n_boot, seed=seed
    )
    per_dataset_summaries = summarize_arm_metrics(
        rows, group_keys=("dataset", "arm_id"), metric_keys=metrics, n_boot=n_boot, seed=seed
    )

    # Index summaries by (scope, arm_id, metric)
    idx_map: dict[tuple[str, str, str], ArmSummary] = {}
    for s in overall_summaries:
        idx_map[("overall", str(s.group["arm_id"]), s.metric)] = s
    for s in per_dataset_summaries:
        idx_map[(str(s.group["dataset"]), str(s.group["arm_id"]), s.metric)] = s

    datasets = sorted({str(r.get("dataset", "")) for r in rows if r.get("dataset")})
    arms = sorted({str(r.get("arm_id", "")) for r in rows if r.get("arm_id")})
    scopes = ["overall"] + datasets

    csv_rows: list[dict[str, Any]] = []
    md_rows: list[list[str]] = []
    for scope in scopes:
        for arm in arms:
            mrr_s = idx_map.get((scope, arm, "mrr"))
            rec_s = idx_map.get((scope, arm, "recall_at_5"))
            tcr_s = idx_map.get((scope, arm, "tcr"))
            lat_s = idx_map.get((scope, arm, "latency_ms"))
            if mrr_s is None:
                continue
            csv_rows.append(
                {
                    "scope": scope,
                    "arm_id": arm,
                    "arm_label": ARM_LABELS.get(arm, arm),
                    "n_dialogues": mrr_s.n_dialogues,
                    "mrr_mean": round(mrr_s.mean, 6),
                    "mrr_ci_low": round(mrr_s.ci_low, 6),
                    "mrr_ci_high": round(mrr_s.ci_high, 6),
                    "recall5_mean": round(rec_s.mean, 6) if rec_s else "",
                    "recall5_ci_low": round(rec_s.ci_low, 6) if rec_s else "",
                    "recall5_ci_high": round(rec_s.ci_high, 6) if rec_s else "",
                    "tcr_pct_mean": round(tcr_s.mean * 100.0, 4) if tcr_s else "",
                    "tcr_pct_ci_low": round(tcr_s.ci_low * 100.0, 4) if tcr_s else "",
                    "tcr_pct_ci_high": round(tcr_s.ci_high * 100.0, 4) if tcr_s else "",
                    "latency_ms_mean": round(lat_s.mean, 4) if lat_s else "",
                }
            )
            md_rows.append(
                [
                    scope,
                    ARM_LABELS.get(arm, arm),
                    str(mrr_s.n_dialogues),
                    _fmt_ci(mrr_s.mean, mrr_s.ci_low, mrr_s.ci_high, 1.0, 4),
                    _fmt_ci(rec_s.mean, rec_s.ci_low, rec_s.ci_high, 1.0, 4) if rec_s else "-",
                    _fmt_ci(tcr_s.mean, tcr_s.ci_low, tcr_s.ci_high, 100.0, 2) + "%" if tcr_s else "-",
                    f"{lat_s.mean:.2f}" if lat_s else "-",
                ]
            )

    headers = ["Scope", "Arm", "N (Dialogues)", "MRR [95% CI]", "Recall@5 [95% CI]", "TCR% [95% CI]", "Latency (ms)"]
    _write_csv(
        out_dir / "table1_ablation_retrieval.csv",
        list(csv_rows[0].keys()) if csv_rows else ["scope", "arm_id"],
        csv_rows,
    )
    _write_markdown_table(
        out_dir / "table1_ablation_retrieval.md",
        headers,
        md_rows,
        "Table 1: 5-Arm Retrieval Ablation (Conversation-Level Mean & 95% Bootstrap CI)",
    )
    _write_latex_table(
        out_dir / "table1_ablation_retrieval.tex",
        headers,
        md_rows,
        "5-Arm Retrieval Ablation across Hold-Out Test Split (Conversation-Level Mean and 95% Bootstrap CI).",
        "tab:ablation_retrieval",
    )

    # Evaluate H1a formally + extra paired comparisons (Arm 4 vs Arm 1/2/3 on MRR & Recall@5, per dataset)
    h1a = evaluate_h1a(rows, tcr_threshold=0.35, alpha=alpha, n_boot=n_boot, seed=seed)

    extra_specs: list[dict[str, Any]] = []
    for scope in scopes:
        scope_rows = rows if scope == "overall" else [r for r in rows if r.get("dataset") == scope]
        for metric in ("mrr", "recall_at_5"):
            m_arm4 = aggregate_by_dialogue(scope_rows, metric, lambda r: r.get("arm_id") == "arm4")
            for base_arm in ("arm1", "arm2", "arm3"):
                m_base = aggregate_by_dialogue(
                    scope_rows, metric, lambda r, b=base_arm: r.get("arm_id") == b
                )
                if set(m_arm4.keys()).intersection(m_base.keys()):
                    extra_specs.append(
                        {
                            "comparison_id": f"{scope}_arm4_vs_{base_arm}_{metric}",
                            "metric": metric,
                            "arm_a": "arm4",
                            "arm_b": base_arm,
                            "scope": scope,
                            "map_a": m_arm4,
                            "map_b": m_base,
                        }
                    )

    extra_comparisons = run_paired_comparisons(extra_specs, alpha=alpha, n_boot=n_boot, seed=seed)

    budget_violations = sum(
        1 for r in rows if int(r.get("l_used", 0)) > int(r.get("budget_total", 0))
    )

    return {
        "n_rows": len(rows),
        "n_dialogues": len({str(r["dialogue_id"]) for r in rows}),
        "budget_violations": budget_violations,
        "overall_summaries": [s.to_dict() for s in overall_summaries],
        "per_dataset_summaries": [s.to_dict() for s in per_dataset_summaries],
        "h1a": h1a.to_dict(),
        "paired_comparisons": [c.to_dict() for c in extra_comparisons],
    }


def _build_llm_section(
    rows: list[dict[str, Any]],
    out_dir: Path,
    *,
    alpha: float,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    metrics = ("external_cr_violated", "internal_violated", "internal_regenerated", "llm_latency_ms")
    tr_rows = [r for r in rows if r.get("dataset") == "tr_rules"]
    summaries_all = summarize_arm_metrics(
        rows, group_keys=("dataset", "model_name", "arm_id"), metric_keys=metrics, n_boot=n_boot, seed=seed
    )

    idx_map: dict[tuple[str, str, str, str], ArmSummary] = {}
    for s in summaries_all:
        idx_map[
            (str(s.group["dataset"]), str(s.group["model_name"]), str(s.group["arm_id"]), s.metric)
        ] = s

    datasets = sorted({str(r.get("dataset", "")) for r in rows if r.get("dataset")})
    models = sorted({str(r.get("model_name", "")) for r in rows if r.get("model_name")})
    arms = sorted({str(r.get("arm_id", "")) for r in rows if r.get("arm_id")})

    csv_rows: list[dict[str, Any]] = []
    md_rows: list[list[str]] = []
    for ds in datasets:
        for model in models:
            for arm in arms:
                cr_s = idx_map.get((ds, model, arm, "external_cr_violated"))
                int_s = idx_map.get((ds, model, arm, "internal_violated"))
                reg_s = idx_map.get((ds, model, arm, "internal_regenerated"))
                lat_s = idx_map.get((ds, model, arm, "llm_latency_ms"))
                if cr_s is None and lat_s is None:
                    continue
                n_dlg = cr_s.n_dialogues if cr_s else (lat_s.n_dialogues if lat_s else 0)
                csv_rows.append(
                    {
                        "dataset": ds,
                        "model_name": model,
                        "arm_id": arm,
                        "n_dialogues": n_dlg,
                        "external_cr_pct_mean": round(cr_s.mean * 100.0, 4) if cr_s else "",
                        "external_cr_pct_ci_low": round(cr_s.ci_low * 100.0, 4) if cr_s else "",
                        "external_cr_pct_ci_high": round(cr_s.ci_high * 100.0, 4) if cr_s else "",
                        "internal_viol_pct": round(int_s.mean * 100.0, 4) if int_s else "",
                        "regen_pct": round(reg_s.mean * 100.0, 4) if reg_s else "",
                        "llm_latency_ms_mean": round(lat_s.mean, 2) if lat_s else "",
                    }
                )
                md_rows.append(
                    [
                        ds,
                        model,
                        arm,
                        str(n_dlg),
                        _fmt_ci(cr_s.mean, cr_s.ci_low, cr_s.ci_high, 100.0, 2) + "%" if cr_s else "-",
                        f"{reg_s.mean * 100.0:.2f}%" if reg_s else "-",
                        f"{lat_s.mean:.1f}" if lat_s else "-",
                    ]
                )

    headers = ["Dataset", "LLM", "Arm", "N (Dialogues)", "External CR% [95% CI]", "Regen%", "LLM Latency (ms)"]
    _write_csv(
        out_dir / "table3_llm_contradiction.csv",
        list(csv_rows[0].keys()) if csv_rows else ["dataset", "model_name", "arm_id"],
        csv_rows,
    )
    _write_markdown_table(
        out_dir / "table3_llm_contradiction.md",
        headers,
        md_rows,
        "Table 3: End-to-End Frozen GPU LLM External Rule Contradiction Rate (CR%)",
    )
    _write_latex_table(
        out_dir / "table3_llm_contradiction.tex",
        headers,
        md_rows,
        "End-to-End Frozen GPU LLM External Contradiction Rate (CR\\%) and Regeneration Rate.",
        "tab:llm_contradiction",
    )

    h1b = evaluate_h1b(tr_rows if tr_rows else rows, alpha=alpha, n_boot=n_boot, seed=seed, dataset="tr_rules" if tr_rows else None)
    budget_violations = sum(
        1 for r in rows if int(r.get("l_used", 0)) > int(r.get("budget_total", 0))
    )

    return {
        "n_rows": len(rows),
        "n_dialogues": len({str(r["dialogue_id"]) for r in rows}),
        "budget_violations": budget_violations,
        "summaries": [s.to_dict() for s in summaries_all],
        "h1b": h1b.to_dict(),
    }


def _build_budget_section(
    rows: list[dict[str, Any]],
    out_dir: Path,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    metrics = ("mrr", "recall_at_5", "tcr", "l_used", "latency_ms")
    summaries = summarize_arm_metrics(
        rows, group_keys=("budget_total", "arm_id"), metric_keys=metrics, n_boot=n_boot, seed=seed
    )
    idx_map: dict[tuple[int, str, str], ArmSummary] = {}
    for s in summaries:
        idx_map[(int(s.group["budget_total"]), str(s.group["arm_id"]), s.metric)] = s

    budgets = sorted({int(r["budget_total"]) for r in rows if "budget_total" in r})
    arms = sorted({str(r["arm_id"]) for r in rows if "arm_id" in r})

    csv_rows: list[dict[str, Any]] = []
    md_rows: list[list[str]] = []
    for b in budgets:
        for arm in arms:
            mrr_s = idx_map.get((b, arm, "mrr"))
            rec_s = idx_map.get((b, arm, "recall_at_5"))
            tcr_s = idx_map.get((b, arm, "tcr"))
            lat_s = idx_map.get((b, arm, "latency_ms"))
            if mrr_s is None:
                continue
            csv_rows.append(
                {
                    "budget_total": b,
                    "arm_id": arm,
                    "n_dialogues": mrr_s.n_dialogues,
                    "mrr_mean": round(mrr_s.mean, 6),
                    "mrr_ci_low": round(mrr_s.ci_low, 6),
                    "mrr_ci_high": round(mrr_s.ci_high, 6),
                    "recall5_mean": round(rec_s.mean, 6) if rec_s else "",
                    "tcr_pct_mean": round(tcr_s.mean * 100.0, 4) if tcr_s else "",
                    "latency_ms_mean": round(lat_s.mean, 4) if lat_s else "",
                }
            )
            md_rows.append(
                [
                    str(b),
                    arm,
                    str(mrr_s.n_dialogues),
                    _fmt_ci(mrr_s.mean, mrr_s.ci_low, mrr_s.ci_high, 1.0, 4),
                    f"{rec_s.mean:.4f}" if rec_s else "-",
                    f"{tcr_s.mean * 100.0:.2f}%" if tcr_s else "-",
                    f"{lat_s.mean:.2f}" if lat_s else "-",
                ]
            )

    headers = ["Budget (Tokens)", "Arm", "N (Dialogues)", "MRR [95% CI]", "Recall@5", "TCR%", "Latency (ms)"]
    _write_csv(
        out_dir / "table4_budget_sensitivity.csv",
        list(csv_rows[0].keys()) if csv_rows else ["budget_total", "arm_id"],
        csv_rows,
    )
    _write_markdown_table(
        out_dir / "table4_budget_sensitivity.md",
        headers,
        md_rows,
        "Table 4: RQ3 Token Budget Sensitivity Analysis (B in {500, 1000, 1500, 2000})",
    )
    _write_latex_table(
        out_dir / "table4_budget_sensitivity.tex",
        headers,
        md_rows,
        "RQ3 Token Budget Sensitivity Analysis across Arms 1--5.",
        "tab:budget_sensitivity",
    )

    return {
        "n_rows": len(rows),
        "budgets": budgets,
        "summaries": [s.to_dict() for s in summaries],
    }


def _write_hypothesis_table(
    comparisons: Sequence[Mapping[str, Any]],
    out_dir: Path,
) -> None:
    headers = [
        "Comparison",
        "Scope",
        "Metric",
        "N",
        "Mean A",
        "Mean B",
        "Diff [95% CI]",
        "p_raw",
        "p_holm",
        "r_rb",
        "Reject H0",
    ]
    csv_rows: list[dict[str, Any]] = []
    md_rows: list[list[str]] = []
    for c in comparisons:
        csv_rows.append(
            {
                "comparison_id": c["comparison_id"],
                "scope": c["scope"],
                "metric": c["metric"],
                "n_dialogues": c["n_dialogues"],
                "mean_a": round(float(c["mean_a"]), 6),
                "mean_b": round(float(c["mean_b"]), 6),
                "mean_diff": round(float(c["mean_diff"]), 6),
                "diff_ci_low": round(float(c["diff_ci_low"]), 6),
                "diff_ci_high": round(float(c["diff_ci_high"]), 6),
                "p_raw": float(c["p_raw"]),
                "p_holm": float(c["p_holm"]),
                "rank_biserial": round(float(c["rank_biserial"]), 4),
                "reject_h0": bool(c["reject_h0"]),
            }
        )
        md_rows.append(
            [
                str(c["comparison_id"]),
                str(c["scope"]),
                str(c["metric"]),
                str(c["n_dialogues"]),
                f"{float(c['mean_a']):.4f}",
                f"{float(c['mean_b']):.4f}",
                _fmt_ci(float(c["mean_diff"]), float(c["diff_ci_low"]), float(c["diff_ci_high"]), 1.0, 4),
                _fmt_p(float(c["p_raw"])),
                _fmt_p(float(c["p_holm"])),
                f"{float(c['rank_biserial']):+.3f}",
                "YES" if c["reject_h0"] else "NO",
            ]
        )

    _write_csv(
        out_dir / "table2_hypothesis_tests.csv",
        list(csv_rows[0].keys()) if csv_rows else ["comparison_id"],
        csv_rows,
    )
    _write_markdown_table(
        out_dir / "table2_hypothesis_tests.md",
        headers,
        md_rows,
        "Table 2: Paired Wilcoxon Signed-Rank Tests with Holm-Bonferroni Adjustment & Rank-Biserial r",
    )
    _write_latex_table(
        out_dir / "table2_hypothesis_tests.tex",
        headers,
        md_rows,
        "Paired Conversation-Level Wilcoxon Signed-Rank Tests with Holm-Bonferroni Adjustment.",
        "tab:hypothesis_tests",
    )


def _load_optional_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ExoMind statistical significance tests.")
    parser.add_argument("--raw-logs-dir", type=Path, default=Path("results/raw_logs"))
    parser.add_argument("--calibration-dir", type=Path, default=Path("results/calibration"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--require-all",
        action="store_true",
        help="Fail with non-zero exit if any primary raw log JSONL is missing.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "alpha": args.alpha,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "available_artifacts": {},
    }

    retrieval_path = args.raw_logs_dir / "retrieval_ablation_test.jsonl"
    budget_path = args.raw_logs_dir / "budget_sensitivity_test.jsonl"
    llm_path = args.raw_logs_dir / "llm_generation_test.jsonl"

    if args.require_all:
        for p in (retrieval_path, budget_path, llm_path):
            if not p.exists():
                raise FileNotFoundError(f"Required raw log not found: {p}")

    all_hypothesis_rows: list[Mapping[str, Any]] = []

    if retrieval_path.exists():
        ret_rows = load_jsonl(retrieval_path)
        ret_sec = _build_retrieval_section(
            ret_rows, args.out_dir, alpha=args.alpha, n_boot=args.n_boot, seed=args.seed
        )
        summary["retrieval_ablation"] = ret_sec
        summary["available_artifacts"]["retrieval_ablation_test.jsonl"] = len(ret_rows)
        all_hypothesis_rows.extend(ret_sec["h1a"]["comparisons"])
        all_hypothesis_rows.extend(ret_sec["paired_comparisons"])

    if llm_path.exists():
        llm_rows = load_jsonl(llm_path)
        llm_sec = _build_llm_section(
            llm_rows, args.out_dir, alpha=args.alpha, n_boot=args.n_boot, seed=args.seed
        )
        summary["llm_generation"] = llm_sec
        summary["available_artifacts"]["llm_generation_test.jsonl"] = len(llm_rows)
        all_hypothesis_rows.extend(llm_sec["h1b"]["comparisons"])

    if budget_path.exists():
        bud_rows = load_jsonl(budget_path)
        bud_sec = _build_budget_section(bud_rows, args.out_dir, n_boot=args.n_boot, seed=args.seed)
        summary["budget_sensitivity"] = bud_sec
        summary["available_artifacts"]["budget_sensitivity_test.jsonl"] = len(bud_rows)

    if all_hypothesis_rows:
        _write_hypothesis_table(all_hypothesis_rows, args.out_dir)

    # Optional B-plan & calibration artifacts
    bplans: dict[str, Any] = {}
    for name, fname in (
        ("r2_ppr", "r2_ppr_benchmark.json"),
        ("r3_generalization", "r3_generalization_benchmark.json"),
        ("r4_nli", "r4_nli_ablation.json"),
    ):
        loaded = _load_optional_json(args.raw_logs_dir / fname)
        if loaded is not None:
            bplans[name] = loaded
            summary["available_artifacts"][fname] = True

    if bplans:
        summary["bplans"] = bplans

    frozen = _load_optional_json(args.calibration_dir / "frozen_params.json")
    if frozen is not None:
        summary["frozen_params"] = frozen
        summary["available_artifacts"]["frozen_params.json"] = True

    out_json = args.out_dir / "statistical_summary.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print(f"[run_statistical_tests] Wrote {out_json} (artifacts: {summary['available_artifacts']})")


if __name__ == "__main__":
    main()
