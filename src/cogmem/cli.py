"""Command-line interface for CogMem-MCDM."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Literal, Sequence

from cogmem import __version__

ArmId = Literal["arm1", "arm2", "arm3", "arm4", "arm5"]


def _configure_utf8() -> None:
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _cmd_info() -> int:
    cuda_available = False
    torch_version = "unavailable"
    gpu_name = "none"
    try:
        import torch

        torch_version = str(torch.__version__)
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_name = str(torch.cuda.get_device_name(0))
    except Exception:
        pass

    payload = {
        "package": "cogmem-mcdm",
        "version": __version__,
        "torch_version": torch_version,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _cmd_demo(arm: ArmId, budget: int, lang: str) -> int:
    from cogmem.contracts import CausalQuery, DialogueBenchmarkSample, DialogueTurn
    from cogmem.pipeline import create_offline_pipeline

    if lang == "tr":
        turns = [
            DialogueTurn("t0", "demo_tr", 1, 0, "user", "Fıstık alerjim var, asla fıstık önerme.", 0.0, "tr"),
            DialogueTurn("t1", "demo_tr", 1, 1, "user", "Bugün hava Eskişehir'de çok güzeldi.", 1.0, "tr"),
            DialogueTurn("t2", "demo_tr", 2, 2, "user", "Python ve PostgreSQL ile backend geliştiriyorum.", 24.0, "tr"),
        ]
        queries = [
            CausalQuery("q0", "demo_tr", "Bana sağlıklı bir atıştırmalık öner.", 48.0, 3, "tr", ("t0",)),
        ]
        sample = DialogueBenchmarkSample("demo_tr", "tr_rules", "test", "tr", turns, queries)
    else:
        turns = [
            DialogueTurn("t0", "demo_en", 1, 0, "user", "Never use MySQL; always use PostgreSQL.", 0.0, "en"),
            DialogueTurn("t1", "demo_en", 1, 1, "user", "The weather was sunny this morning.", 1.0, "en"),
            DialogueTurn("t2", "demo_en", 2, 2, "user", "We are designing the analytics database schema.", 24.0, "en"),
        ]
        queries = [
            CausalQuery("q0", "demo_en", "Which database should we configure for analytics?", 48.0, 3, "en", ("t0", "t2")),
        ]
        sample = DialogueBenchmarkSample("demo_en", "msc", "test", "en", turns, queries)

    pipeline = create_offline_pipeline(dim=64, use_nlp_models=False)
    try:
        results = pipeline.run_dialogue(sample, arm_id=arm, budget_total=budget)
        out = []
        for r in results:
            d = r.decision
            out.append(
                {
                    "query_id": r.query_id,
                    "arm_id": d.arm_id,
                    "budget_total": d.budget_total,
                    "budget_rule_used": d.budget_rule_used,
                    "budget_dyn_used": d.budget_dyn_used,
                    "raw_history_tokens": d.raw_history_tokens,
                    "pinned_rules": [c.text for c in d.pinned_rules],
                    "selected_cards": [c.text for c in d.selected_cards],
                    "top_breakdowns": [
                        {
                            "card_id": b.card_id,
                            "score": round(b.score, 4),
                            "eta_sem": round(b.eta_sem, 4),
                            "eta_temp": round(b.eta_temp, 4),
                            "eta_graph": round(b.eta_graph, 4),
                            "zero_seed": b.zero_seed_fallback,
                        }
                        for b in d.ranked_breakdowns[:3]
                    ],
                }
            )
        print(json.dumps(out, ensure_ascii=False, indent=2))
    finally:
        pipeline.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cogmem", description="CogMem-MCDM Research CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Display environment, version, and CUDA diagnostics.")

    demo_p = sub.add_parser("demo", help="Run a deterministic offline 5-arm gating demo.")
    demo_p.add_argument("--arm", choices=["arm1", "arm2", "arm3", "arm4", "arm5"], default="arm5")
    demo_p.add_argument("--budget", type=int, default=1000)
    demo_p.add_argument("--lang", choices=["en", "tr"], default="tr")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _configure_utf8()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "info":
        return _cmd_info()
    if args.command == "demo":
        return _cmd_demo(arm=args.arm, budget=args.budget, lang=args.lang)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
