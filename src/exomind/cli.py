"""CLI entrypoint for `exomind`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Sequence

from cogmem.cli import _cmd_demo, _cmd_info
from exomind.onboarding import (
    ExoMindProfile,
    _split_items,
    init_exomind_workspace,
    interactive_onboarding,
    load_active_workspace,
)


def _cmd_init(
    args: argparse.Namespace,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    base_dir = Path(args.dir)
    if args.non_interactive:
        lang = args.lang
        profile = ExoMindProfile(
            language=lang,
            user_name=args.user or ("Kullanıcı" if lang == "tr" else "User"),
            user_context=args.context or "",
            agent_name=args.agent or "ExoMind",
            agent_role=args.role or ("Bilişsel Düşünme Ortağı" if lang == "tr" else "Cognitive Thinking Partner"),
            agent_tone=args.tone or ("doğrudan, yüksek sinyal" if lang == "tr" else "direct, concise, high-signal"),
            project_name=args.project or ("Ana Proje" if lang == "tr" else "Main Project"),
            goals=_split_items(args.goal or ""),
            rules=_split_items(args.rules or ""),
        )
        ws = init_exomind_workspace(base_dir, profile)
        if args.json:
            output_fn(json.dumps(ws.status(), ensure_ascii=False, indent=2))
        else:
            output_fn(f"Initialized ExoMind workspace: {ws.workspace_dir} ({len(profile.rules)} invariant rules)")
        return 0

    ws = interactive_onboarding(base_dir, input_fn=input_fn, output_fn=output_fn)
    if args.json:
        output_fn(json.dumps(ws.status(), ensure_ascii=False, indent=2))
    return 0


def _cmd_status(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    ws = load_active_workspace(Path(args.dir), project_slug=args.project)
    if ws is None:
        output_fn("No ExoMind workspace initialized here. Run `exomind init` first.")
        return 1
    st = ws.status()
    if args.json:
        output_fn(json.dumps(st, ensure_ascii=False, indent=2))
    else:
        tc = st["tier_counts"]
        output_fn(
            f"ExoMind [{st['project_name']}] ({st['project_slug']}) | lang={st['language']} | "
            f"user={st['user_name']} | agent={st['agent_name']}\n"
            f"Cards: {st['total_cards']} (rule={tc['rule']}, semantic={tc['semantic']}, episodic={tc['episodic']}) | "
            f"Goals: {st['goals_count']}\n"
            f"Workspace: {st['workspace_dir']}"
        )
    return 0


def _cmd_remember(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    ws = load_active_workspace(Path(args.dir), project_slug=args.project)
    if ws is None:
        output_fn("No ExoMind workspace initialized here. Run `exomind init` first.")
        return 1
    card = ws.remember(args.text, speaker=args.speaker, force_rule=bool(args.rule))
    payload = {
        "card_id": card.card_id,
        "tier": card.tier.value,
        "omega": card.omega,
        "token_count": card.token_count,
        "entities": list(card.entities),
        "concept_roots": list(card.concept_roots),
        "text": card.text,
    }
    if args.json:
        output_fn(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        output_fn(
            f"[stored] {card.card_id} | tier={card.tier.value} | omega={card.omega:.1f} | "
            f"tokens={card.token_count}\n  {card.text}"
        )
    return 0


def _cmd_recall(args: argparse.Namespace, output_fn: Callable[[str], None] = print) -> int:
    ws = load_active_workspace(Path(args.dir), project_slug=args.project)
    if ws is None:
        output_fn("No ExoMind workspace initialized here. Run `exomind init` first.")
        return 1
    dec = ws.recall(args.query, arm_id=args.arm, budget_total=args.budget)
    b_map = {b.card_id: b for b in dec.ranked_breakdowns}
    selected_out = []
    for c in dec.selected_cards:
        b = b_map.get(c.card_id)
        selected_out.append(
            {
                "card_id": c.card_id,
                "tier": c.tier.value,
                "text": c.text,
                "score": round(b.score, 4) if b else 0.0,
                "eta_sem": round(b.eta_sem, 4) if b else 0.0,
                "eta_temp": round(b.eta_temp, 4) if b else 0.0,
                "eta_graph": round(b.eta_graph, 4) if b else 0.0,
                "zero_seed": b.zero_seed_fallback if b else False,
            }
        )
    payload = {
        "arm_id": dec.arm_id,
        "budget_total": dec.budget_total,
        "budget_rule_used": dec.budget_rule_used,
        "budget_dyn_used": dec.budget_dyn_used,
        "raw_history_tokens": dec.raw_history_tokens,
        "pinned_rules": [{"card_id": r.card_id, "omega": r.omega, "text": r.text} for r in dec.pinned_rules],
        "selected_cards": selected_out,
    }
    if args.json:
        output_fn(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        output_fn(
            f"=== ExoMind recall ({dec.arm_id}) | "
            f"budget={dec.budget_rule_used + dec.budget_dyn_used}/{dec.budget_total} "
            f"(rule={dec.budget_rule_used}, dyn={dec.budget_dyn_used}) ==="
        )
        if dec.pinned_rules:
            output_fn("[PINNED RULES (M_rule)]:")
            for r in dec.pinned_rules:
                output_fn(f"  - (omega={r.omega:.1f}) {r.text}")
        if selected_out:
            output_fn("[SELECTED MEMORY (Explainable MCDM)]:")
            for item in selected_out:
                output_fn(
                    f"  - [{item['tier']}] score={item['score']:.3f} "
                    f"(eta_sem={item['eta_sem']:.2f}, eta_temp={item['eta_temp']:.2f}, eta_graph={item['eta_graph']:.2f}) "
                    f"{item['text']}"
                )
        elif not dec.pinned_rules:
            output_fn("  (no memories matched)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="exomind",
        description="ExoMind — Multi-Tier Cognitive Memory CLI",
    )
    parser.add_argument("--dir", default=".", help="Base directory for `.exomind/` workspace (default: cwd).")
    sub = parser.add_subparsers(dest="command", required=False)

    init_p = sub.add_parser("init", help="Initialize a new project-scoped `.exomind/` cognitive memory workspace.")
    init_p.add_argument("--dir", default=".", help="Base directory for `.exomind/`.")
    init_p.add_argument("--non-interactive", action="store_true", help="Skip interactive prompts.")
    init_p.add_argument("--lang", choices=["en", "tr"], default="en")
    init_p.add_argument("--user", default="")
    init_p.add_argument("--context", default="")
    init_p.add_argument("--agent", default="ExoMind")
    init_p.add_argument("--role", default="")
    init_p.add_argument("--tone", default="")
    init_p.add_argument("--project", default="")
    init_p.add_argument("--goal", default="", help="Goals separated by ';'.")
    init_p.add_argument("--rules", default="", help="Initial invariant rules (omega=5.0) separated by ';'.")
    init_p.add_argument("--json", action="store_true")

    st_p = sub.add_parser("status", help="Show active ExoMind workspace status.")
    st_p.add_argument("--dir", default=".")
    st_p.add_argument("--project", default=None)
    st_p.add_argument("--json", action="store_true")

    rem_p = sub.add_parser("remember", help="Classify and store a memory entry or invariant rule.")
    rem_p.add_argument("text", help="Memory text to store.")
    rem_p.add_argument("--dir", default=".")
    rem_p.add_argument("--project", default=None)
    rem_p.add_argument("--speaker", default="user")
    rem_p.add_argument("--rule", action="store_true", help="Force storage as MemoryTier.RULE (omega=5.0).")
    rem_p.add_argument("--json", action="store_true")

    rec_p = sub.add_parser("recall", help="Recall memory cards with explainable MCDM breakdown.")
    rec_p.add_argument("query", help="Query string.")
    rec_p.add_argument("--dir", default=".")
    rec_p.add_argument("--project", default=None)
    rec_p.add_argument("--arm", choices=["arm1", "arm2", "arm3", "arm4", "arm5"], default="arm5")
    rec_p.add_argument("--budget", type=int, default=1000)
    rec_p.add_argument("--json", action="store_true")

    demo_p = sub.add_parser("demo", help="Run a deterministic offline 5-arm gating demo.")
    demo_p.add_argument("--arm", choices=["arm1", "arm2", "arm3", "arm4", "arm5"], default="arm5")
    demo_p.add_argument("--budget", type=int, default=1000)
    demo_p.add_argument("--lang", choices=["en", "tr"], default="tr")

    sub.add_parser("info", help="Display package version, PyTorch, and CUDA diagnostics.")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        ws = load_active_workspace(Path(args.dir))
        if ws is None:
            interactive_onboarding(Path(args.dir), input_fn=input_fn, output_fn=output_fn)
            return 0
        ns = argparse.Namespace(dir=args.dir, project=None, json=False)
        return _cmd_status(ns, output_fn=output_fn)

    if args.command == "init":
        return _cmd_init(args, input_fn=input_fn, output_fn=output_fn)
    if args.command == "status":
        return _cmd_status(args, output_fn=output_fn)
    if args.command == "remember":
        return _cmd_remember(args, output_fn=output_fn)
    if args.command == "recall":
        return _cmd_recall(args, output_fn=output_fn)
    if args.command == "demo":
        return _cmd_demo(arm=args.arm, budget=args.budget, lang=args.lang)
    if args.command == "info":
        return _cmd_info()
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
