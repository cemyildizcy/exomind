"""Download, parse, causally validate, and split all 3 benchmark datasets.

Produces strictly disjoint 20% Validation / 80% Hold-Out Test JSONL splits
(seed=42) under ``data/processed/`` plus a summary ``manifest.json``:
- ``msc_val.jsonl``, ``msc_test.jsonl`` (Meta Multi-Session Chat, >= 500 dialogues)
- ``locomo_val.jsonl``, ``locomo_test.jsonl`` (LoCoMo, 10 long-horizon dialogues)
- ``tr_rules_val.jsonl``, ``tr_rules_test.jsonl`` (Turkish 50-scenario corpus)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from exomind.datasets.locomo_loader import download_locomo, load_locomo_dataset
from exomind.datasets.msc_loader import download_msc, load_msc_dataset
from exomind.datasets.splitter import save_processed_samples, split_by_dialogue_id
from exomind.datasets.turkish_rules import load_turkish_rules_dataset


def prepare_all_datasets(
    data_root: str | Path = Path("data"),
    msc_max_dialogues: int = 520,
    val_ratio: float = 0.20,
    seed: int = 42,
) -> dict:
    """Download/load all 3 datasets, split 20/80 by dialogue_id, and save."""
    root = Path(data_root)
    processed_dir = root / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    # 1. LoCoMo (official ACL 2024)
    locomo_path = download_locomo(root / "locomo" / "locomo10.json")
    locomo_samples = load_locomo_dataset(locomo_path)

    # 2. Meta Multi-Session Chat (HuggingFace nayohan/multi_session_chat Parquet)
    msc_dir = download_msc(root / "msc")
    msc_samples = load_msc_dataset(msc_dir, max_dialogues=msc_max_dialogues)

    # 3. Turkish 50-Scenario Rule-Following Corpus
    tr_samples = load_turkish_rules_dataset(root / "turkish_rules_50.jsonl")

    manifest: dict = {
        "seed": seed,
        "val_ratio": val_ratio,
        "datasets": {},
        "totals": {},
    }

    total_dialogues = 0
    total_queries = 0
    total_turns = 0

    for name, samples in (
        ("msc", msc_samples),
        ("locomo", locomo_samples),
        ("tr_rules", tr_samples),
    ):
        val_split, test_split = split_by_dialogue_id(
            samples, val_ratio=val_ratio, seed=seed
        )
        val_path = save_processed_samples(val_split, processed_dir / f"{name}_val.jsonl")
        test_path = save_processed_samples(test_split, processed_dir / f"{name}_test.jsonl")

        val_q = sum(len(s.queries) for s in val_split)
        test_q = sum(len(s.queries) for s in test_split)
        val_t = sum(len(s.turns) for s in val_split)
        test_t = sum(len(s.turns) for s in test_split)

        manifest["datasets"][name] = {
            "val_dialogues": len(val_split),
            "test_dialogues": len(test_split),
            "total_dialogues": len(val_split) + len(test_split),
            "val_queries": val_q,
            "test_queries": test_q,
            "total_queries": val_q + test_q,
            "val_turns": val_t,
            "test_turns": test_t,
            "val_path": str(val_path),
            "test_path": str(test_path),
        }
        total_dialogues += len(val_split) + len(test_split)
        total_queries += val_q + test_q
        total_turns += val_t + test_t

    manifest["totals"] = {
        "dialogues": total_dialogues,
        "queries": total_queries,
        "turns": total_turns,
    }

    assert total_dialogues >= 550, f"Expected >= 550 dialogues, got {total_dialogues}"
    assert total_queries >= 2200, f"Expected >= 2,200 queries, got {total_queries}"

    manifest_path = processed_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare ExoMind benchmark datasets.")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--msc-max-dialogues", type=int, default=520)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = prepare_all_datasets(
        data_root=args.data_root,
        msc_max_dialogues=args.msc_max_dialogues,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
