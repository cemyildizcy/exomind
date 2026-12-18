"""Configuration dataclasses and defaults for ExoMind."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass
class EmbeddingConfig:
    model_name: str = "BAAI/bge-m3"
    device: str = "cuda"
    use_fp16: bool = True
    batch_size: int = 32
    max_length: int = 512
    normalize_embeddings: bool = True
    cache_dir: Path = field(default_factory=lambda: Path("data/cache/embeddings"))


@dataclass
class StorageConfig:
    root_dir: Path = field(default_factory=lambda: Path("data/store"))
    cards_dirname: str = "cards"
    sqlite_filename: str = "exomind_fts.db"
    hnsw_m: int = 32
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 64

    @property
    def cards_dir(self) -> Path:
        return self.root_dir / self.cards_dirname

    @property
    def sqlite_path(self) -> Path:
        return self.root_dir / self.sqlite_filename


@dataclass
class MCDMConfig:
    w1_sem: float = 0.50
    w2_temp: float = 0.25
    w3_graph: float = 0.25
    # Ebbinghaus / ACT-R decay parameters
    base_stability_hours: float = 24.0
    reinforcement_alpha: float = 0.35
    # Personalized PageRank parameters
    ppr_alpha: float = 0.85
    ppr_max_iter: int = 50
    ppr_tol: float = 1e-6
    ppr_prune_node_limit: int = 500
    ppr_prune_latency_ms: float = 50.0


@dataclass
class BudgetConfig:
    budget_total: int = 1000
    budget_rule_cap: int = 250
    top_k_candidates: int = 50


@dataclass
class LLMConfig:
    provider: Literal["ollama", "mock"] = "ollama"
    base_url: str = "http://127.0.0.1:11434"
    model_name: str = "llama3:8b"
    temperature: float = 0.0
    num_predict: int = 256
    timeout_seconds: float = 120.0


@dataclass
class ExoMindConfig:
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    mcdm: MCDMConfig = field(default_factory=MCDMConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    tokenizer_encoding: str = "cl100k_base"
    seed: int = 42
