"""Causal Concept Graph and Sparse Personalized PageRank (Equation 4 & Risk R2 B-Plan).

Constructs a strict causal prefix directed weighted graph G_{<t} = (V, E, W) from
turns with tau < t:
    - Nodes V: named entities and morphological concept roots
    - Edges E: intra-turn and consecutive-turn (tau-1 -> tau) co-occurrences
    - Weights W_uv > 0: TF-IDF weighted co-occurrence + Positive PMI (PPMI)
    - Sparse PPR via scipy.sparse.csr_matrix (alpha_ppr = 0.85, L1 < 1e-6)
      with exact dangling-node teleportation conserving ||pi^(k)||_1 == 1.0
    - Risk R2 B-Plan: 2-hop ego-graph pruning capped at max 100 highest
      incident-weight nodes around seed set V_q.
"""

from __future__ import annotations

import math
import time
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from exomind.contracts import DialogueTurn, MemoryCard


@dataclass(frozen=True)
class PPRResult:
    """Output of sparse Personalized PageRank on G_{<t}."""

    scores: dict[str, float]
    zero_seed: bool
    iterations: int
    l1_delta: float
    l1_norm: float
    pruned_bplan: bool
    active_node_count: int
    full_node_count: int
    latency_ms: float


def _clean_concepts(items: Sequence[str]) -> tuple[str, ...]:
    seen: list[str] = []
    seen_set: set[str] = set()
    for raw in items:
        norm = raw.strip().lower()
        if len(norm) >= 2 and norm not in seen_set:
            seen_set.add(norm)
            seen.append(norm)
    return tuple(seen)


class CausalConceptGraph:
    """Incremental strict-causal concept graph G_{<t} = (V, E, W) with sparse PPR."""

    def __init__(self, min_cooccurrence: int = 1) -> None:
        if isinstance(min_cooccurrence, bool) or not isinstance(min_cooccurrence, int) or min_cooccurrence < 1:
            raise ValueError(f"min_cooccurrence must be an integer >= 1, got {min_cooccurrence!r}")
        self.min_cooccurrence: int = min_cooccurrence
        self._node_df: Counter[str] = Counter()
        self._edge_cooc: Counter[tuple[str, str]] = Counter()
        self._out_cooc: Counter[str] = Counter()
        self._in_cooc: Counter[str] = Counter()
        self._total_cooc: int = 0
        self._turn_count: int = 0
        self._prev_turn_nodes: tuple[str, ...] = ()
        self._prev_turn_session_id: int | None = None
        self._last_ingested_ts: float | None = None
        self._last_ingested_turn_index: int | None = None
        self._ingested_turn_ids: list[str] = []
        self._last_ppr_latency_ms: float = 0.0

    @property
    def node_count(self) -> int:
        return len(self._node_df)

    @property
    def turn_count(self) -> int:
        return self._turn_count

    @property
    def last_ingested_ts_hours(self) -> float | None:
        return self._last_ingested_ts

    @property
    def last_ingested_turn_index(self) -> int | None:
        return self._last_ingested_turn_index

    @property
    def nodes(self) -> frozenset[str]:
        return frozenset(self._node_df.keys())

    @property
    def last_ppr_latency_ms(self) -> float:
        return self._last_ppr_latency_ms

    def ingest_turn(
        self,
        turn: DialogueTurn,
        entities: Sequence[str],
        concept_roots: Sequence[str],
    ) -> tuple[str, ...]:
        """Ingest a single turn in strict causal chronological order.

        Raises ValueError if turn.ts_hours < last_ingested_ts_hours or
        turn.turn_index <= last_ingested_turn_index.
        """
        if self._last_ingested_ts is not None and turn.ts_hours < self._last_ingested_ts:
            raise ValueError(
                f"Causal violation: turn {turn.turn_id} ts_hours ({turn.ts_hours}) < "
                f"last_ingested_ts_hours ({self._last_ingested_ts})"
            )
        if self._last_ingested_turn_index is not None and turn.turn_index <= self._last_ingested_turn_index:
            raise ValueError(
                f"Non-monotonic turn_index: turn {turn.turn_id} index ({turn.turn_index}) <= "
                f"last_ingested_turn_index ({self._last_ingested_turn_index})"
            )

        turn_nodes = _clean_concepts([*entities, *concept_roots])
        self._last_ingested_ts = float(turn.ts_hours)
        self._last_ingested_turn_index = int(turn.turn_index)
        self._ingested_turn_ids.append(turn.turn_id)
        self._turn_count += 1

        for node in turn_nodes:
            self._node_df[node] += 1

        # Intra-turn co-occurrence (bidirectional directed edges between distinct concepts in turn).
        n_tok = len(turn_nodes)
        for i in range(n_tok):
            u = turn_nodes[i]
            for j in range(n_tok):
                if i == j:
                    continue
                v = turn_nodes[j]
                self._add_cooccurrence(u, v)

        # Consecutive-turn co-occurrence (tau - 1 -> tau directed causal edges within same session).
        if (
            self._prev_turn_nodes
            and turn_nodes
            and (self._prev_turn_session_id is None or self._prev_turn_session_id == turn.session_id)
        ):
            for u in self._prev_turn_nodes:
                for v in turn_nodes:
                    if u != v:
                        self._add_cooccurrence(u, v)

        self._prev_turn_nodes = turn_nodes
        self._prev_turn_session_id = turn.session_id
        return turn_nodes

    def _add_cooccurrence(self, u: str, v: str) -> None:
        self._edge_cooc[(u, v)] += 1
        self._out_cooc[u] += 1
        self._in_cooc[v] += 1
        self._total_cooc += 1

    @classmethod
    def from_turns_before(
        cls,
        turns_with_concepts: Sequence[tuple[DialogueTurn, Sequence[str], Sequence[str]]],
        query_ts_hours: float,
        *,
        query_turn_index: int | None = None,
        min_cooccurrence: int = 1,
    ) -> CausalConceptGraph:
        """Build a strict causal prefix graph G_{<t} containing ONLY turns with tau < t."""
        graph = cls(min_cooccurrence=min_cooccurrence)
        eligible = [
            item
            for item in turns_with_concepts
            if item[0].ts_hours < query_ts_hours
            and (query_turn_index is None or item[0].turn_index < query_turn_index)
        ]
        eligible.sort(key=lambda item: (item[0].ts_hours, item[0].turn_index))
        for turn, entities, roots in eligible:
            graph.ingest_turn(turn, entities, roots)
        return graph

    def compute_idf(self, node: str) -> float:
        """Smooth IDF weight strictly >= 1.0."""
        df = self._node_df.get(node, 0)
        return math.log((self._turn_count + 1.0) / (df + 1.0)) + 1.0

    def compute_ppmi(self, u: str, v: str) -> float:
        """Compute exact Positive PMI: max(0, log(P(u, v) / (P_out(u) * P_in(v))))."""
        count_uv = self._edge_cooc.get((u, v), 0)
        if count_uv == 0 or self._total_cooc == 0:
            return 0.0
        out_u = self._out_cooc.get(u, 0)
        in_v = self._in_cooc.get(v, 0)
        if out_u == 0 or in_v == 0:
            return 0.0
        p_uv = count_uv / self._total_cooc
        p_u = out_u / self._total_cooc
        p_v = in_v / self._total_cooc
        pmi = math.log(p_uv / (p_u * p_v))
        return max(0.0, pmi)

    def edge_weight(self, u: str, v: str) -> float:
        """Compute directed edge weight W_uv > 0 combining co-occurrence, PPMI, and TF-IDF."""
        count_uv = self._edge_cooc.get((u, v), 0)
        if count_uv < self.min_cooccurrence:
            return 0.0
        ppmi = self.compute_ppmi(u, v)
        tfidf_scale = 0.5 * (self.compute_idf(u) + self.compute_idf(v))
        return (math.log1p(count_uv) + ppmi) * tfidf_scale

    def to_networkx(self) -> Any:
        """Materialize G_{<t} = (V, E, W) as a NetworkX DiGraph with strictly positive weights."""
        import networkx as nx

        g = nx.DiGraph()
        for node, df in self._node_df.items():
            g.add_node(node, df=df)
        for (u, v), count in self._edge_cooc.items():
            if count >= self.min_cooccurrence:
                w = self.edge_weight(u, v)
                if w > 0.0:
                    g.add_edge(u, v, weight=w, cooccurrence=count)
        return g

    def extract_ego_subgraph(
        self,
        full_graph: Any,
        seed_nodes: Sequence[str],
        *,
        radius: int = 2,
        max_nodes: int = 100,
    ) -> Any:
        """Risk R2 B-Plan: extract r-hop ego-graph around V_q capped at max_nodes highest incident-weight nodes."""
        import networkx as nx
        if radius < 1:
            raise ValueError(f"radius must be >= 1, got {radius!r}")
        if max_nodes < 1:
            raise ValueError(f"max_nodes must be >= 1, got {max_nodes!r}")

        valid_seeds = [s for s in dict.fromkeys(seed_nodes) if s in full_graph]
        if not valid_seeds:
            return nx.DiGraph()

        # BFS up to `radius` hops over both outgoing and incoming neighbors so multi-hop
        # context around query seeds is preserved.
        visited: set[str] = set(valid_seeds)
        queue: deque[tuple[str, int]] = deque((s, 0) for s in valid_seeds)
        while queue:
            curr, depth = queue.popleft()
            if depth >= radius:
                continue
            for nbr in full_graph.successors(curr):
                if nbr not in visited:
                    visited.add(nbr)
                    queue.append((nbr, depth + 1))
            for nbr in full_graph.predecessors(curr):
                if nbr not in visited:
                    visited.add(nbr)
                    queue.append((nbr, depth + 1))

        ego = full_graph.subgraph(visited)
        if ego.number_of_nodes() <= max_nodes:
            return ego.copy()

        # Compute total incident weight (in + out) inside the r-hop ego-graph.
        incident_weights: dict[str, float] = {}
        for node in ego.nodes():
            in_w = sum(float(data.get("weight", 0.0)) for _, _, data in ego.in_edges(node, data=True))
            out_w = sum(float(data.get("weight", 0.0)) for _, _, data in ego.out_edges(node, data=True))
            incident_weights[node] = in_w + out_w

        # Always retain seeds first (up to max_nodes), then highest incident-weight neighbors.
        seed_set = set(valid_seeds)
        kept_seeds = sorted(valid_seeds, key=lambda n: (-incident_weights.get(n, 0.0), n))[:max_nodes]
        remaining_slots = max_nodes - len(kept_seeds)
        non_seeds = [n for n in ego.nodes() if n not in seed_set]
        non_seeds.sort(key=lambda n: (-incident_weights.get(n, 0.0), n))
        kept_nodes = set(kept_seeds) | set(non_seeds[:remaining_slots])
        return ego.subgraph(kept_nodes).copy()

    def compute_ppr(
        self,
        query_concepts: Sequence[str],
        *,
        alpha_ppr: float = 0.85,
        tol: float = 1e-6,
        max_iter: int = 200,
        pruning_mode: Literal["off", "auto", "always"] = "auto",
        ego_radius: int = 2,
        max_ego_nodes: int = 100,
        auto_node_threshold: int = 400,
        auto_latency_ms_threshold: float = 250.0,
        query_ts_hours: float | None = None,
        strict_causal_assert: bool = True,
    ) -> PPRResult:
        """Run sparse Personalized PageRank (Eq. 4) on G_{<t}.

        Uses scipy.sparse.csr_matrix power iteration with exact dangling-node
        teleportation so ||pi^(k)||_1 == 1.0 at every step.
        """
        if not (0.0 < alpha_ppr < 1.0):
            raise ValueError(f"alpha_ppr must be in (0, 1), got {alpha_ppr!r}")
        if tol <= 0.0:
            raise ValueError(f"tol must be > 0, got {tol!r}")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter!r}")
        if pruning_mode not in ("off", "auto", "always"):
            raise ValueError(f"pruning_mode must be 'off', 'auto', or 'always', got {pruning_mode!r}")

        if strict_causal_assert and query_ts_hours is not None and self._last_ingested_ts is not None:
            if self._last_ingested_ts >= query_ts_hours:
                raise ValueError(
                    f"Causal prefix violation: graph contains turn at ts_hours={self._last_ingested_ts} "
                    f">= query_ts_hours={query_ts_hours}"
                )

        t0 = time.perf_counter()
        full_node_count = len(self._node_df)
        cleaned_query = _clean_concepts(query_concepts)
        seed_nodes = [c for c in cleaned_query if c in self._node_df]

        # Zero-seed edge case (PDF Page 4): V_q == empty -> signal MCDM to redistribute w3.
        if not seed_nodes:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._last_ppr_latency_ms = elapsed_ms
            return PPRResult(
                scores={},
                zero_seed=True,
                iterations=0,
                l1_delta=0.0,
                l1_norm=0.0,
                pruned_bplan=False,
                active_node_count=0,
                full_node_count=full_node_count,
                latency_ms=elapsed_ms,
            )

        should_prune = (
            pruning_mode == "always"
            or (
                pruning_mode == "auto"
                and (
                    full_node_count > auto_node_threshold
                    or self._last_ppr_latency_ms > auto_latency_ms_threshold
                )
            )
        )

        # Build adjacency dict directly (zero external deps for lean core installs;
        # uses scipy.sparse CSR when available for large research graphs).
        adj_out: dict[str, list[tuple[str, float]]] = {u: [] for u in self._node_df}
        adj_in: dict[str, list[tuple[str, float]]] = {u: [] for u in self._node_df}
        for (u, v), count in self._edge_cooc.items():
            if count >= self.min_cooccurrence:
                w = self.edge_weight(u, v)
                if w > 0.0:
                    adj_out.setdefault(u, []).append((v, w))
                    adj_in.setdefault(v, []).append((u, w))

        if should_prune:
            visited: set[str] = set(seed_nodes)
            queue: deque[tuple[str, int]] = deque((s, 0) for s in seed_nodes)
            while queue:
                curr, depth = queue.popleft()
                if depth >= ego_radius:
                    continue
                for nbr, _ in adj_out.get(curr, ()):
                    if nbr not in visited:
                        visited.add(nbr)
                        queue.append((nbr, depth + 1))
                for nbr, _ in adj_in.get(curr, ()):
                    if nbr not in visited:
                        visited.add(nbr)
                        queue.append((nbr, depth + 1))
            if len(visited) > max_ego_nodes:
                inc_w: dict[str, float] = {}
                for node in visited:
                    w_in = sum(w for nbr, w in adj_in.get(node, ()) if nbr in visited)
                    w_out = sum(w for nbr, w in adj_out.get(node, ()) if nbr in visited)
                    inc_w[node] = w_in + w_out
                seed_set = set(seed_nodes)
                kept_seeds = sorted(seed_nodes, key=lambda n: (-inc_w.get(n, 0.0), n))[:max_ego_nodes]
                rem_slots = max_ego_nodes - len(kept_seeds)
                non_seeds = sorted(
                    (n for n in visited if n not in seed_set),
                    key=lambda n: (-inc_w.get(n, 0.0), n),
                )
                active_set = set(kept_seeds) | set(non_seeds[:rem_slots])
            else:
                active_set = visited
            pruned_bplan = True
        else:
            active_set = set(self._node_df.keys())
            pruned_bplan = False

        node_list = sorted(active_set)
        n = len(node_list)
        node_to_idx = {node: idx for idx, node in enumerate(node_list)}

        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []
        dangling_mask = np.zeros(n, dtype=bool)
        in_edges_idx: list[list[tuple[int, float]]] = [[] for _ in range(n)]

        for i, u in enumerate(node_list):
            out_edges = [(v, w) for v, w in adj_out.get(u, ()) if v in active_set and w > 0.0]
            if not out_edges:
                dangling_mask[i] = True
                continue
            row_sum = sum(w for _, w in out_edges)
            if row_sum <= 0.0:
                dangling_mask[i] = True
                continue
            for v, w in out_edges:
                j = node_to_idx[v]
                prob = w / row_sum
                rows.append(i)
                cols.append(j)
                data.append(prob)
                in_edges_idx[j].append((i, prob))

        try:
            from scipy import sparse as _scipy_sparse
        except Exception:
            _scipy_sparse = None

        p_t_csr = (
            _scipy_sparse.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float64).T.tocsr()
            if _scipy_sparse is not None
            else None
        )

        # Personalization vector p^(0): uniform over V_q (within active subgraph).
        p0 = np.zeros(n, dtype=np.float64)
        active_seeds = [s for s in seed_nodes if s in node_to_idx]
        for s in active_seeds:
            p0[node_to_idx[s]] = 1.0 / len(active_seeds)

        has_dangling = bool(np.any(dangling_mask))
        pi = p0.copy()
        l1_delta = 0.0
        iterations = 0

        for it in range(1, max_iter + 1):
            iterations = it
            dangling_mass = float(pi[dangling_mask].sum()) if has_dangling else 0.0
            if p_t_csr is not None:
                prop = p_t_csr.dot(pi)
            else:
                prop = np.zeros(n, dtype=np.float64)
                for j, inc in enumerate(in_edges_idx):
                    if inc:
                        prop[j] = sum(pi[src] * prob for src, prob in inc)
            pi_next = alpha_ppr * (prop + dangling_mass * p0) + (1.0 - alpha_ppr) * p0
            l1_delta = float(np.abs(pi_next - pi).sum())
            pi = pi_next
            if l1_delta < tol:
                break

        l1_norm = float(pi.sum())
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._last_ppr_latency_ms = elapsed_ms

        return PPRResult(
            scores={node_list[i]: float(pi[i]) for i in range(n)},
            zero_seed=False,
            iterations=iterations,
            l1_delta=l1_delta,
            l1_norm=l1_norm,
            pruned_bplan=pruned_bplan,
            active_node_count=n,
            full_node_count=full_node_count,
            latency_ms=elapsed_ms,
        )

    @staticmethod
    def score_cards(cards: Sequence[MemoryCard], ppr_result: PPRResult) -> dict[str, float]:
        """Compute GraphRank(q, m_i) = sum_{v in V(m_i)} pi_q[v] for each MemoryCard."""
        if ppr_result.zero_seed or not ppr_result.scores:
            return {card.card_id: 0.0 for card in cards}

        scores = ppr_result.scores
        ranked: dict[str, float] = {}
        for card in cards:
            card_nodes = set(_clean_concepts([*card.entities, *card.concept_roots]))
            ranked[card.card_id] = float(sum(scores.get(v, 0.0) for v in card_nodes))
        return ranked
