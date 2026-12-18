"""Explainable MCDM scoring (Eq. 5) and Risk R3 CRITIC/Entropy adaptive weighting."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np

from exomind.contracts import MCDMScoreBreakdown


def normalize_semantic_scores(raw_cos_scores: Sequence[float]) -> list[float]:
    """Min-max normalize raw cosine similarities to ``[0, 1]``.

    If ``max == min``, falls back to ``clip((cos + 1.0) / 2.0, 0.0, 1.0)``.
    """
    if not raw_cos_scores:
        return []
    vals = [float(v) for v in raw_cos_scores]
    lo = min(vals)
    hi = max(vals)
    if math.isclose(hi, lo, abs_tol=1e-12):
        return [float(np.clip((v + 1.0) / 2.0, 0.0, 1.0)) for v in vals]
    span = hi - lo
    return [float(np.clip((v - lo) / span, 0.0, 1.0)) for v in vals]


def normalize_graph_scores(
    raw_graph_scores: Sequence[float],
    *,
    zero_seed: bool = False,
) -> list[float]:
    """Min-max normalize GraphRank scores to ``[0, 1]``.

    Returns all ``0.0`` when ``zero_seed=True`` or ``max(raw_graph_scores) <= 0``.
    """
    if not raw_graph_scores:
        return []
    if zero_seed:
        return [0.0] * len(raw_graph_scores)
    vals = [max(0.0, float(v)) for v in raw_graph_scores]
    lo = min(vals)
    hi = max(vals)
    if hi <= 1e-12:
        return [0.0] * len(vals)
    if math.isclose(hi, lo, abs_tol=1e-12):
        return [1.0] * len(vals)
    span = hi - lo
    return [float(np.clip((v - lo) / span, 0.0, 1.0)) for v in vals]


def compute_effective_weights(
    w1: float,
    w2: float,
    w3: float,
    *,
    zero_seed: bool = False,
) -> tuple[float, float, float]:
    """Validate weights on the simplex and apply the zero-seed ``V_q == empty`` rule.

    When ``zero_seed=True``, ``w3`` is set to ``0.0`` and redistributed
    proportionally to ``w1`` and ``w2``:
    ``w1_eff = w1 / (w1 + w2)``, ``w2_eff = w2 / (w1 + w2)``, ``w3_eff = 0.0``.
    """
    if w1 < -1e-12 or w2 < -1e-12 or w3 < -1e-12:
        raise ValueError(f"Weights must be non-negative, got ({w1}, {w2}, {w3})")
    w1 = max(0.0, float(w1))
    w2 = max(0.0, float(w2))
    w3 = max(0.0, float(w3))
    total = w1 + w2 + w3
    if not math.isclose(total, 1.0, abs_tol=1e-5):
        raise ValueError(f"Weights must sum to 1.0, got sum={total:.6f}")

    if zero_seed:
        denom = w1 + w2
        if denom > 1e-12:
            return (w1 / denom, w2 / denom, 0.0)
        # Degenerate case (w1=0, w2=0, w3=1) with empty seed set: fallback to semantic.
        return (1.0, 0.0, 0.0)

    return (w1 / total, w2 / total, w3 / total)


def score_candidates_mcdm(
    card_ids: Sequence[str],
    raw_sem_scores: Sequence[float],
    temp_scores: Sequence[float],
    raw_graph_scores: Sequence[float],
    weights: tuple[float, float, float] = (0.5, 0.3, 0.2),
    *,
    zero_seed: bool = False,
) -> list[MCDMScoreBreakdown]:
    """Compute Eq. (5) MCDM scores and explainable contribution shares ``eta``.

    Returns breakdowns sorted by descending ``score`` (deterministic ``card_id``
    ascending tie-breaker).
    """
    n = len(card_ids)
    if not (len(raw_sem_scores) == n and len(temp_scores) == n and len(raw_graph_scores) == n):
        raise ValueError(
            "Input sequences must have identical lengths: "
            f"card_ids={n}, sem={len(raw_sem_scores)}, "
            f"temp={len(temp_scores)}, graph={len(raw_graph_scores)}"
        )

    w1_eff, w2_eff, w3_eff = compute_effective_weights(
        weights[0], weights[1], weights[2], zero_seed=zero_seed
    )

    if n == 0:
        return []

    c_sem_list = normalize_semantic_scores(raw_sem_scores)
    c_temp_list = [float(np.clip(float(t), 0.0, 1.0)) for t in temp_scores]
    c_graph_list = normalize_graph_scores(raw_graph_scores, zero_seed=zero_seed)

    breakdowns: list[MCDMScoreBreakdown] = []
    for cid, c_sem, c_temp, c_graph in zip(
        card_ids, c_sem_list, c_temp_list, c_graph_list, strict=True
    ):
        term_sem = w1_eff * c_sem
        term_temp = w2_eff * c_temp
        term_graph = w3_eff * c_graph
        score = term_sem + term_temp + term_graph

        if score > 0.0:
            eta_sem = term_sem / score
            eta_temp = term_temp / score
            eta_graph = term_graph / score
        else:
            eta_sem = 0.0
            eta_temp = 0.0
            eta_graph = 0.0

        breakdowns.append(
            MCDMScoreBreakdown(
                card_id=cid,
                c_sem=c_sem,
                c_temp=c_temp,
                c_graph=c_graph,
                w1_eff=w1_eff,
                w2_eff=w2_eff,
                w3_eff=w3_eff,
                score=score,
                eta_sem=eta_sem,
                eta_temp=eta_temp,
                eta_graph=eta_graph,
                zero_seed_fallback=zero_seed,
            )
        )

    breakdowns.sort(key=lambda b: (-b.score, b.card_id))
    return breakdowns


def compute_critic_entropy_weights(
    c_sem_arr: Sequence[float],
    c_temp_arr: Sequence[float],
    c_graph_arr: Sequence[float],
    method: Literal["critic", "entropy"] = "critic",
    *,
    zero_seed: bool = False,
) -> tuple[float, float, float]:
    """Risk R3 B-Plan: per-query objective MCDM weighting via CRITIC or Shannon Entropy.

    Parameters
    ----------
    c_sem_arr, c_temp_arr, c_graph_arr:
        Normalized criterion vectors in ``[0, 1]`` for the candidate pool.
    method:
        ``"critic"`` (Diakoulaki et al., 1995) or ``"entropy"`` (Shannon entropy).
    zero_seed:
        If True, ``w3`` is pinned to ``0.0`` and adaptive weights are computed over
        ``(C_sem, C_temp)`` only.
    """
    if method not in ("critic", "entropy"):
        raise ValueError(f"Unsupported method={method!r}; expected 'critic' or 'entropy'")

    n = len(c_sem_arr)
    if not (len(c_temp_arr) == n and len(c_graph_arr) == n):
        raise ValueError("Criterion arrays must have equal length")

    active_cols = [0, 1] if zero_seed else [0, 1, 2]
    if n < 2:
        uniform = 1.0 / len(active_cols)
        weights = [0.0, 0.0, 0.0]
        for idx in active_cols:
            weights[idx] = uniform
        return (weights[0], weights[1], weights[2])

    mat = np.column_stack(
        [
            np.asarray(c_sem_arr, dtype=np.float64),
            np.asarray(c_temp_arr, dtype=np.float64),
            np.asarray(c_graph_arr, dtype=np.float64),
        ]
    )
    sub = mat[:, active_cols]
    k = sub.shape[1]

    if method == "critic":
        stds = np.std(sub, axis=0, ddof=0)
        corr = np.eye(k, dtype=np.float64)
        for i in range(k):
            for j in range(i + 1, k):
                if stds[i] > 1e-12 and stds[j] > 1e-12:
                    r = float(np.corrcoef(sub[:, i], sub[:, j])[0, 1])
                    if math.isnan(r):
                        r = 0.0
                else:
                    r = 0.0
                corr[i, j] = r
                corr[j, i] = r
        conflict = np.sum(1.0 - corr, axis=1)
        info = stds * conflict
        total_info = float(np.sum(info))
        if total_info > 1e-12:
            raw_w = info / total_info
        else:
            raw_w = np.full(k, 1.0 / k, dtype=np.float64)
    else:
        # Shannon Entropy Weight Method
        clipped = np.clip(sub, 0.0, None)
        col_sums = np.sum(clipped, axis=0)
        entropies = np.ones(k, dtype=np.float64)
        inv_ln_n = 1.0 / math.log(n)
        for j in range(k):
            if col_sums[j] > 1e-12:
                p = clipped[:, j] / col_sums[j]
                mask = p > 0.0
                entropies[j] = float(-inv_ln_n * np.sum(p[mask] * np.log(p[mask])))
        divergence = np.clip(1.0 - entropies, 0.0, None)
        total_div = float(np.sum(divergence))
        if total_div > 1e-12:
            raw_w = divergence / total_div
        else:
            raw_w = np.full(k, 1.0 / k, dtype=np.float64)

    out = [0.0, 0.0, 0.0]
    for pos, col_idx in enumerate(active_cols):
        out[col_idx] = float(raw_w[pos])
    # Exact normalization guard
    s = sum(out)
    return (out[0] / s, out[1] / s, out[2] / s)
