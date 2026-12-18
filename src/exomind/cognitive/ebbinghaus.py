"""Ebbinghaus exponential memory retention and consolidation (Equation 2).

Implements:
    C_temp(m_i, t) = R(m_i, t) = exp(-(t - t_last(m_i)) / S(m_i))
    S(m_i) = S_0 * (1 + beta * ln(1 + n_i)) * omega(m_i)
    t_{1/2}(S_0) = S_0 * ln(2)
"""

from __future__ import annotations

import math

from exomind.contracts import MemoryCard, MemoryTier


def _validate_positive_finite(name: str, value: float) -> float:
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")
    return float(value)


def _validate_non_negative_finite(name: str, value: float) -> float:
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    return float(value)


def half_life_hours(s_0: float) -> float:
    """Return baseline memory half-life in hours: t_{1/2} = S_0 * ln(2)."""
    s0 = _validate_positive_finite("s_0", s_0)
    return s0 * math.log(2.0)


def compute_stability(
    s_0: float,
    beta: float,
    retrieval_count: int,
    omega: float,
) -> float:
    """Compute memory stability S(m_i) = S_0 * (1 + beta * ln(1 + n_i)) * omega(m_i)."""
    s0 = _validate_positive_finite("s_0", s_0)
    b = _validate_positive_finite("beta", beta)
    w = _validate_positive_finite("omega", omega)
    if isinstance(retrieval_count, bool) or not isinstance(retrieval_count, int) or retrieval_count < 0:
        raise ValueError(f"retrieval_count (n_i) must be an integer >= 0, got {retrieval_count!r}")
    return s0 * (1.0 + b * math.log1p(retrieval_count)) * w


def effective_half_life_hours(
    s_0: float,
    beta: float,
    retrieval_count: int,
    omega: float,
) -> float:
    """Return effective half-life S(m_i) * ln(2) accounting for retrieval count and importance."""
    return compute_stability(s_0=s_0, beta=beta, retrieval_count=retrieval_count, omega=omega) * math.log(2.0)


def compute_retention(
    current_ts_hours: float,
    last_access_ts_hours: float,
    retrieval_count: int,
    omega: float,
    *,
    s_0: float = 24.0,
    beta: float = 0.5,
    clamp_negative_delta: bool = False,
) -> float:
    """Compute Ebbinghaus temporal retention C_temp(m_i, t) = exp(-(t - t_last) / S(m_i)).

    Parameters
    ----------
    current_ts_hours:
        Query timestamp t in hours.
    last_access_ts_hours:
        Timestamp t_last(m_i) of the card's creation or most recent retrieval in hours.
    retrieval_count:
        Number of prior successful retrievals n_i >= 0.
    omega:
        Discrete importance weight omega(m_i) > 0 from Eq. (3).
    s_0:
        Base stability parameter S_0 > 0 in hours.
    beta:
        Logarithmic spacing reinforcement coefficient beta > 0.
    clamp_negative_delta:
        If False (default), raise ValueError when current_ts_hours < last_access_ts_hours.
        If True, clamp delta_t to 0.0.
    """
    t = _validate_non_negative_finite("current_ts_hours", current_ts_hours)
    t_last = _validate_non_negative_finite("last_access_ts_hours", last_access_ts_hours)
    delta_t = t - t_last
    if delta_t < 0.0:
        if clamp_negative_delta:
            delta_t = 0.0
        else:
            raise ValueError(
                f"Causal violation: current_ts_hours ({t}) < last_access_ts_hours ({t_last})"
            )
    stability = compute_stability(
        s_0=s_0,
        beta=beta,
        retrieval_count=retrieval_count,
        omega=omega,
    )
    return math.exp(-delta_t / stability)


def compute_card_retention(
    card: MemoryCard,
    current_ts_hours: float,
    *,
    s_0: float = 24.0,
    beta: float = 0.5,
    clamp_negative_delta: bool = False,
) -> float:
    """Convenience wrapper computing C_temp(card, t) directly from a MemoryCard."""
    return compute_retention(
        current_ts_hours=current_ts_hours,
        last_access_ts_hours=card.last_access_ts_hours,
        retrieval_count=card.retrieval_count,
        omega=card.omega,
        s_0=s_0,
        beta=beta,
        clamp_negative_delta=clamp_negative_delta,
    )


def reinforce_card(card: MemoryCard, access_ts_hours: float) -> MemoryCard:
    """Reinforce a memory card causally AFTER selection into S*.

    Increments `retrieval_count` by 1 and updates `last_access_ts_hours = access_ts_hours`.
    """
    ts = _validate_non_negative_finite("access_ts_hours", access_ts_hours)
    if ts < card.last_access_ts_hours:
        raise ValueError(
            f"Causal violation in reinforce_card: access_ts_hours ({ts}) < "
            f"card.last_access_ts_hours ({card.last_access_ts_hours})"
        )
    card.retrieval_count += 1
    card.last_access_ts_hours = ts
    return card


def maybe_consolidate_to_semantic(card: MemoryCard, min_retrievals: int = 2) -> bool:
    """Promote repeatedly retrieved episodic cards to semantic memory.

    Transitions `MemoryTier.EPISODIC -> MemoryTier.SEMANTIC` when
    `card.retrieval_count >= min_retrievals`. Returns True if promoted, False otherwise.
    Never modifies `MemoryTier.RULE` or already-semantic cards.
    """
    if isinstance(min_retrievals, bool) or not isinstance(min_retrievals, int) or min_retrievals < 1:
        raise ValueError(f"min_retrievals must be an integer >= 1, got {min_retrievals!r}")
    if card.tier == MemoryTier.EPISODIC and card.retrieval_count >= min_retrievals:
        card.tier = MemoryTier.SEMANTIC
        return True
    return False
