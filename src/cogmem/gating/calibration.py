"""Optuna TPE hyperparameter calibration on the 0.05-step simplex (Risk R3)."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal

import optuna


def _snap_to_simplex_grid(
    raw_weights: tuple[float, float, float],
    step: float = 0.05,
    min_steps: int = 1,
) -> tuple[float, float, float]:
    """Project non-negative weights onto the discrete ``step``-spaced interior simplex.

    Guarantees ``w1 + w2 + w3 == 1.0``, ``w_j >= min_steps * step``, and every
    ``w_j`` is an exact multiple of ``step``.
    """
    n_steps = round(1.0 / step)
    if n_steps <= 0 or not math.isclose(n_steps * step, 1.0, abs_tol=1e-6):
        raise ValueError(f"1.0 must be an integer multiple of step, got step={step}")
    if min_steps < 0 or 3 * min_steps > n_steps:
        raise ValueError(
            f"min_steps={min_steps} invalid for n_steps={n_steps} (requires 0 <= 3*min_steps <= n_steps)"
        )

    free_steps = n_steps - 3 * min_steps
    total = sum(raw_weights)
    if total <= 0.0:
        scaled = [free_steps / 3.0, free_steps / 3.0, free_steps / 3.0]
    else:
        scaled = [free_steps * (w / total) for w in raw_weights]

    # Largest-remainder rounding so integer steps sum to exactly free_steps
    floors = [int(math.floor(x)) for x in scaled]
    remainders = [x - f for x, f in zip(scaled, floors, strict=True)]
    deficit = free_steps - sum(floors)
    order = sorted(range(3), key=lambda idx: (-remainders[idx], idx))
    for idx in order[:deficit]:
        floors[idx] += 1

    steps_out = [f + min_steps for f in floors]
    return (
        round(steps_out[0] * step, 6),
        round(steps_out[1] * step, 6),
        round(steps_out[2] * step, 6),
    )


def calibrate_mcdm_optuna(
    eval_fn: Callable[[dict[str, float]], float],
    *,
    split: str = "val",
    n_trials: int = 50,
    seed: int = 42,
    step: float = 0.05,
    arm_mode: Literal["full", "graph_only"] = "full",
    dirichlet_alpha: float = 1.5,
    min_steps: int = 1,
) -> dict[str, Any]:
    """Run Optuna TPE calibration strictly on the Validation split.

    Samples:
    - ``(w1, w2, w3)`` on the ``step``-spaced interior simplex (``0.05`` default,
      ``min_steps=1`` enforcing ``w_j >= 0.05``) using Dirichlet-regularized latent
      sampling (``dirichlet_alpha=1.5``) so Arm 4/5 never degenerates onto the
      ``w2 = 0.0`` Arm 3 boundary.
    - ``s0_hours`` in ``[6.0, 720.0]`` (log-uniform).
    - ``beta`` in ``[0.1, 3.0]``.
    - When ``arm_mode == "graph_only"`` (Arm 3): ``w2 = 0.0``, ``w1 + w3 = 1.0``,
      with ``w1 >= min_steps * step`` and ``w3 >= min_steps * step``.
    """
    if split != "val":
        raise ValueError(
            f"Optuna calibration MUST only run on Validation split ('val'), got split={split!r}"
        )
    if n_trials <= 0:
        raise ValueError(f"n_trials must be > 0, got {n_trials}")
    if arm_mode not in ("full", "graph_only"):
        raise ValueError(f"Unsupported arm_mode={arm_mode!r}; expected 'full' or 'graph_only'")
    if dirichlet_alpha <= 0.0:
        raise ValueError(f"dirichlet_alpha must be > 0, got {dirichlet_alpha}")

    n_steps = round(1.0 / step)
    if n_steps <= 0 or not math.isclose(n_steps * step, 1.0, abs_tol=1e-6):
        raise ValueError(f"1.0 must be an integer multiple of step, got step={step}")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def _objective(trial: optuna.Trial) -> float:
        if arm_mode == "full":
            # Dirichlet-regularized simplex transform mapped to 0.05-step grid
            u1 = trial.suggest_float("u1", 1e-4, 1.0)
            u2 = trial.suggest_float("u2", 1e-4, 1.0)
            u3 = trial.suggest_float("u3", 1e-4, 1.0)
            g1 = (-math.log(u1)) ** (1.0 / dirichlet_alpha)
            g2 = (-math.log(u2)) ** (1.0 / dirichlet_alpha)
            g3 = (-math.log(u3)) ** (1.0 / dirichlet_alpha)
            w1, w2, w3 = _snap_to_simplex_grid((g1, g2, g3), step=step, min_steps=min_steps)
            s0_hours = trial.suggest_float("s0_hours", 6.0, 720.0, log=True)
            beta = trial.suggest_float("beta", 0.1, 3.0)
        else:
            # Arm 3 (Graph RAG): w2 = 0.0, w1 + w3 = 1.0, interior w1,w3 >= min_steps*step
            low_k = min_steps
            high_k = n_steps - min_steps
            if low_k > high_k:
                raise ValueError(f"min_steps={min_steps} too large for n_steps={n_steps}")
            k1 = trial.suggest_int("k1_steps", low_k, high_k)
            w1 = round(k1 * step, 6)
            w2 = 0.0
            w3 = round((n_steps - k1) * step, 6)
            s0_hours = 24.0
            beta = 0.0

        params = {
            "w1": w1,
            "w2": w2,
            "w3": w3,
            "s0_hours": float(s0_hours),
            "beta": float(beta),
        }
        for key, val in params.items():
            trial.set_user_attr(key, val)

        score = float(eval_fn(params))
        return score

    study.optimize(_objective, n_trials=n_trials)

    best_trial = study.best_trial
    best_params = {
        "w1": float(best_trial.user_attrs["w1"]),
        "w2": float(best_trial.user_attrs["w2"]),
        "w3": float(best_trial.user_attrs["w3"]),
        "s0_hours": float(best_trial.user_attrs["s0_hours"]),
        "beta": float(best_trial.user_attrs["beta"]),
    }

    trial_history: list[dict[str, Any]] = []
    for t in study.trials:
        trial_history.append(
            {
                "number": t.number,
                "value": float(t.value) if t.value is not None else None,
                "w1": float(t.user_attrs.get("w1", 0.0)),
                "w2": float(t.user_attrs.get("w2", 0.0)),
                "w3": float(t.user_attrs.get("w3", 0.0)),
                "s0_hours": float(t.user_attrs.get("s0_hours", 0.0)),
                "beta": float(t.user_attrs.get("beta", 0.0)),
                "state": t.state.name,
            }
        )

    return {
        "split": split,
        "arm_mode": arm_mode,
        "seed": seed,
        "n_trials": n_trials,
        "step": step,
        "best_value": float(study.best_value),
        "best_params": best_params,
        "trials": trial_history,
    }
