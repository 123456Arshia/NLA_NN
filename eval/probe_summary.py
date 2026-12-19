"""Untimed, paired GMRES diagnostics and counterfactual guard decisions."""
from __future__ import annotations

import math
from collections import defaultdict
from statistics import median


GROUP = ("case", "rhs_type", "horizon", "restart")
METHODS = {"jacobi_warm": "jacobi", "rgs_raw": "raw", "oracle_matched": "oracle",
           "jacobi_minres": "scalar"}
THRESHOLDS = (0.70, 0.85, 0.95, 1.0, None)  # None forces every neural proposal.


def _pair(methods):
    j, n, oracle, scalar = (methods[k] for k in ("jacobi", "raw", "oracle", "scalar"))
    if j["initial_residual"] <= 0 or j["preconditioned_initial_residual"] <= 0:
        raise ValueError("Jacobi residual must be positive for direction comparisons")

    # A failed solve has a budget count, not a time-to-convergence observation.
    def delta(left, right):
        if left["converged"] and right["converged"]:
            return left["iterations"] - right["iterations"]
        return None

    return {
        **{f"{name}_{field}": row[field] for name, row in methods.items()
           for field in ("iterations", "converged", "initial_residual", "preconditioned_initial_residual")},
        "residual_ratio": n["initial_residual"] / j["initial_residual"],
        "preconditioned_ratio": n["preconditioned_initial_residual"] / j["preconditioned_initial_residual"],
        "residual_cosine": n["residual_cosine"],
        "raw_delta": delta(n, j),
        "raw_oracle_delta": delta(n, oracle),
        "scalar_delta": delta(scalar, j),
    }


def _stats(deltas, prefix=""):
    valid = [d for d in deltas if d is not None]
    return {
        prefix + "jointly_converged": len(valid),
        prefix + "fewer_iterations": sum(d < 0 for d in valid),
        prefix + "more_iterations": sum(d > 0 for d in valid),
        prefix + "median_iteration_delta": median(valid) if valid else None,
    }


def _curve(pairs, threshold):
    # Select entire observed solves. Rejected proposals use Jacobi, including
    # its convergence status, even when forcing the raw start failed.
    accepted, rejected = [], []
    for p in pairs:
        use = threshold is None or p["raw_initial_residual"] <= threshold * p["jacobi_initial_residual"]
        (accepted if use else rejected).append(p)
    gains = sum(p["raw_converged"] and not p["jacobi_converged"] for p in accepted)
    losses = sum(p["jacobi_converged"] and not p["raw_converged"] for p in accepted)
    deltas = [p["raw_delta"] for p in accepted] + [0 for p in rejected if p["jacobi_converged"]]
    return {
        "threshold": threshold, "policy": "always_raw" if threshold is None else "guarded",
        "accepted": len(accepted),
        "guarded_converged": sum(p["jacobi_converged"] for p in pairs) + gains - losses,
        "convergence_gains": gains, "convergence_losses": losses,
        **_stats(deltas),
        "lower_residual_more_iterations": sum(
            p["residual_ratio"] < 1 and p["raw_delta"] > 0 for p in accepted if p["raw_delta"] is not None
        ),
        "missed_benefit": sum(p["raw_delta"] < 0 for p in rejected if p["raw_delta"] is not None),
        "avoided_harm": sum(p["raw_delta"] > 0 for p in rejected if p["raw_delta"] is not None),
        "missed_convergence_gains": sum(p["raw_converged"] and not p["jacobi_converged"] for p in rejected),
        "avoided_convergence_losses": sum(p["jacobi_converged"] and not p["raw_converged"] for p in rejected),
    }


def summarize_probes(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Return per-RHS pairs and one guard curve per matrix, RHS type, horizon and restart.

    Iteration differences use raw minus Jacobi, raw minus matched oracle, scalar
    minus Jacobi or selected start minus Jacobi. Negative means fewer steps.
    Missed benefit and avoided harm count rejected, jointly converged raw wins
    and losses. Convergence gains and losses have separate counters.
    """
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key = tuple(row[k] for k in GROUP)
        rhs = row["rhs_index"]
        method = METHODS.get(row["method"])
        methods = grouped[key][rhs]
        if method is None or method in methods:
            raise ValueError(f"Unknown or duplicate method for {key}, RHS {rhs}: {row['method']}")
        if not isinstance(row["converged"], bool) or row["iterations"] < 0:
            raise ValueError(f"Invalid solve outcome for {key}, RHS {rhs}")
        if any(not 0 <= row[k] < math.inf for k in ("initial_residual", "preconditioned_initial_residual")):
            raise ValueError(f"Invalid initial residual for {key}, RHS {rhs}")
        methods[method] = row

    diagnostics, curves = [], []
    for key, systems in sorted(grouped.items()):
        group = dict(zip(GROUP, key))
        pairs = []
        for rhs, methods in sorted(systems.items()):
            if len(methods) != len(METHODS):
                raise ValueError(f"Incomplete method set for {key}, RHS {rhs}")
            pairs.append({**group, "rhs_index": rhs, **_pair(methods)})
        diagnostics.extend(pairs)
        # These controls use all forced starts and are constant across thresholds.
        common = {
            **group, "systems": len(pairs),
            **{m + "_converged": sum(p[m + "_converged"] for p in pairs) for m in METHODS.values()},
            "median_residual_ratio": median(p["residual_ratio"] for p in pairs),
            "median_preconditioned_ratio": median(p["preconditioned_ratio"] for p in pairs),
            "raw_lower_residual": sum(p["residual_ratio"] < 1 for p in pairs),
        }
        for name in ("raw", "raw_oracle", "scalar"):
            common.update(_stats((p[name + "_delta"] for p in pairs), name + "_"))
        curves.extend({**common, **_curve(pairs, t)} for t in THRESHOLDS)
    return diagnostics, curves
