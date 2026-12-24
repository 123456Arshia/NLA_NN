"""Frozen analysis of eval/error_study.py. docs/phase1.md states the decision rules.

    python -m eval.error_analysis reports/phase1/heldout.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

# Chosen on the tuning problems.
BASELINE = "preconditioned_residual"
CANDIDATE = "paired"  # The larger of the preconditioned residual and the slow error.
TOL = "1e-08"
MINIMUM_GAIN = 0.05


def load(path: Path) -> list[dict]:
    rows = []
    with Path(path).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            row["paired"] = max(float(row["preconditioned_residual"]), float(row["slow"]))
            rows.append(row)
    return rows


def saving(row: dict, tol: str = TOL) -> float:
    """Share of the zero start's iterations that this start saves."""
    return 1.0 - float(row[f"iterations_{tol}"]) / float(row[f"zero_{tol}"])


def digits_rule(row: dict, measure: str, tol: str = TOL) -> float:
    """Predicted saving: digits gained in the measure over digits the solver must gain."""
    gained = math.log(max(float(row[measure]), 1e-300)) / math.log(float(tol))
    return min(max(gained, -1.0), 1.0)


def rank_agreement(rows: list[dict], measure: str) -> dict[str, float]:
    """Mean within-load rank correlation for each operator, over its starts."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((row["system"], row["preconditioner"], row["load"], row["seed"]), []).append(row)
    scores: dict[str, list[float]] = {}
    for key, group in groups.items():
        rho = spearmanr([float(r[measure]) for r in group], [-saving(r) for r in group])[0]
        scores.setdefault(key[0], []).append(float(rho))
    return {name: float(np.mean(values)) for name, values in scores.items()}


def bootstrap_interval(values, draws: int = 10000, seed: int = 0) -> list[float]:
    """95% percentile interval for the mean, resampling whole operators."""
    values = np.asarray(values, dtype=float)
    picks = np.random.default_rng(seed).integers(values.size, size=(draws, values.size))
    return [float(q) for q in np.quantile(values[picks].mean(axis=1), [0.025, 0.975])]


def rule_accuracy(rows: list[dict], measure: str, tol: str = TOL) -> dict[str, float]:
    gap = np.array([digits_rule(r, measure, tol) - saving(r, tol) for r in rows])
    return dict(median_error=float(np.median(np.abs(gap))), within_005=float(np.mean(np.abs(gap) < 0.05)),
                within_010=float(np.mean(np.abs(gap) < 0.10)), mean_bias=float(np.mean(gap)))


def analyse(rows: list[dict]) -> dict:
    natural = [r for r in rows if r["group"] == "natural"]
    controlled = [r for r in rows if r["group"] == "controlled"]
    measures = ("residual", BASELINE, "energy", "error", "slow", "coarse", "slow_clock", "span_clock", CANDIDATE)
    agreement = {m: rank_agreement(natural, m) for m in measures}
    gain = {name: agreement[CANDIDATE][name] - agreement[BASELINE][name] for name in agreement[BASELINE]}
    interval = bootstrap_interval(list(gain.values()))
    mean = float(np.mean(list(gain.values())))
    if interval[0] <= 0:
        verdict = "dropped: no clear gain over the residual"
    elif mean < MINIMUM_GAIN:
        verdict = "dropped as a headline: the gain is real but small"
    else:
        verdict = "kept"
    rule = {m: rule_accuracy(natural, m) for m in ("residual", BASELINE, "slow", CANDIDATE)}
    accurate = rule[CANDIDATE]["median_error"] <= 0.04 and rule[CANDIDATE]["within_010"] >= 0.75
    return dict(
        rows=len(rows), operators=sorted(gain), unsolved=sum(math.isnan(saving(r)) for r in rows),
        h1=dict(verdict=verdict, mean_gain=mean, interval=interval, gain_by_operator=gain,
                mean_agreement={m: float(np.mean(list(a.values()))) for m, a in agreement.items()},
                controlled_agreement={m: float(np.mean(list(rank_agreement(controlled, m).values()))) for m in measures} if controlled else None),
        digits_rule=dict(holds=accurate, natural=rule,
                         by_tolerance={t: rule_accuracy(natural, CANDIDATE, t) for t in ("1e-04", "1e-06", "1e-08")},
                         by_preconditioner={p: rule_accuracy([r for r in natural if r["preconditioner"] == p], CANDIDATE)
                                            for p in dict.fromkeys(r["preconditioner"] for r in natural)}),
        costly_starts={kind: float(np.mean([saving(r) < -0.01 for r in natural if r["load"] == kind]))
                       for kind in dict.fromkeys(r["load"] for r in natural)},
        by_start={name: dict(predicted=float(np.median([digits_rule(r, CANDIDATE) for r in natural if r["start"] == name])),
                             residual_only=float(np.median([digits_rule(r, "residual") for r in natural if r["start"] == name])),
                             actual=float(np.median([saving(r) for r in natural if r["start"] == name])))
                  for name in dict.fromkeys(r["start"] for r in natural)},
    )


def against_zero(rows: list[dict]) -> dict:
    """Compare the digits rule with always predicting no saving.

    Added after the held-out results were seen, because most practical starts
    save little and the frozen pass mark did not guard against that.
    """
    natural = [r for r in rows if r["group"] == "natural"]
    groups = {"all practical starts": natural, "starts saving over 5%": [r for r in natural if saving(r) > 0.05]}
    result = {}
    for name, group in groups.items():
        actual = np.array([saving(r) for r in group])
        predictions = {"always zero": np.zeros(actual.size)}
        predictions.update({m: np.array([digits_rule(r, m) for r in group]) for m in ("residual", CANDIDATE)})
        result[name] = dict(count=actual.size, median_saving=float(np.median(actual)), rules={
            label: dict(median_error=float(np.median(np.abs(guess - actual))), within_010=float(np.mean(np.abs(guess - actual) < 0.10)))
            for label, guess in predictions.items()})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--against-zero", action="store_true", help="Run the comparison added after the results.")
    args = parser.parse_args()
    rows = [row for path in args.csv for row in load(path)]
    result = json.dumps(against_zero(rows) if args.against_zero else analyse(rows), indent=2)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
