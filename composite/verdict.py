"""Print the yes/no verdict from the stored test runs.

    python -m composite.verdict composite/results/test.json --method "long-both or standard, by trial"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from composite.evaluate import middle, saving, scaled

NEEDED = 10.0  # Percent, in both iterations and total time.


def judge(found, method, steps) -> dict:
    """Savings in percent with their 95% intervals, failures and the break-even step count of one method."""
    base = found["baseline"]
    runs = found[method]
    iterations = saving(middle(base, "iterations"), middle(runs, "iterations"))
    total = saving(scaled(base, steps, steps), scaled(runs, steps, steps))
    failed = sum(r["failed"] for name in ("baseline", method) for layout in found[name] for r in layout)
    # Time spent before the first step, against the time saved at every step.
    extra = np.median(middle(runs, "setup") + middle(runs, "network")) - np.median(middle(base, "setup"))
    gain = (np.median(middle(base, "solve")) - np.median(middle(runs, "solve"))) / steps
    even = float(np.ceil(extra / gain)) if gain > 0 else float("inf")
    return dict(iterations=iterations, total=total, failed=failed, even=even, runs=min(sum(map(len, found[name])) for name in ("baseline", method)),
                yes=bool(iterations[0] >= NEEDED and total[0] >= NEEDED and failed == 0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--method", required=True)
    args = parser.parse_args()
    for path in args.files:
        data = json.loads(path.read_text())
        v = judge(data["found"], args.method, data["steps"])
        span = lambda s: "{:+.1f}% [{:+.1f}, {:+.1f}]".format(*s)
        print(f"{path.stem}: {'YES' if v['yes'] else 'NO'}. Iterations saved {span(v['iterations'])}, time saved {span(v['total'])}, "
              f"{v['failed']} failed solves, break-even after {v['even']:.0f} steps, {v['runs']} timed runs per method")


if __name__ == "__main__":
    main()
