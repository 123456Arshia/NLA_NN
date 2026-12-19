import json
import unittest

from eval.probe_summary import summarize_probes


def system(index, ratio, *, jacobi=10, raw=8, oracle=9, scalar=10, restart=50):
    # None denotes a budget failure. Ratios compare against a unit Jacobi residual.
    return [
        dict(case="example", rhs_type="random", rhs_index=index, horizon=4, restart=restart,
             method=method, iterations=100 if steps is None else steps, converged=steps is not None,
             initial_residual=res, preconditioned_initial_residual=res, residual_cosine=1.0)
        for method, steps, res in [("jacobi_warm", jacobi, 1.0), ("rgs_raw", raw, ratio),
                                   ("oracle_matched", oracle, ratio), ("jacobi_minres", scalar, 0.9)]
    ]


class ProbeSummaryTests(unittest.TestCase):
    def test_threshold_equality_and_rejected_effects(self):
        rows = system(0, 0.85, raw=12) + system(1, 0.9) + system(2, 1.1, raw=11)
        pairs, curves = summarize_probes(rows[::-1])
        json.dumps((pairs, curves), allow_nan=False)
        self.assertEqual([p["raw_oracle_delta"] for p in pairs], [3, -1, 2])
        self.assertEqual([r["accepted"] for r in curves], [0, 1, 2, 2, 3])
        guard = curves[1]
        self.assertEqual(guard["lower_residual_more_iterations"], 1)
        self.assertEqual((guard["missed_benefit"], guard["avoided_harm"]), (1, 1))
        self.assertEqual(guard["median_iteration_delta"], 0)
        self.assertEqual(guard["raw_median_iteration_delta"], 1)
        self.assertEqual(curves[-1]["policy"], "always_raw")

    def test_convergence_is_comparison_specific(self):
        rows = system(0, 0.8, jacobi=None, scalar=None) + system(1, 1.1, raw=None)
        pairs, curves = summarize_probes(rows)
        self.assertIsNone(pairs[0]["raw_delta"])
        self.assertEqual(pairs[0]["raw_oracle_delta"], -1)
        guard = curves[1]
        self.assertEqual((guard["guarded_converged"], guard["jointly_converged"]), (2, 1))
        self.assertEqual((guard["convergence_gains"], guard["avoided_convergence_losses"]), (1, 1))
        self.assertEqual((guard["missed_benefit"], guard["avoided_harm"]), (0, 0))
        self.assertEqual(guard["scalar_jointly_converged"], 1)
        self.assertEqual(curves[-1]["convergence_losses"], 1)
        self.assertIsNone(curves[-1]["median_iteration_delta"])

    def test_pairing_and_validation(self):
        rows = system(0, 0.5) + system(0, 0.5, restart=20)
        pairs, curves = summarize_probes(rows)
        self.assertEqual((len(pairs), len(curves)), (2, 10))
        for bad in (rows[:-1], rows + [rows[0]], [{**rows[0], "converged": "False"}] + rows[1:]):
            with self.assertRaises(ValueError):
                summarize_probes(bad)
