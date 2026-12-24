"""No matrix or SuiteSparse group may cross dataset splits."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
from scipy import sparse
from scipy.io import mmread, mmwrite

from datasets import split_manifest
from datasets.operator_identity import operator_identity, same_operator


def path_matrix(shift, n=12):
    return sparse.diags([-1.0, 2.0 + shift, -1.0], [-1, 0, 1], shape=(n, n), format="csr")


def record(path, A, domain="toy", **source):
    return dict(path=path, domain=domain, n=A.shape[0], kappa_bin="<=1e2", source=source, operator=operator_identity(A))


class IdentityTests(unittest.TestCase):
    def test_scale_storage_order_and_explicit_zeros_do_not_matter(self):
        A = sparse.random(40, 40, density=0.1, random_state=1, format="csr") + sparse.eye(40, format="csr") * np.pi
        reference = operator_identity(A)
        padded = A.tocoo()
        padded = sparse.csr_matrix((np.r_[padded.data, 0.0], (np.r_[padded.row, 0], np.r_[padded.col, 39])), A.shape)
        for name, other in (("scaled", 1e7 * A), ("negated", -A / 3), ("csc", A.tocsc()), ("zeros", padded)):
            with self.subTest(name):
                self.assertTrue(same_operator(reference, operator_identity(other)))
        with tempfile.TemporaryDirectory() as temp:
            mmwrite(Path(temp) / "A.mtx", A, precision=16)
            self.assertTrue(same_operator(reference, operator_identity(mmread(Path(temp) / "A.mtx"))))

    def test_small_value_and_pattern_changes_are_distinct(self):
        A = path_matrix(0.0, 200)
        changed = A.copy()
        changed[0, 0] *= 1.001
        self.assertFalse(same_operator(operator_identity(A), operator_identity(changed)))
        self.assertFalse(same_operator(operator_identity(A), operator_identity(path_matrix(0.0, 201))))


class SplitTests(unittest.TestCase):
    def records(self):
        rows = [record(f"toy/{shift}/{rhs}", (1.0 + rhs) * path_matrix(0.1 * shift))
                for shift in range(20) for rhs in range(3)]
        return rows + [record(f"single/{rhs}", path_matrix(9.0), domain="single") for rhs in range(4)]

    def split(self, rows, **kwargs):
        with redirect_stdout(io.StringIO()):
            return split_manifest.split_by_operator(rows, **kwargs)

    def test_each_matrix_stays_in_one_split(self):
        rows = self.records()
        splits = self.split(rows)
        split_manifest.check_disjoint(splits)
        self.assertEqual(sum(map(len, splits.values())), len(rows))
        self.assertEqual([len(splits[name]) for name in ("train", "val", "test")], [14 * 3 + 4, 9, 9])
        self.assertTrue(all(r["domain"] == "toy" for name in ("val", "test") for r in splits[name]))

    def test_size_based_split_leaks_and_is_detected(self):
        splits = split_manifest.split_records(self.records())
        with self.assertRaisesRegex(ValueError, "share a matrix or source group"):
            split_manifest.check_disjoint(splits)

    def test_assignment_is_independent_of_record_order_and_depends_on_seed(self):
        rows = self.records()
        paths = lambda splits: {name: {r["path"] for r in part} for name, part in splits.items()}
        reference = paths(self.split(rows))
        shuffled = rows[:]
        random.Random(3).shuffle(shuffled)
        self.assertEqual(paths(self.split(shuffled)), reference)
        self.assertNotEqual(paths(self.split(rows, seed=1)), reference)

    def test_suitesparse_groups_stay_together_across_domains(self):
        url = "https://sparse.tamu.edu/mat/{}/{}.tar.gz?download".format
        rows = [record(f"{group}/{i}", path_matrix(0.1 * i + 0.01 * g), domain=("a", "b")[i % 2],
                       source_url=url(group, f"m{i}"))
                for g, group in enumerate(("HB", "Bai", "Rajat", "Boeing")) for i in range(4)]
        splits = self.split(rows)
        located = {}
        for name, part in splits.items():
            for row in part:
                located.setdefault(row["path"].split("/")[0], set()).add(name)
        self.assertEqual({len(names) for names in located.values()}, {1})
        self.assertTrue(all(splits.values()))

    def test_manifest_without_identity_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Rebuild the manifest"):
            split_manifest.split_by_operator([dict(path="old", domain="toy")])


if __name__ == "__main__":
    unittest.main()
