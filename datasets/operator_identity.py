"""Recognise systems that share a matrix, whatever their right-hand side or units."""
from __future__ import annotations

import hashlib
from typing import Dict

import numpy as np
from scipy import sparse

PROBE_TOLERANCE = 1e-9


def operator_identity(A: sparse.spmatrix) -> Dict[str, object]:
    """Describe A by its sparsity pattern and three projections of its values.

    The values are divided by their norm and by the sign of the first entry, so
    A and cA agree for every nonzero c. Projections are compared with a
    tolerance because rescaling and text storage perturb the last digits.
    Row permutations and unequal row scalings count as different matrices.
    """
    A = sparse.csr_matrix(A, dtype=np.float64, copy=True)
    A.sum_duplicates()
    A.eliminate_zeros()
    A.sort_indices()
    digest = hashlib.sha256(np.asarray(A.shape, dtype="<i8").tobytes())
    digest.update(A.indptr.astype("<i8").tobytes())
    digest.update(A.indices.astype("<i8").tobytes())
    values = A.data
    if values.size:
        values = values / (np.linalg.norm(values) * np.sign(values[0]))
    index = np.arange(1, values.size + 1, dtype=np.float64)
    probes = [float(np.dot(values, np.cos(index * frequency))) for frequency in np.sqrt([2.0, 3.0, 5.0])]
    return {"pattern_sha256": digest.hexdigest(), "probes": probes}


def same_operator(left: Dict[str, object], right: Dict[str, object]) -> bool:
    return left["pattern_sha256"] == right["pattern_sha256"] and bool(
        np.all(np.abs(np.subtract(left["probes"], right["probes"])) <= PROBE_TOLERANCE)
    )
