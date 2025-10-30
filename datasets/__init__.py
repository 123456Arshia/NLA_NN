"""
Phase 1 dataset tooling package.

The submodules expose a lightweight, dependency-friendly API that covers:
    * ingestion of curated SuiteSparse/Matrix Market matrices
    * procedural generators for Poisson, convection–diffusion, and circuit MNA systems
    * shared QA and metadata utilities

Keeping this namespace Pythonic (no side effects on import) makes it easy to
script the end-to-end dry run and later scale-outs.
"""

__all__ = [
    "io_utils",
    "qa_checks",
    "suitesparse_curate",
    "synth_poisson",
    "synth_convdiff",
    "synth_circuit_mna",
    "synth_structured_spd",
    "synth_random_linear",
    "split_manifest",
]
