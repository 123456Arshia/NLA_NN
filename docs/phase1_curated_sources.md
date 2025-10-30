# Phase 1 Curated Matrix Sources

The table below summarizes the starter set of real-world sparse matrices selected for Phase 1.  Every entry comes from the SuiteSparse Matrix Collection (SSMC) or Matrix Market.  Treat the SSMC license as [CC BY 4.0](https://sparse.tamu.edu/terms) unless the matrix metadata specifies a different license.  Harwell–Boeing (HB) matrices mirrored in Matrix Market follow the [Matrix Market terms](https://math.nist.gov/MatrixMarket/mmio-copyright.html) and cite the original authors.

| Domain bucket | Matrix (group/name) | Size (n) | nnz | Structure | Notes | Provenance |
| --- | --- | --- | --- | --- | --- | --- |
| Poisson / heat (SPD) | GHS_psdef/apache2 | 715,176 | 4,817,870 | symmetric, SPD | 3D PDE from Apache CTO structural/thermal model; great for large-scale solver stress. | SuiteSparse: https://sparse.tamu.edu/GHS_psdef/apache2 |
| | HB/bcsstk11 | 1,473 | 56,326 | symmetric, SPD | Stiffness matrix from structural engineering (HB set). | Matrix Market mirror: https://math.nist.gov/MatrixMarket/data/Harwell-Boeing/bcsstk/bcsstk11.html |
| | HB/bcsstk03 | 112 | 5,228 | symmetric, SPD | Small stiffness matrix, ideal for pipeline dry runs. | Matrix Market mirror: https://math.nist.gov/MatrixMarket/data/Harwell-Boeing/bcsstk/bcsstk03.html |
| Convection–diffusion / CFD (nonsym.) | Bai/cdde2 | 961 | 5,891 | nonsymmetric | 2D convection–diffusion discretization; moderate Peclet regime. | SuiteSparse: https://sparse.tamu.edu/Bai/cdde2 |
| | FEMLAB/ns3Da | 204,316 | 7,048,022 | nonsymmetric | FEMLAB-generated Navier–Stokes Jacobian (steady CFD). | SuiteSparse: https://sparse.tamu.edu/FEMLAB/ns3Da |
| | Fluorem/cavity11 | 456,626 | 8,589,350 | nonsymmetric, indefinite | Compressible RANS Jacobian; block-structured. (Representative Fluorem matrix.) | SuiteSparse: https://sparse.tamu.edu/Fluorem/cavity11 |
| Circuits / MNA (indefinite) | Rajat/rajat25 | 87,190 | 3,386,881 | unsymmetric | Circuit simulation matrix from Rajat’s MNA test set. | SuiteSparse: https://sparse.tamu.edu/Rajat/rajat25 |
| | Rajat/Raj1 | 263,743 | 8,476,171 | unsymmetric | Larger Rajat circuit benchmark with saddle-point structure. | SuiteSparse: https://sparse.tamu.edu/Rajat/Raj1 |
| | Freescale/circuit5M | 5,558,326 | 30,089,362 | unsymmetric | Industrial-scale circuit matrix (Freescale Semiconductor). | SuiteSparse: https://sparse.tamu.edu/Freescale/circuit5M |
| Structured SPD (stiffness / power) | GHS_psdef/inline_1 | 503,712 | 36,816,342 | symmetric, SPD | Inline gear stiffness model; large engineering SPD system. | SuiteSparse: https://sparse.tamu.edu/GHS_psdef/inline_1 |
| | HB/1138_bus | 1,138 | 4,059 | symmetric, SPD | Power network admittance matrix (IEEE 1138 bus). | Matrix Market mirror: https://math.nist.gov/MatrixMarket/data/Harwell-Boeing/western/1138_bus.html |

**Usage notes**

- Cache the raw Matrix Market `.mtx` files alongside a `meta.json` capturing URL, license text or reference, original citation, and acquisition date.
- For large matrices (e.g., `circuit5M`), plan for chunked downloading or use the SuiteSparse REST API; record the SHA256 of the downloaded file for reproducibility.
- When mapping to the four buckets, keep track of multiple appearances of the same matrix if you draw different right-hand sides or sub-sample for size tiers; use stable identifiers such as `source_group`, `source_name`, and `sample_id` in metadata.
