# SuiteSparse matrix sources

The benchmark loads the following real matrices from the SuiteSparse Matrix
Collection. Orders and nonzero counts refer to the square operators after
expanding Matrix Market symmetry and dropping explicit zeros.

| Matrix | Domain | Order | Nonzeros |
| --- | --- | ---: | ---: |
| [HB/bcsstk03](https://sparse.tamu.edu/HB/bcsstk03) | Structural stiffness | 112 | 640 |
| [HB/1138_bus](https://sparse.tamu.edu/HB/1138_bus) | Power network | 1,138 | 4,054 |
| [Bai/cdde2](https://sparse.tamu.edu/Bai/cdde2) | Convection–diffusion | 961 | 4,681 |
| [Rajat/rajat04](https://sparse.tamu.edu/Rajat/rajat04) | Circuit simulation | 1,041 | 8,725 |

Run `python -m eval.run_experiments --suite suitesparse --horizon 4` to
download and evaluate the matrices. The benchmark records the source URL and
SHA-256 of each Matrix Market file. The legacy dataset dry run has its own
[starter list](../dry_run.py) for testing the dataset-generation workflow.

[Collection attribution and licensing](https://sparse.tamu.edu/about#license) ·
[Davis and Hu (2011)](https://doi.org/10.1145/2049662.2049663)
