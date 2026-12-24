# Research plan: when can a neural warm start pay for itself?

Draft, 24 December 2026. Updated the same day with Phase 0 findings and a literature check that narrowed two novelty claims (section 9). This plan turns the current technical report into a full research paper. The pilot numbers below came from short exploratory runs. They guided the design and must not be cited as results.

## 1. The paper in brief

**Working title.** *When can a neural warm start pay for itself? Cost, locality and error structure in Krylov solvers*

**Current claim.** One saved network did not speed up 30 small systems. A reviewer can answer, "your network was weak", and the evidence would support them.

**Proposed claim.** We explain and predict when any learned starting guess can save total time, then test that prediction with properly trained networks, strong classical methods and realistic problems.

The paper would contribute:

1. **A break-even rule** that predicts, for settings it has not seen, whether a start wins. It uses prediction cost, cost per iteration and iterations saved.
2. **How accurate a start must be.** Theory already says that removing the slowly converging error helps. We measure how precisely it must be removed at each tolerance, and whether trained networks get there.
3. **A limit for local networks** that holds however well they are trained.
4. **A fair benchmark** with documented training, several seeds, strong classical starts, and CPU and GPU timings.
5. **A map of where neural starts win and lose.**

Contributions 1, 3 and 4 now carry the novelty. Contribution 2 was first written as "the starting residual is the wrong target". Earlier work already makes much of that point, so it is now a measurement, not a discovery.

The paper is worth publishing whether the networks win or lose, because the question is *when*, not *whether*.

## 2. What has to change in the current study

| Problem | Evidence | Consequence |
|:--|:--|:--|
| The network's guesses are weak | They had a smaller residual than the Jacobi guess on 6 of 33 systems. On 12 of 33 they were no better than starting from zero (archived CSVs, both step counts) | The study cannot separate "neural starts fail" from "this network fails" |
| The training loss divides by ‖b‖ twice | `csr_to_graph` normalises b, then `compute_loss` divides by the original ‖b‖ again. Multiplying b by 10 cut the loss 100-fold while the true relative residual stayed at 0.619 | Large-‖b‖ samples barely count in training. The saved validation loss of 5.94 × 10⁻⁷ is not a squared relative residual |
| The network depends on units | Multiplying both A and b by 100 leaves the solution unchanged, but the guess's relative residual went from 0.62 to 2.82 | It cannot generalise reliably across matrices |
| Baselines are weak | Only zero and Jacobi starts, with Jacobi or no preconditioning | Reviewers will ask for multigrid, incomplete factorisation and direct solvers |
| Problems are small and artificial | 11 matrices, order at most 1,138, random Gaussian solutions | No evidence at sizes where iterative solvers matter |
| There is one checkpoint | The training split, logs and random state are lost | No estimate of variation between training runs |
| Matrices can leak between splits | When a family has only one size, the original splitter deals its samples out in turn, so one matrix can appear in training and test | Generalisation claims would be unsafe |
| Two-thirds of the saved network's steps were never trained | The saved optimizer state has zero gradient history for steps 5 to 12. The learning rate matches epoch 2 of the 18-epoch curriculum, the end of its easiest stage | The 4-versus-12-step comparison does not test a longer trained network. The report should say so |

The loss code is the same in the repository's first commit. The checkpoint was probably trained with it, but its lost history means we cannot prove that. The existing timings remain valid measurements of that checkpoint. They become the motivating pilot, and the archive stays unchanged.

### Phase 0 status

**Repaired and tested:** the loss, unit dependence, checkpoint selection across curriculum stages, validation batches that were silently skipped, and splits. The archived checkpoint still gives bit-identical guesses.

**Found, not yet changed.** These affect new data and network design, so they belong in Phases 1 and 2. Changing the first in place would also break reproduction of the archived benchmark.

| Finding | Check | Planned response |
|:--|:--|:--|
| The upwind convection–diffusion generator omits the flow term from the diagonal at inflow boundaries | On a 4 × 4 grid the inflow diagonal is 2.0 where the scheme requires 9.5 | Write and test a new generator. Keep the old one for the archive |
| The "stabilized" generator contains no flow term | Its matrix is symmetric and identical when the flow is reversed | Do not use it. Replace it |
| Variable-coefficient Poisson is not a Darcy problem | It multiplies rows by the coefficient, giving a nonsymmetric matrix | Write a flux-form generator |
| The network cannot output large enough values | Each step is capped at 0.3 per unknown, so 12 steps reach 3.6. A smooth Poisson solution needs 6.9 at 256 unknowns and 52.3 at 16,384 | Test other output scalings in Phase 2 |
| Messages follow the transposed matrix | For an upper-triangular system, information first moves the wrong way. The residual still carries the right direction | Compare both directions in Phase 2 |

## 3. What the pilot runs suggest

All pilots used the 2D Poisson equation on one CPU thread with few random inputs.

**Prediction is extremely expensive.** Four network steps took far longer than the whole solve.

| Unknowns | Four-step prediction | Full Jacobi-CG solve | Multigrid-CG, including setup |
|--:|--:|--:|--:|
| 961 | 82 ms | 1.5 ms | 6.1 ms |
| 16,129 | 1,730 ms | 49 ms | 31 ms |
| 65,025 | 7,479 ms | 322 ms | 106 ms |

**A smaller residual buys little.** With 16,384 unknowns, shrinking the whole error by 15% saved 1% of iterations. The current guard accepts guesses at exactly that level. A tenfold reduction saved 17%.

**The type of error matters more than its size.** On the same system the Jacobi start took 313 iterations.

| Error removed from the Jacobi start (requires the known solution) | Starting residual | Iterations |
|:--|--:|--:|
| Nothing | 0.555 | 313 |
| Fine-scale part | 0.009 | 270 |
| Smooth part | 0.555 | **39** |

Making the residual 60 times smaller saved 14%. Leaving it unchanged but removing the smooth error saved 88%. This extends the report's GMRES finding to CG and gives a likely explanation for it. A simple coarse-grid start did *not* capture the gain: it saved about 10–15% at three sizes and nothing at the largest. How accurately smooth error must be removed is therefore the question to measure. Classical work on deflation explains why exact removal helps, and a [2024 study](https://arxiv.org/abs/2410.02204) shows that approximate removal leaves some of the slow error behind.

**Local networks may be limited by design.** For Gaussian solutions we can compute the most accurate guess available to *any* method that sees only a fixed neighbourhood, even one that knows A exactly. With 12 hops on 2,304 unknowns, that guess saved a median of 9% of iterations for rough solutions and 4% for smooth ones. It is optimal for average error, not for iteration count, so it is a strong reference rather than a proof about iterations.

## 4. Questions and tests

Each hypothesis has a result that would count against it. Thresholds will be frozen before the final test set is opened.

| | Hypothesis | Main test | Evidence against it |
|:--|:--|:--|:--|
| H1 | A measure of slowly converging error predicts saved iterations better than the true or preconditioned residual does, across learned and classical starts | Rank correlation on held-out systems, over many kinds of start | Either residual predicts about equally well |
| H2 | At fixed depth, the benefit of a local predictor shrinks as the problem grows | Best local guess against size, hops and solution smoothness, plus trained local networks | Savings hold steady as size grows |
| H3 | Properly trained networks do not beat the best classical alternative of equal cost | Total time against tuned classical methods | A network's 95% interval for the time ratio lies wholly below 1 |
| H4 | The break-even rule predicts wins and losses | Fit on development problems, then predict unseen settings | Fewer than 90% of clear wins and losses predicted correctly |
| H5 | The residual-direction effect in restarted GMRES extends beyond the `cdde` matrices | Neural, matched and random directions with equal residual norm | Neural directions behave like random ones |

**Break-even rule.** A warm start wins only if

> prediction time + checking time < iterations saved × time per iteration

For repeated solves, setup, data generation and training time are divided by the number of solves. We report how many solves are needed to repay them.

## 5. Experiments

### E1. Error structure and savings
Build controlled starts that remove chosen parts of the error, at several strengths. Vary the *accuracy* of the removal against the solver tolerance, because exact removal is already understood. Cover CG and GMRES, and no, Jacobi, incomplete-factorisation and multigrid preconditioning. This gives the measure for H1.

### E2. Limits of local prediction
Compute the best local guess for several operators, sizes and solution types. State and prove the result for estimation error. Report iteration effects as experiments. Compare trained networks against this reference to separate *poor training* from *poor architecture*.

### E3. Fair benchmark

**Learned starts**

| Arm | Purpose |
|:--|:--|
| Archived network | Historical reference only |
| Corrected recurrent graph network, three widths | Is the original idea sound once trained properly? |
| Multiscale graph network | Can long-range communication remove smooth error? |
| Fourier or U-Net neural operator on regular grids | The strongest published setting for neural starts |

Train with three losses: residual, energy-norm error, and the published [iteration-count loss](https://arxiv.org/abs/2206.08594) of Arisaka and Li. The last is essential. Without it, a reviewer can say the networks were trained for the wrong goal. Choose between them on validation data only.

**Classical starts**
- Zero, Jacobi, and optimally scaled Jacobi.
- Extra solver iterations costing the same time as the network.
- Previous time step, extrapolation, and projection onto earlier solutions. Extrapolation gave the fastest solves in a [2020 GPU study](https://arxiv.org/abs/2009.10863), so it is the one to beat.
- A deflation start built from a few approximate slow eigenvectors, and a subspace recycled from earlier solves.
- **The same subspace used throughout the solve, not only at the start.** This shows whether a starting guess is the right place to put the information at all.
- **A projection basis (POD) built from the network's own training data.** This is the key control because it uses the same information without a neural network.
- A coarse-grid solve.

**Complete solvers.** CG and GMRES with no preconditioner, Jacobi, incomplete factorisation and algebraic multigrid, plus a sparse direct solver. Every method gets the same tuning budget.

**Problems**

| Family | Why |
|:--|:--|
| Poisson, 2D and 3D | Clean link to theory |
| Darcy flow with variable coefficients | Common neural-operator benchmark |
| Convection–diffusion over a range of flow strengths | Nonsymmetric, tests GMRES |
| Linear elasticity | Harder symmetric problem with several unknowns per node |
| Time-dependent heat or flow sequence | Tests the realistic rival: the previous solution |
| At least 60 SuiteSparse matrices from varied groups | Tests transfer to real matrices, using supplied right-hand sides where they exist |

Sizes run from about 1,000 to 1 million unknowns where memory allows. Solutions are smooth, application-based or Gaussian, and reported separately.

### E4. Break-even map
Vary problem size, tolerance (10⁻⁴ to 10⁻¹⁰), preconditioner, solves per matrix, batch size, hardware and distance from the training data. Report the winning region and the rule's prediction in one main figure. Include graph reuse and many right-hand sides, the settings most favourable to the network.

### E5. GMRES mechanism
A [2021 study](https://arxiv.org/abs/2103.10975) already reported that learned starts changed the early convergence rate of restarted GMRES, in its case for the better. Our addition is a controlled test: equal residual norm, different direction. Extend the current diagnostic to at least 20 nonsymmetric matrices of different sizes. Add random directions with matched norms, matching after preconditioning, full GMRES, and SciPy's LGMRES and GCROT(m,k). Test whether excess iterations track the slowly converging part of the residual.

### E6. Check a published positive result
Reproduce one NOWS experiment with its released code, then add the stronger baselines above. If it wins, the break-even rule should explain why. Contact its authors before publishing a disagreement. The paper leaves four things to settle:

- **Previous solution.** Its smoke simulation predicts pressure from the previous step, but the paper does not report starting CG from that previous pressure.
- **Multigrid.** It names multigrid as future work and tests Jacobi, SSOR and incomplete factorisations.
- **Units.** Confirm whether each reported time covers one solve or a whole test set before comparing break-even counts.
- **Stopping rule.** Confirm that both starts stop at the same absolute residual.

## 6. Rules that make the result credible

- **Unit of analysis:** the matrix, not the right-hand side or timing repeat. Confidence intervals resample whole matrices or matrix groups.
- **Splits:** by matrix and by SuiteSparse group. The final test set is opened once.
- **Replication:** five training seeds for each main network and at least 30 test operators per PDE family.
- **Main outcome:** paired total time to a verified solution, against the best classical method chosen on validation data.
- **Failures:** always counted and shown in performance profiles, never dropped from the denominator.
- **Stopping rule:** every start stops at the same true residual relative to ‖b‖, never relative to its own starting residual. The choice changes how much a good start appears to save.
- **Timing:** same machine, precision and tolerance, with interleaved order. Network and solver are compared on the same device. Single-use and reused-setup costs are both reported.
- **Multiple tests:** H1–H5 are confirmatory and corrected together. Everything else is labelled exploratory.
- **Protocol:** the analysis plan, splits and thresholds are committed and tagged before the final run.

## 7. Order of work

| Phase | Work | Move on when |
|:--|:--|:--|
| 0. Repair | Fix the loss, unit dependence, checkpoint selection and splits. Add tests. Read the closest papers in full | Rescaling tests pass and no matrix crosses splits (**both met**). Papers read (**one outstanding**, section 9) |
| 1. Theory and cheap tests | E1, E2, corrected problem generators and the break-even model, mostly on CPU | The H1 measure works on held-out development problems, or H1 is dropped |
| 2. One-family trial | Train every arm on Poisson, with all baselines | The corrected network beats the Jacobi residual on unseen matrices. If not, diagnose before scaling |
| 3. Freeze | Set sample sizes from Phase 2 variation. Tag the protocol | You approve the protocol |
| 4. Main runs | E3 to E6 across all families, seeds and hardware | All planned cells finish or have a recorded failure |
| 5. Paper | Analysis, figures, archive, internal review, preprint, submission | Every number regenerates from raw data |

**Smallest publishable version:** E1, E2, Poisson, Darcy, convection–diffusion, SuiteSparse and E5. Drop elasticity, 3D and E6 first if time runs short.

## 8. Computing

Phases 0 and 1 need no GPU. For the main runs, a first budget is 80 training runs (4 networks × 4 families × 5 seeds) plus 54 ablation runs, at 20,000 steps each. The original-size network took 0.17–0.27 s per step on three CPU threads with one 1,024-unknown system. That is roughly 125–200 hours at the *smallest* size, and larger systems need a GPU. Phase 2 will replace this estimate with measured GPU times.

- **Kaggle:** training, within its weekly quota.
- **Colab Pro:** larger training runs and same-machine GPU timing.
- **CPU timing:** one quiet, dedicated machine. Shared cloud machines are too noisy to be the only source.

## 9. Closest work

Checked on 24 December 2026. "Read" says how far each paper was read, so nothing here rests silently on an abstract.

**Learned starting guesses**

| Work | What it establishes | What it leaves for us | Read |
|:--|:--|:--|:--|
| [NOWS](https://arxiv.org/abs/2511.02481) (CMAME 2026) | Neural-operator starts cut runtime by 24–32% on Poisson, 15–19% on Darcy and 87% on plates with holes. Inference time is included. It also counts the solves needed to repay training | No multigrid or previous-solution comparison, and no rule for predicting a win in a new setting | Main text and most of the supplement |
| [Principled Acceleration of Iterative Methods](https://arxiv.org/abs/2206.08594) (ICML 2023) | **Closest to our error argument.** Minimising solution error need not reduce iterations. Offers a loss that targets iteration count | Wall time, prediction cost, large systems and strong classical starts. Its results are iteration counts | Main text |
| [Accelerating GMRES with deep learning](https://arxiv.org/abs/2103.10975) (2021) | About 2× faster on small Poisson grids. The gain came mostly from faster early convergence, not a smaller starting residual | Controlled tests of residual direction | Key sections |
| [Learning preconditioners for CG](https://arxiv.org/abs/2305.16432) (ICML 2023) | Adding a learned start to its learned preconditioner saved some iterations at loose tolerances. At 10⁻¹² it saved at most 2 and sometimes cost more | Learned starts tested on their own | Key sections |
| [Frequency Transfer](https://diamhomes.ewi.tudelft.nl/~kvuik/numanal/kiewiet_afst.pdf) (Delft MSc thesis, July 2026) | **Asks our H1 question for Helmholtz.** A start with 12 times less error had a residual 11.6 times *larger* and still saved no iterations. In 2D its starts saved 0.5–3.6%. It found the preconditioned residual a better guide than the true one | It names a correlation study of error and residual against savings as its top follow-up, and does not count time. H1 is that study, on other problems | Summary, results and conclusions |
| [Vigot, Cuenot and Vermorel](https://www.iccs-meeting.org/archive/iccs2024/papers/148340374.pdf) (ICCS 2024) | A graph network that corrects the previous solution, on up to 2.7 million nodes | Reports prediction error only. Iteration and time results were left for later | Full |
| [Vigot and Cuenot](https://doi.org/10.1007/s44205-026-00191-z) (2026) | A recurrent graph network for the same task. **Closest to our network** | To be judged after reading | Not yet |
| [Spectrally Safe Warm-Starts](https://arxiv.org/abs/2606.21828) (2026) | A guess with low average error can make Newton's Jacobian indefinite. This concerns nonlinear solves, not iteration counts on one linear system | Linear systems | Most of the main text |
| [Neural Krylov Iteration](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e88870ec82f2469b0ddf32c817920c68-Abstract.html) (NeurIPS 2024) | Predicts a subspace and uses it throughout GMRES. In its main tests it was 1.3 to 5.5 times as fast as GMRES, and most of the gain survived at a tolerance of 10⁻¹² | A learned start used once, and the same information used throughout | Key sections |

**Classical results that limit our claims**

| Work | What it establishes | Read |
|:--|:--|:--|
| Deflated and augmented CG ([framework](https://arxiv.org/abs/1206.1506), [survey](https://arxiv.org/abs/1303.5692), [2024 study](https://arxiv.org/abs/2410.02204)) | Removing slowly converging components from the starting residual speeds up CG. Approximate components do this imperfectly | Key sections |
| [CG with spectral initialisation](https://arxiv.org/abs/2602.09696) (2026) | Makes the same argument for 3D Poisson, with a quantum computer supplying the start | Key sections |
| [Locality limits of CG](https://arxiv.org/abs/2601.10322) (2026) | CG itself moves information one graph edge per iteration | Key sections |
| [Message-passing networks and triangular factors](https://openreview.net/forum?id=YIr9SzD3C9) (TMLR 2026) | Locality stops graph networks learning some preconditioners | Key sections |
| [Initial guesses for sequences](https://arxiv.org/abs/2009.10863) (SISC 2021) | Projection and extrapolation were 1.35 to 1.87 times as fast as starting from the previous solution. With a tolerance set relative to b, that fell to 1.04 to 1.47 | Key sections |
| [The tortoise and the hare restart GMRES](https://personal.math.vt.edu/embree/39961.pdf) (2003) | Whether restarted GMRES converges can depend very sensitively on the starting residual, shown on 3 × 3 examples. It asks how common this is in practice | Full |

**Context:** a [survey](https://arxiv.org/abs/2610.07211) (2026), [weak baselines and reporting biases](https://www.osti.gov/pages/biblio/2475825) (2024), and [whether trunk-basis preconditioners need training](https://arxiv.org/abs/2611.27582) (2026).

### What still looks new

- **The gap is recognised.** The survey says it remains unclear whether a learned start necessarily saves iterations or time, and that a systematic comparison with classical sequence methods deserves study.
- **Limits of local starting guesses.** We found locality results for CG and for learned preconditioners, but none for starting guesses.
- **Predicting wins in advance.** We found break-even counts for training cost, but no rule tested on unseen settings.
- **Published numbers leave room for H1.** On its 64 × 64 Poisson problem, NOWS starts with a residual about 100 times smaller and saves 24% of the time. Its error size barely tracks the savings there (correlation −0.11), but tracks them better in its Darcy and smoke tests (about 0.45 to 0.67 in size). Residual size is therefore not useless, and H1 could fail.

"We found none" reflects a limited search. Repeat it before freezing the protocol and again before submission.

## 10. Publication

**First choice: TMLR.** Its [main criterion](https://www.jmlr.org/tmlr/acceptance-criteria.html) is whether evidence supports the claims, which suits a careful mixed or negative result. **Alternative:** *SIAM Journal on Scientific Computing*, if the theory and solver results become the strongest part. Its current rules still need checking.

Three things to settle early:

- **Endorsement.** arXiv now appears to require first-time authors without a qualifying record to be [endorsed by an established author](https://info.arxiv.org/help/endorsement.html).
- **AI assistance.** TMLR's [FAQ](https://jmlr.org/tmlr/faq.html) bars AI authors and expects ideas, claims and results to be human-sourced. Read the exact policy before drafting. You must direct, check and be able to defend every claim, and the use of AI tools must be disclosed.
- **An expert reader.** Feedback from a numerical linear algebra researcher before Phase 3 would reduce risk more than extra computing.

## 11. Main risks

| Risk | Response |
|:--|:--|
| Earlier work covers more of the argument than we found | This has already happened once, for the error argument. The weight has moved to the local limit, the break-even rule and the benchmark. Repeat the search before Phase 3 |
| Networks win clearly | Report it. The map explains where and why |
| The error measure works only on simple grids | Limit the claim to those problems and report the failure |
| Classical implementations are poorly tuned | Use established libraries, equal tuning budgets and an expert check |
| Scope grows too large | Fall back to the smallest publishable version |
