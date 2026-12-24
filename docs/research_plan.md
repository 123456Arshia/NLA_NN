# Research plan: when can a neural warm start pay for itself?

Draft, 24 December 2026. Updated the same day with Phase 0 findings, a literature check that narrowed two novelty claims (section 9), the earlier study on the `research/sequence-warm-starts` branch (section 2), [Phase 1 results](phase1.md), and the new [training dataset](dataset.md). This plan turns the current technical report into a full research paper. The pilot numbers below came from short exploratory runs. They guided the design and must not be cited as results.

## 1. The paper in brief

**Working title.** *When can a neural warm start pay for itself? Cost, locality and error structure in Krylov solvers*

**Current claim.** One saved network did not speed up 30 small systems. A reviewer can answer, "your network was weak", and the evidence would support them.

**Proposed claim.** We explain and predict when any learned starting guess can save total time, then test that prediction with properly trained networks, strong classical methods and realistic problems.

The paper would contribute:

1. **A break-even rule** that predicts, for settings it has not seen, whether a start wins. It uses prediction cost, cost per iteration and iterations saved.
2. **When a published rule holds.** The share of iterations saved is roughly the digits gained divided by the digits required ([Sun et al., 2026](https://arxiv.org/abs/2607.17318)). A start with 1% error should save about a quarter of the work at 10⁻⁸. Phase 1 found that digits gained by smoothing barely count. We test the rule on trained networks.
3. **Limits for local starts** that hold however well a network is trained. On some loads, a start that sees *k* hops provably saves at most about *k* iterations ([proof](theory.md)). Typical loads on grids behaved the same way in Phase 1.
4. **A fair benchmark** with documented training, several seeds, strong classical starts, and CPU and GPU timings.
5. **A map of where neural starts win and lose.**

Contributions 1, 3 and 4 now carry the novelty. Contribution 2 was first written as "the starting residual is the wrong target". Earlier work makes much of that point, and Phase 1 did not support it for practical starts, so it has been replaced.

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
| The upwind convection–diffusion generator omits the flow term from the diagonal at inflow boundaries | On a 4 × 4 grid the inflow diagonal is 2.0 where the scheme requires 9.5 | **Done in Phase 1.** New generator in `datasets/pde_operators.py`. The old one stays for the archive |
| The "stabilized" generator contains no flow term | Its matrix is symmetric and identical when the flow is reversed | **Replaced in Phase 1** |
| Variable-coefficient Poisson is not a Darcy problem | It multiplies rows by the coefficient, giving a nonsymmetric matrix | **Done in Phase 1** |
| The network cannot output large enough values | Each step is capped at 0.3 per unknown, so 12 steps reach 3.6. A smooth Poisson solution needs 6.9 at 256 unknowns and 52.3 at 16,384 | Test other output scalings in Phase 2 |
| Messages follow the transposed matrix | For an upper-triangular system, information first moves the wrong way. The residual still carries the right direction | Compare both directions in Phase 2 |

### The earlier study

The `research/sequence-warm-starts` branch (19 December) holds a draft manuscript, a paused study of reusing earlier solutions, and tools for running it on Colab. **Recommendation: write one paper.** The finished experiments become its motivating pilot, and the reuse methods become classical baselines.

| Part | State | Use here |
|:--|:--|:--|
| CPU benchmark and Colab replication | Complete, also on `main` | Motivating pilot |
| 5,184-solve residual-direction study | Complete, also on `main` | Pilot for H5. Lead with the four-step results (below) |
| Reuse of earlier solutions | Paused, with 3 of 144 held-out blocks recorded as complete | Keep the code. Close the run as unfinished |
| Resumable Colab runner | Built and tested | CPU runs in Phase 4 |
| Draft manuscript | Interim | Source for the introduction, methods and pilot section |

The reuse code and its 50 tests run unchanged against `main`'s current code, so the files can be copied across. Merging the whole branch would conflict in 13 files.

**Lead with four steps.** The direction study's headline uses twelve steps, but only four were trained. On its main comparison (`Bai/cdde2`, Gaussian solutions, restart 50), the median excess over the matched control was 51 iterations at twelve steps and 9.5 at four. The effect does survive at four steps. On the three matrices where the network's residual was smaller than Jacobi's, 66 of 72 systems still needed more iterations, with a median of 34 extra. At restart 100 the median was 1.

**Why not finish the paused run**

- **Its networks were barely trained.** Both neural arms use the archived checkpoint. In a rough check they took about three-quarters or more of the running time at the largest grid size.
- **Three of its 12 test matrices are flawed.** They come from the convection–diffusion generator with the missing inflow term.
- **Its smooth sequences are smooth only in time.** Neighbouring unknowns are uncorrelated (−0.01), unlike the solution of a PDE.
- **Its candidate looks unlikely to win.** Cached sparse LU was the fastest competitor in all 12 development sequences. The candidate beat it in three, and in one of those (ratio 0.76) it never reused a solution, so that gap is timing noise. The two held-out ratios seen so far were both about 1.02, against a target of 0.90.
- **It is slow.** The six generated matrices alone would need roughly 15 hours for the two required passes, estimated from single solves.

**Its test set can no longer serve as ours.** This plan's pilots used three of its held-out matrices, the Poisson grids of side 32, 64 and 128. The rough timing check above ran one solve per method on all six generated ones. Its six public matrices are in the HB and Bai groups, which development already uses, so the rule in section 6 excludes them. All 12 move to development, and the final test set will be drawn from other groups.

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

**A Jacobi start is worth at most one iteration.** It is the first direction a zero start with the same preconditioner would try. More generally, a start built from *k* Jacobi sweeps can save at most *k* iterations. This follows directly from the optimality of CG and of GMRES without restarts, in exact arithmetic and in the norm each method minimises. It is probably known, so check before claiming it. Measured counts agree:

| Check | Iterations saved against a zero start |
|:--|:--|
| 21 archived CG systems, Jacobi start | 1 on 15 systems, 0 on 5, and 3 *lost* on 1 |
| Poisson, 9,216 unknowns, 4 / 12 / 50 sweeps | 4 / 12 / 34 |

The limit does not cover restarted GMRES, where the Jacobi start ranged from 3 iterations saved to 24 lost. A trained network is nonlinear, so it does not cover networks either. It does show that the study's main baseline is nearly a zero start, and what a network must do to be useful: supply information that a few cheap sweeps cannot.

**Local networks may be limited by design.** For Gaussian solutions we can compute the most accurate guess available to *any* method that sees only a fixed neighbourhood, even one that knows A exactly. (Twelve network *steps* see up to 23 hops, so this is closer to a six-step network.) With 12 hops on 2,304 unknowns, that guess saved a median of 9% of iterations for rough solutions and 4% for smooth ones. It is optimal for average error, not for iteration count, so it is a strong reference rather than a proof about iterations.

## 4. Questions and tests

Each hypothesis has a result that would count against it. Thresholds will be frozen before the final test set is opened.

| | Hypothesis | Main test | Evidence against it | After Phase 1 |
|:--|:--|:--|:--|:--|
| H1 | A measure of slowly converging error predicts saved iterations better than the true or preconditioned residual does, across learned and classical starts | Rank correlation on held-out systems, over many kinds of start | Either residual predicts about equally well | **Dropped.** The gain over the residual was 0.018, 95% interval −0.005 to 0.040. The digits rule replaces it |
| H2 | At fixed depth, the benefit of a local predictor shrinks as the problem grows | Best local guess against size, hops and solution smoothness, plus trained local networks | Savings hold steady as size grows | **Proved for some loads.** On typical rough loads, about one iteration per hop on six of eight matrices. Two small, dense meshes gave more |
| H3 | Properly trained networks do not beat the best classical alternative of equal cost | Total time against tuned classical methods | A network's 95% interval for the time ratio lies wholly below 1 | Not tested yet |
| H4 | The break-even rule predicts wins and losses | Fit on development problems, then predict unseen settings | Fewer than 90% of clear wins and losses predicted correctly | **Untested where it matters.** The pilot met its mark, but a trivial rule did equally well and the only network win was missed |
| H5 | The residual-direction effect in restarted GMRES extends beyond the `cdde` matrices and to properly trained networks | Neural, matched and random directions with equal residual norm | Neural directions behave like random ones | Not tested yet |

**Break-even rule.** A warm start wins only if

> prediction time + checking time < iterations saved × time per iteration

For repeated solves, setup, data generation and training time are divided by the number of solves. We report how many solves are needed to repay them.

## 5. Experiments

### E1. Error structure and savings
**Done for CG** ([results](phase1.md)). GMRES and trained networks remain. The original design was: build controlled starts that remove chosen parts of the error, at several strengths. Vary the *accuracy* of the removal against the solver tolerance, because exact removal is already understood. Cover CG and GMRES, and no, Jacobi, incomplete-factorisation and multigrid preconditioning. This gives the measure for H1.

### E2. Limits of local prediction
**The proofs are done** ([theory](theory.md)). Still to do: larger finite-element meshes, to explain the two exceptions in Phase 1, and trained networks. The original design was: compute the best local guess for several operators, sizes and solution types. State and prove the result for estimation error. Report iteration effects as experiments. Compare trained networks against this reference to separate *poor training* from *poor architecture*.

### E3. Fair benchmark

**Learned starts**

| Arm | Purpose |
|:--|:--|
| Archived network | Historical reference only |
| Corrected recurrent graph network, three widths | Is the original idea sound once trained properly? Phase 1 predicts it cannot pay for single solves, because one step costs far more than the two iterations it can save. Kept as the test of that prediction |
| Multiscale graph network | Can long-range communication remove smooth error? |
| Fourier or U-Net neural operator on regular grids | The strongest published setting for neural starts |

Train with three losses: residual, energy-norm error, and the published [iteration-count loss](https://arxiv.org/abs/2206.08594) of Arisaka and Li. The last matters because, without it, a reviewer can say the networks were trained for the wrong goal. Short trials before [Phase 2](phase2.md) found that the published count does not train here, and that losses with the solver inside saved fewer iterations than the energy error. Phase 2 repeats that comparison at full length for one network. Choose between losses on validation data only.

**Classical starts**
- Zero, Jacobi, and optimally scaled Jacobi. Expect these to be nearly equal in CG (section 3).
- Extra solver iterations costing the same time as the network.
- Previous time step, extrapolation, and projection onto earlier solutions. Extrapolation gave the fastest solves in a [2020 GPU study](https://arxiv.org/abs/2009.10863), so it is the one to beat. The earlier study already has tested code for all three.
- A deflation start built from a few approximate slow eigenvectors, and a subspace recycled from earlier solves.
- **The same subspace used throughout the solve, not only at the start.** This shows whether a starting guess is the right place to put the information at all.
- **A projection basis (POD) built from the network's own training data.** This is the key control because it uses the same information without a neural network.
- A coarse-grid solve.

**Complete solvers.** CG and GMRES with no preconditioner, Jacobi, incomplete factorisation and algebraic multigrid, plus a sparse direct solver. **For repeated solves, the direct solver keeps its factorisation.** That was the strongest competitor in the earlier study's development runs. Every method gets the same tuning budget.

**Problems**

| Family | Why |
|:--|:--|
| Poisson, 2D and 3D | Clean link to theory |
| Darcy flow with variable coefficients | Common neural-operator benchmark |
| Convection–diffusion over a range of flow strengths | Nonsymmetric, tests GMRES |
| Linear elasticity | Harder symmetric problem with several unknowns per node |
| Time-dependent heat or flow sequence, from real time stepping | Tests the realistic rival, the previous solution. Must be smooth in space as well as time. Keep the earlier study's low-rank and independent sequences as best and worst cases for reuse |
| At least 60 SuiteSparse matrices from varied groups | Tests transfer to real matrices, using supplied right-hand sides where they exist |

The [training dataset](dataset.md) now covers these families except 3D elasticity, plus Helmholtz, Stokes, unstructured meshes and resistor networks. Its 60 real test matrices come from 27 groups this project had not used. The main runs still need larger sizes.

Sizes run from about 1,000 to 1 million unknowns where memory allows. Solutions are smooth, application-based or Gaussian, and reported separately.

### E4. Break-even map
Vary problem size, tolerance (10⁻⁴ to 10⁻¹⁰), preconditioner, solves per matrix, batch size, hardware and distance from the training data. Report the winning region and the rule's prediction in one main figure. Include graph reuse and many right-hand sides, the settings most favourable to the network. Those settings also favour a stored factorisation, so find the size at which factorisation becomes too expensive, in 2D and 3D.

### E5. GMRES mechanism
A [2021 study](https://arxiv.org/abs/2103.10975) already reported that learned starts changed the early convergence rate of restarted GMRES, in its case for the better. Our addition is a controlled test: equal residual norm, different direction. Extend the current diagnostic to at least 20 nonsymmetric matrices of different sizes, using the repaired networks at their trained depth. The existing control keeps Jacobi's direction, which is one the solver would explore anyway, so it may be unusually favourable. Add random directions with matched norms, matching after preconditioning, full GMRES, and SciPy's LGMRES and GCROT(m,k). Test whether excess iterations track the slowly converging part of the residual.

### E6. Check a published positive result
Reproduce one NOWS experiment with its released code, then add the stronger baselines above. If it wins, the break-even rule should explain why. Contact its authors before publishing a disagreement. The paper leaves four things to settle:

- **Previous solution.** Its smoke simulation predicts pressure from the previous step, but the paper does not report starting CG from that previous pressure.
- **Multigrid.** It names multigrid as future work and tests Jacobi, SSOR and incomplete factorisations.
- **Units.** Confirm whether each reported time covers one solve or a whole test set before comparing break-even counts.
- **Stopping rule.** Confirm that both starts stop at the same absolute residual.

## 6. Rules that make the result credible

- **Unit of analysis:** the matrix, not the right-hand side or timing repeat. Confidence intervals resample whole matrices or matrix groups.
- **Splits:** by matrix and by SuiteSparse group. The final test set is opened once. Pilots, timing checks and debugging never use it.
- **Replication:** five training seeds for each main network and at least 30 test operators per PDE family.
- **Main outcome:** paired total time to a verified solution, against the best classical method chosen on validation data.
- **Failures:** always counted and shown in performance profiles, never dropped from the denominator.
- **Stopping rule:** every start stops at the same true residual relative to ‖b‖, never relative to its own starting residual. The choice changes how much a good start appears to save.
- **Timing:** same machine, precision and tolerance, with interleaved order. All methods for one problem run in one session, and the main timings are repeated on a second machine. Both rules come from the earlier protocol. Network and solver are compared on the same device. Single-use and reused-setup costs are both reported.
- **Multiple tests:** H1–H5 are confirmatory and corrected together. Everything else is labelled exploratory.
- **Protocol:** the analysis plan, splits and thresholds are committed and tagged before the final run.

## 7. Order of work

| Phase | Work | Move on when |
|:--|:--|:--|
| 0. Repair | Fix the loss, unit dependence, checkpoint selection and splits. Add tests. Read the closest papers in full | Rescaling tests pass and no matrix crosses splits (**both met**). Papers read (**three outstanding**, section 9) |
| 1. Theory and cheap tests | E1, E2, corrected problem generators and the break-even model, mostly on CPU. Copy the reuse solvers and their tests to `main` | The H1 measure works on held-out development problems, or H1 is dropped (**met: dropped**) |
| 2. One-family trial | Train every arm on Poisson, with all baselines ([plan and notebook](phase2.md)). The dataset is ready. Give networks no bias terms where possible, so that a zero load gives a zero guess. Put most of the budget into the multiscale and operator networks, which can see the whole domain | The corrected network beats the Jacobi residual on unseen matrices. If not, diagnose before scaling |
| 3. Freeze | Set sample sizes from Phase 2 variation. Tag the protocol, which replaces the one frozen on 19 December. Record that one as closed, unfinished | You approve the protocol |
| 4. Main runs | E3 to E6 across all families, seeds and hardware | All planned cells finish or have a recorded failure |
| 5. Paper | Analysis, figures, archive, internal review, preprint, submission | Every number regenerates from raw data |

**Smallest publishable version:** E1, E2, Poisson, Darcy, convection–diffusion, SuiteSparse and E5. Drop elasticity, 3D and E6 first if time runs short.

## 8. Computing

Phases 0 and 1 need no GPU. For the main runs, a first budget is 80 training runs (4 networks × 4 families × 5 seeds) plus 54 ablation runs, at 20,000 steps each. The original-size network took 0.17–0.27 s per step on three CPU threads with one 1,024-unknown system. That is roughly 125–200 hours at the *smallest* size, and larger systems need a GPU. Phase 2 will replace this estimate with measured GPU times.

- **Kaggle:** training, within its weekly quota.
- **Colab Pro:** larger training runs and same-machine GPU timing.
- **Colab CPU:** the earlier study's runner saves finished blocks and resumes in a new session. Adapt it for the long CPU runs.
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
| [Vigot and Cuenot](https://doi.org/10.1007/s44205-026-00191-z) (2026) | A recurrent graph network for the same task. **Closest to our network.** Our earlier report says it sped up flexible GMRES despite a larger starting residual. If so, it supports H1 and must be discussed | To be judged after reading | Not yet. Second-hand from our own report |
| [Spectrally Safe Warm-Starts](https://arxiv.org/abs/2606.21828) (2026) | A guess with low average error can make Newton's Jacobian indefinite. This concerns nonlinear solves, not iteration counts on one linear system | Linear systems | Most of the main text |
| [FEVessel](https://arxiv.org/abs/2607.17318) (Sun et al., 2026) | Gives the digits rule and a speedup formula with solver setup cost. With multigrid-preconditioned CG, its starts were 1.5 times as fast, network time included | The rule is not tested on other kinds of start. The speedup formula uses measured iteration counts, so it does not predict new settings | Abstract, results and appendix B |
| [The norm, not the labels](https://arxiv.org/abs/2611.14574) (Cao and Song, 2026) | States the rule as a bound in the energy norm. In a pre-registered test, its start saved no CG iterations at 10⁻⁶ | Other kinds of start, and total time | Warm-start sections |
| [Pretrain Finite Element Method](https://arxiv.org/abs/2601.03086) (Wang et al., 2026) | The two papers above build on its convergence argument | To be judged after reading | Not yet. Second-hand |
| [Neural Krylov Iteration](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e88870ec82f2469b0ddf32c817920c68-Abstract.html) (NeurIPS 2024) | Predicts a subspace and uses it throughout GMRES. In its main tests it was 1.3 to 5.5 times as fast as GMRES, and most of the gain survived at a tolerance of 10⁻¹² | A learned start used once, and the same information used throughout | Key sections |

**Classical results that limit our claims**

| Work | What it establishes | Read |
|:--|:--|:--|
| Deflated and augmented CG ([framework](https://arxiv.org/abs/1206.1506), [survey](https://arxiv.org/abs/1303.5692), [2024 study](https://arxiv.org/abs/2410.02204)) | Removing slowly converging components from the starting residual speeds up CG. Approximate components do this imperfectly | Key sections |
| [CG with spectral initialisation](https://arxiv.org/abs/2602.09696) (2026) | Makes the same argument for 3D Poisson, with a quantum computer supplying the start | Key sections |
| [Locality limits of CG](https://arxiv.org/abs/2601.10322) (2026) | CG itself moves information one graph edge per iteration | Key sections |
| [Message-passing networks and triangular factors](https://openreview.net/forum?id=YIr9SzD3C9) (TMLR 2026) | Locality stops graph networks learning some preconditioners | Key sections |
| [Initial guesses for sequences](https://arxiv.org/abs/2009.10863) (SISC 2021) | Projection and extrapolation were 1.35 to 1.87 times as fast as starting from the previous solution. With a tolerance set relative to b, that fell to 1.04 to 1.47 | Key sections |
| [Projection onto earlier solutions](https://doi.org/10.1016/S0045-7825(98)00012-7) (Fischer, 1998) | The standard way to reuse earlier solutions when the matrix is fixed. Cited in the earlier manuscript | Not yet |
| [The tortoise and the hare restart GMRES](https://personal.math.vt.edu/embree/39961.pdf) (2003) | Whether restarted GMRES converges can depend very sensitively on the starting residual, shown on 3 × 3 examples. It asks how common this is in practice | Full |

**Context:** a [survey](https://arxiv.org/abs/2610.07211) (2026), [weak baselines and reporting biases](https://www.osti.gov/pages/biblio/2475825) (2024), and [whether trunk-basis preconditioners need training](https://arxiv.org/abs/2611.27582) (2026).

### What still looks new

- **The gap is recognised.** The survey says it remains unclear whether a learned start necessarily saves iterations or time, and that a systematic comparison with classical sequence methods deserves study.
- **Limits of local starting guesses.** We found locality results for CG and for learned preconditioners, but none for starting guesses. The *k*-sweep limit is too simple to carry this claim alone. The result for the best local guess has to.
- **Predicting wins in advance.** We found break-even counts for training cost and a speedup formula that needs measured iteration counts, but no rule tested on unseen settings.
- **The digits rule is not new.** We found it only after Phase 1. What remains open is when it holds. In the table of Sun et al. it predicts a 42% saving for plain CG at 10⁻⁴, where they measured 4%.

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
| A stored factorisation wins every repeated-solve setting | Likely at small 2D sizes. Report the size where it stops winning, and make no claim for networks below it |
| Earlier work covers more of the argument than we found | This has already happened twice, for the error argument and the digits rule. The weight has moved to the local limit, the break-even rule and the benchmark. Repeat the search before Phase 3 |
| Networks win clearly | Report it. The map explains where and why |
| The error measure works only on simple grids | Limit the claim to those problems and report the failure |
| Classical implementations are poorly tuned | Use established libraries, equal tuning budgets and an expert check |
| Scope grows too large | Fall back to the smallest publishable version |
