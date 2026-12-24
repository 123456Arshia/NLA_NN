# Limits on what a starting guess can save

These results support hypotheses H1, H2 and H4 in the [research plan](research_plan.md). [`tests/test_phase1_tools.py`](../tests/test_phase1_tools.py) checks each one numerically. The arguments are short and some are probably known, so search for them before claiming novelty.

## Setting

We solve *Ax = b* with a preconditioner *M*. A Krylov method started from *x₀* has residual *r₀ = b − Ax₀* and produces iterates

> *xₘ ∈ x₀ + Kₘ(M⁻¹r₀)*, where *Kₘ(v)* = span{*v*, *(M⁻¹A)v*, …, *(M⁻¹A)ᵐ⁻¹v*}.

This covers CG, MINRES and GMRES with or without restarts.

## 1. Cheap sweeps save at most one iteration each

**Proposition 1.** Let *x₀ = q(M⁻¹A)M⁻¹b* for a polynomial *q* of degree at most *k* − 1, whose coefficients may depend on *b*. Consider CG in the energy norm of the error, or GMRES without restarts in the residual norm it minimises. Then, in exact arithmetic, *m* iterations from *x₀* are no more accurate than *m + k* iterations from zero.

*Proof.* The start lies in *K_k(M⁻¹b)*, so *M⁻¹r₀* lies in *K_{k+1}(M⁻¹b)*. Every iterate from *x₀* therefore lies in *K_{k+m}(M⁻¹b)*. After *k + m* iterations from zero, the method has minimised the same norm over that whole space. ∎

With *M* the diagonal of *A*, this covers the Jacobi start (*k* = 1), *k* damped or undamped Jacobi sweeps, and the result of *k* earlier CG iterations.

**Limits of the statement.** It does not cover restarted GMRES. CG is usually stopped by its residual norm, which it does not minimise, so counts can differ slightly from the bound.

## 2. A local start saves at most one iteration per hop on some loads

Connect unknowns *i* and *j* when *Aᵢⱼ* or *Aⱼᵢ* is nonzero, and count hops along these connections. Let *Nⱼ(B)* be the unknowns within *j* hops of a set *B*.

A start is **k-local** if *x₀* is zero at every unknown that has no nonzero entry of *b* within *k* hops. It may be nonlinear, trained in any way, and use global numbers such as ‖*b*‖.

For a load *b* that is nonzero only on *B*, define the smallest residual reachable with support *Nⱼ(B)*, and the reach that a tolerance *τ* requires:

> *ρⱼ* = min { ‖*b − Ay*‖ / ‖*b*‖ : *y* = 0 outside *Nⱼ(B)* },  *J* = the smallest *j* with *ρⱼ ≤ τ*.

**Theorem 2.** Let *M* be diagonal. From any *k*-local start, a Krylov method needs at least *J − k* iterations to reach a true relative residual of *τ*. From a zero start it needs at least *J* + 1.

*Proof.* The start is zero outside *N_k(B)*, so *r₀* is zero outside *N_{k+1}(B)*. Each multiplication by *M⁻¹A* spreads a vector by at most one hop. Hence *xₘ* is zero outside *N_{k+m}(B)* and its relative residual is at least *ρ_{k+m}*. Reaching *τ* requires *k + m ≥ J*. From zero, *r₀ = b* is confined to *B*, so *xₘ* is confined to *N_{m−1}(B)*. ∎

The method's scalar coefficients never matter, because the argument only tracks where vectors are nonzero. [`eval/local_limits.py`](../eval/local_limits.py) computes *J* exactly for a given load by sparse least squares.

**Corollary 3.** On an *N × N* Poisson grid, put a sine wave on the unknowns next to one edge. For small enough *τ*, CG from zero takes exactly *N* iterations in exact arithmetic, and any *k*-local start still needs at least *N* − 1 − *k*. It saves at most *k* + 1.

*Proof.* The load keeps its sine shape along the edge under *A*, so its Krylov space has at most *N* dimensions and CG ends within *N* iterations. Choose *τ < ρ_{N−2}*. Then *J = N* − 1 and Theorem 2 gives both lower bounds. ∎

**What the theorem does not say**

- It concerns particular loads. Savings on typical loads are measured in [Phase 1](phase1.md).
- It does not cover preconditioners that act globally, such as symmetric Gauss–Seidel or multigrid.
- A network with bias terms may output nonzero values where the load is zero, so it may not be *k*-local. The recurrent graph network here does so. Subtracting its output for *b* = 0, or removing the biases, restores the property. Any start should return zero for a zero load anyway.
- If all loads come from a small family, a local patch might reveal the whole load. A trained network could then use information this argument treats as unavailable.

Related work: [Rüde (2026)](https://arxiv.org/abs/2601.10322) discusses the same locality limit for CG itself. The extension to arbitrary trained starts is what we would add.

## 3. What this means for message passing

One step of the recurrent graph network reads neighbours' residuals, which already depend on their neighbours. Its output after *T* steps therefore sees at most 2*T* − 1 hops: 7 for four steps and 23 for twelve.

By Corollary 3 it saves at most 2*T* iterations on that load. So **a message-passing step must cost less than two solver iterations to pay for itself there.** Reusing graphs, batching or moving to a GPU helps only through that ratio.

## 4. Digits gained

**Proposition 4.** If a start removes the same share of the error everywhere, *x₀ = (1 − s)x*, then CG from *x₀* reaches tolerance *τ* exactly when CG from zero reaches *τ/s*.

*Proof.* The starting residual is *s·b*. CG's iterates scale with its starting residual, so the two residual histories differ by the factor *s*. ∎

If the residual falls at a steady rate, the saved share of iterations is

> **digits gained ÷ digits required** = log *s* / log *τ*.

A start with 1% error saves about a quarter of the work at *τ* = 10⁻⁸. This is a rule of thumb for other starts, not a theorem. Phase 1 tests when it holds.

**This rule is already published.** [Sun et al. (2026)](https://arxiv.org/abs/2607.17318) state it for the relative residual, and add solver setup cost. [Cao and Song (2026)](https://arxiv.org/abs/2611.14574) state it as a bound in the energy norm. Both build on [Wang et al. (2026)](https://arxiv.org/abs/2601.03086). Cite them, and claim only the tests of when it holds.
