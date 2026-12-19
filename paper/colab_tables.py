"""Create the optional single-system replication pages from complete trial logs."""
import csv
import json
import re
from collections import defaultdict
from statistics import median


def clean(value):
    # Only insert plain, printable host labels. Treat output directories as data.
    return re.sub(r"[^A-Za-z0-9()+., /@:-]", " ", str(value)).strip()


def header(path, profile):
    from eval.colab_study import verify_legacy_run
    result = verify_legacy_run(path)
    if result["profile"] != profile:
        raise ValueError(f"Expected {profile}, got {result['profile']}")
    cfg = json.loads((path / "settings.json").read_text())
    env = cfg["environment"]
    host = clean(env["cpu"] or env["machine"])
    gpu = clean(env["gpu"]) if env.get("gpu") else None
    versions = ", ".join(f"{name} {clean(env[key])}" for name, key in
                         [("Python", "python"), ("NumPy", "numpy"), ("SciPy", "scipy"), ("PyTorch", "torch")])
    tag = "CPU" if env["model_device"] == "cpu" else f"GPU-assisted ({gpu or 'CUDA'})"
    proof = result["sha256"]["trials.csv"][:16]
    unit = "diagnostic solves" if result["mode"] == "probe" else "timed trials"
    note = (rf"{result['rows']:,} {unit} on {host}, {tag} inference. "
            rf"{versions}. Trial SHA-256 prefix \texttt{{{proof}}}.")
    with (path / "trials.csv").open(newline="", encoding="utf8") as fh:
        trials = list(csv.DictReader(fh))
    return note, trials


def table(columns, headings, body, caption):
    return "\n".join([
        r"\begin{center}\small",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + columns + r"@{}}",
        r"\toprule", headings + r"\\", r"\midrule",
        *(r" & ".join(map(str, row)) + r"\\" for row in body),
        r"\bottomrule", r"\end{tabular*}",
        r"\studytable{" + caption + "}", r"\end{center}", "",
    ])


def timing(path, profile, abstract=None):
    note, trials = header(path, profile)
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for t in trials:
        grouped[t["rhs_type"], int(t["horizon"])][t["case"], t["rhs_index"]][t["method"]].append(t)
    rows, mixed = [], 0
    for (kind, horizon), systems in sorted(grouped.items()):
        accepted = solves = baseline = 0
        ratios, deltas = [], []
        for methods in systems.values():
            net, jac = methods["rgs_guarded"], methods["jacobi_warm"]
            accepted += any(t["used_rgs"] == "True" for t in net)
            mixed += len({t["used_rgs"] for t in net}) > 1
            verified_n = all(t["converged"] == "True" for t in net)
            verified_j = all(t["converged"] == "True" for t in jac)
            solves += verified_n
            baseline += verified_j
            if verified_n and verified_j:
                ratios.append(median(float(t["total_ms"]) for t in net) / median(float(t["total_ms"]) for t in jac))
                deltas.append(median(int(t["iterations"]) for t in net) - median(int(t["iterations"]) for t in jac))
        n = len(systems)
        rows.append([clean(kind).capitalize(), horizon, f"{accepted}/{n}", f"{solves}/{n}", f"{baseline}/{n}",
                     len(ratios), sum(t < 0 for t in deltas), sum(t < 1 for t in ratios),
                     f"{median(ratios):.2f}" if ratios else "---"])
    if abstract is not None and all(row[-1] != "---" for row in rows):
        abstract.append(rf"A Colab replication gave ratios of \({rows[0][-1]}\times\) "
                        rf"and \({rows[1][-1]}\times\) on the same inputs.")
    decisions = ("Guard decisions agreed across all repeats." if not mixed else
                 f"Guard decisions differed across repeats for {mixed} system--horizon pairs.")
    legend = ("RGS (N) versus the Jacobi warm start (J). Accepted counts any accepted repeat. "
              "A system must converge in all five repeats to count as solved. Fewer iterations and faster "
              "times count only joint successes. The final column gives the median paired time ratio. " + decisions)
    text = note + "\n" + table("lrrrrrrrr", r"Solution & Steps & Accepted & N & J & Joint & Fewer & Faster & Ratio",
                               rows, legend)
    if profile == "replicate" and [r[2:8] for r in rows] == [
            ["1/33", "30/33", "30/33", 30, 1, 0], ["5/33", "30/33", "30/33", 30, 2, 0]]:
        text += ("The counts of accepted guesses, successful solves and systems with fewer iterations "
                 "match the original archive. "
                 "No jointly solved system was faster with the neural start at either horizon. "
                 "Repeating these inputs on another host tests reproducibility on this sample.")
    return text


def probe(path, profile, abstract):
    note, trials = header(path, profile)
    maps = defaultdict(dict)
    for row in trials:
        if (row["case"], row["rhs_type"], row["horizon"]) == ("Bai/cdde2", "gaussian", "12"):
            maps[int(row["rhs_index"]), int(row["restart"])][row["method"]] = row
    records = []
    groups = defaultdict(list)
    count_n = count_c = 0

    def it(t):
        return int(t["iterations"]) if t["converged"] == "True" else None

    def change(a, b):
        return f"{a-b:+d}" if a is not None and b is not None else "---"

    for (i, m), methods in sorted(maps.items()):
        n = methods["rgs_raw"]
        j = methods["jacobi_warm"]
        c = methods["oracle_matched"]
        k_n, k_j, k_c = it(n), it(j), it(c)
        if abs(float(n["initial_residual"]) - float(c["initial_residual"])) > 1e-10:
            raise ValueError("Unexpectedly poor match between initial residuals")
        if k_n is not None and k_c is not None:
            groups[m].append(k_n - k_c)
        if m != 50:
            continue
        count_n += k_n is not None
        count_c += k_c is not None
        ratio = float(n["initial_residual"])/float(j["initial_residual"])
        cosine = f"{float(n['residual_cosine']):.3f}" if n["residual_cosine"] else "---"
        records.append([i, f"{ratio:.3f}", cosine,
                        *[k if k is not None else "---" for k in (k_j, it(methods["jacobi_minres"]), k_c, k_n)],
                        change(k_n, k_j), change(k_n, k_c)])
    caption = (r"\mat{Bai/cdde2} at 12 steps and GMRES restart 50. "
               r"Cosine compares the neural and Jacobi residual vectors. "
               r"Counts refer to Jacobi (J), line search (S), matched control (C) and forced prediction (N). "
               r"A dash indicates a failed solve or an undefined pair.")
    text = table("rrrrrrrrr",
                 r"RHS & \(\rho_N/\rho_J\) & Cosine & \(k_J\) & \(k_S\) & \(k_C\) & \(k_N\) & \(k_N-k_J\) & \(k_N-k_C\)",
                 records, caption)
    primary = groups[50]
    delta = f"{median(primary):+g}" if primary else "undefined"
    n = len(records)
    if len(primary) == n and min(primary) > 0:
        findings = (rf"Both starts converged on all {n} systems. The neural prediction required more "
                    rf"iterations in every pair. The median difference was \({delta}\) iterations.")
    else:
        findings = (rf"The raw and matched starts solved {count_n}/{n} and {count_c}/{n} systems. "
                    rf"Among {len(primary)} joint successes, the median raw-minus-matched change was "
                    rf"{delta} iterations. The neural start required more steps on {sum(x>0 for x in primary)} "
                    rf"pairs, fewer on {sum(x<0 for x in primary)} and the same number on {primary.count(0)}.")
    if profile == "explain":
        if primary:
            abstract.append(
                rf"On {len(primary)} original \mat{{Bai/cdde2}} systems, the median iteration difference "
                rf"between the twelve-step prediction and a norm-matched Jacobi control was \({delta}\).")
        test = maps[0, 50]
        net, jac = test["rgs_raw"], test["jacobi_warm"]
        if (it(jac) is not None and it(net) is not None and
                float(net["initial_residual"]) > .85 * float(jac["initial_residual"])):
            findings += (rf" For RHS 0, which failed the guard, the forced solve used {it(net)} "
                         rf"iterations compared with {it(jac)} from Jacobi. This comparison gives "
                         "no timing measurement for the rejected proposal.")
        if len(primary) == n and min(primary) > 0:
            findings += ("\n\n" + r"The gap persists when both starts have the same residual norm. "
                         r"The direction of the residual therefore matters for these three solves. "
                         r"This comparison does not establish a spectral explanation or a typical "
                         r"effect size on new right-hand sides.")
    if profile == "directions":
        if primary:
            contrast = (rf"On {len(primary)} fresh Gaussian solutions for \mat{{Bai/cdde2}}, "
                        rf"the twelve-step prediction differed from the norm-matched control by a "
                        rf"median of \({delta}\) iterations at restart 50")
            if len(primary) == len(groups[100]) == 12:
                contrast += rf" and \({median(groups[100]):+g}\) at restart 100"
            abstract.append(contrast + ".")
        contrasts = []
        for restart in (20, 50, 100):
            v = groups[restart]
            contrasts.append([restart, len(v), sum(x<0 for x in v), v.count(0), sum(x>0 for x in v),
                              f"{median(v):+g}" if v else "---"])
        findings += "\n" + table("rrrrrr", "Restart & Paired & Fewer & Equal & More & Median change",
                                 contrasts, r"Raw versus matched starts for the same 12 Gaussian solutions. "
                                 r"The three rows reuse the same predictions. Only restart 50 is primary.")
        if len(primary) == 12 and len(groups[100]) == 12:
            starts = [maps[i, 50] for i in range(12)]
            observed = [float(m["rgs_raw"]["initial_residual"]) /
                        float(m["jacobi_warm"]["initial_residual"]) for m in starts]
            findings += ("\n\n" + r"\sgn{Effect of restart length.} "
                         rf"The median neural-to-Jacobi residual ratio was {median(observed):.3f}. "
                         rf"The guard would accept {sum(x <= .85 for x in observed)} of 12 predictions "
                         r"using full precision. Restarting every 100 iterations gave a median "
                         rf"raw-minus-matched difference of \({median(groups[100]):+g}\), compared with "
                         rf"\({delta}\) at restart 50. The size of the penalty depends on the "
                         r"restart choice. These counts alone cannot establish a wall-time benefit.")
        findings += extension(trials)
    return note + "\n" + text + findings


def extension(trials):
    """Summarize secondary matched comparisons and replay the fixed guard."""
    from eval.probe_summary import summarize_probes
    from eval.colab_study import BAI
    rows = []
    for t in trials:
        if int(t["restart"]) != 50:
            continue
        rows.append(dict(t, iterations=int(t["iterations"]), converged=t["converged"] == "True",
                         initial_residual=float(t["initial_residual"]),
                         preconditioned_initial_residual=float(t["preconditioned_initial_residual"])))
    _, curves = summarize_probes(rows)
    controls = {(r["case"], r["rhs_type"], int(r["horizon"])): r for r in curves if r["threshold"] == .85}

    def delta(value):
        return rf"\({value:+g}\)" if value is not None else "---"

    directions = []
    for op in BAI:
        for kind in ("gaussian", "sparse"):
            seq = [controls[op, kind, h] for h in (4, 8, 12)]
            arm = seq[-1]
            directions.append([op, kind.capitalize(),
                               *[delta(r["raw_oracle_median_iteration_delta"]) for r in seq],
                               arm["raw_converged"], arm["oracle_converged"],
                               arm["raw_oracle_jointly_converged"], arm["raw_oracle_more_iterations"]])
    matched = table(
        "llrrrrrrr", r"Matrix & Solution & \(\Delta_4\) & \(\Delta_8\) & \(\Delta_{12}\) & N & C & Joint & More",
        directions, r"Median iteration difference \(\Delta_h=k_N-k_C\) on joint successes at each "
        r"horizon \(h\), restart 50. Counts for horizon 12 give raw and matched successes out of 12, "
        r"joint successes and cases where the raw prediction required more iterations. "
        r"A dash indicates no joint successes.")
    replay = []
    for kind in ("gaussian", "sparse"):
        for h in (4, 8, 12):
            def total(key):
                return sum(controls[op, kind, h][key] for op in BAI)
            replay.append([kind.capitalize(), h, *[total(k) for k in
                          ("accepted", "convergence_gains", "convergence_losses", "fewer_iterations",
                           "more_iterations", "missed_benefit", "avoided_harm")]])
    guard = table("lrrrrrrrr", "Solution & Steps & Accepted & Gains & Losses & Fewer & More & Missed & Avoided",
                  replay, r"Guard replay across six matrices and 72 systems per row. Gains and losses "
                  r"count convergence changes from Jacobi. Fewer and more count iteration changes "
                  r"on joint successes. The last two columns count rejected predictions that would "
                  r"have saved or added iterations on raw--Jacobi joint successes.")
    return "\n\n".join([
        r"\newpage", r"\section{How the directional comparison varies across operators}",
        r"The remaining contrasts use the same Gaussian coordinates and masks across six related "
        r"operators. They describe sensitivity to the matrix and sparsity of the solution. "
        r"The six rows per solution class do not give six independent replications.",
        matched,
        (r"Neither the raw nor the matched start converged on \mat{Bai/cdde5} at twelve steps "
         r"and restart 50. The iteration contrasts omit these 24 systems. Counting them as ties "
         r"would conceal a shared convergence failure."
         if all(controls["Bai/cdde5", kind, 12]["raw_converged"] ==
                controls["Bai/cdde5", kind, 12]["oracle_converged"] == 0
                for kind in ("gaussian", "sparse")) else ""),
        r"\subsection{Replaying the original guard}",
        r"Because each forced solve is available, applying Eq.~\eqref{eq:guard} to each residual "
        r"pair determines which solve would have run. This replay measures decisions and solver "
        r"iterations without estimating elapsed time. The experiment uses the original threshold "
        r"throughout and leaves alternative thresholds for exploratory analysis.", guard])


def followup(tmp, args):
    lines, abstract = [], []
    if args.replicate or args.explain:
        lines += [r"\newpage", r"\section{Follow-up on the archived systems}",
                  r"We repeated the original manufactured inputs on Google Colab. "
                  r"Absolute timings remain specific to each runtime. We do not pool them with the original CPU archive."]
    if args.replicate:
        lines += [r"\subsection{Replication of the two horizons}", timing(args.replicate, "replicate", abstract)]
    if args.explain:
        lines += [r"\subsection{What the guard left unobserved}",
                  r"The untimed diagnostic uses two operators, three right-hand sides each and three restart lengths. "
                  r"It adds an eight-step inference setting with the same weights. The fourth start is \(\alpha x_J\), with "
                  r"\(\alpha=(Ax_J)^\top b/\norm{Ax_J}^2\) minimizing the residual on this line. "
                  r"We focus on the matrix where two accepted proposals added iterations.",
                  probe(args.explain, "explain", abstract)]
    if args.directions:
        lines += [r"\newpage", r"\section{New right-hand sides and residual direction}",
                  r"The six \mat{Bai/cdde} matrices each receive 12 fresh Gaussian solutions and "
                  r"12 sparse solutions, formed by retaining 48 of the 961 Gaussian coordinates. "
                  r"Seed 20261219 controls the shared draws and masks. At each horizon (4, 8, 12) "
                  r"the same prediction enters GMRES at restarts 20, 50 and 100.",
                  r"The primary comparison uses the 12 fresh Gaussian solutions on \mat{Bai/cdde2}. "
                  r"With the initial residual norm matched, positive iteration differences indicate "
                  r"more work from the neural direction. This isolates a direction contrast without "
                  r"identifying any particular spectral cause.",
                  probe(args.directions, "directions", abstract)]
    if args.timing:
        lines += [r"\newpage", r"\section{Total time on the extended Bai series}",
                  r"The guard threshold remains 0.85 and GMRES restarts after 50 inner iterations. "
                  r"Each solution class uses 12 draws on each of six related operators. "
                  r"Each device has its own matched control timings. Cost includes any device transfers."]
        for path in args.timing:
            lines.append(timing(path, "timing"))
    if lines:
        (tmp / "followup.tex").write_text("\n\n".join(lines) + "\n", encoding="utf8")
    if abstract:
        (tmp / "followup-abstract.tex").write_text(" ".join(abstract) + "\n", encoding="utf8")
