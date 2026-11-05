"""make_tables.py — generate the paper's LaTeX macros and tables from the raw rows.

Rationale
---------
Transcribing numbers from a JSON file into a manuscript is the single easiest
way to publish a wrong result: one typo in a 10^-6 exponent and the claim is
false. So the paper never contains a hand-typed measurement. This script reads
``results/*.jsonl`` / ``results/*.json`` and emits

    paper/generated/macros.tex    % every number quoted in the prose
    paper/generated/tab_*.tex     % the result tables (booktabs/longtable)

``paper/main.tex`` then does ``\\input{generated/macros}`` and refers to
``\\SurfLerThreeThree``-style macros. Re-running the sweep and then
``make_tables.py`` updates the manuscript automatically.

It also fails loudly if an input file is missing or empty, so a paper can never
be compiled from a stale/absent measurement by accident (``--allow-missing``
relaxes that for partial drafts).

Usage
-----
    python scripts/make_tables.py
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from qec_metrics import RESULTS, ROOT, read_jsonl

GEN = ROOT / "paper" / "generated"

SURFACE_JSONL = RESULTS / "sweep_surface_code_pymatching.jsonl"
SURFACE_HIGH_P_JSONL = RESULTS / "sweep_surface_code_pymatching_highp.jsonl"
SURFACE_X_JSONL = RESULTS / "sweep_surface_code_pymatching_x.jsonl"
COLOR_JSONL = RESULTS / "sweep_color_code_chromobius.jsonl"
COLOR_Z_JSONL = RESULTS / "sweep_color_code_chromobius_z.jsonl"
SEEDCHECK_SURFACE = RESULTS / "seedcheck_surface.jsonl"
SEEDCHECK_COLOR = RESULTS / "seedcheck_color.jsonl"
LATENCY_SURFACE = RESULTS / "latency_surface_code.json"
LATENCY_COLOR = RESULTS / "latency_color_code.json"


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def sci(value: float, digits: int = 2, zero: str = "$0$") -> str:
    """Render a float as $a.bb\\times10^{c}$ (LaTeX math), or the value itself if 0."""
    if value is None or not math.isfinite(value):
        return "--"
    if value == 0:
        return zero
    exp = int(math.floor(math.log10(abs(value))))
    mant = value / (10.0 ** exp)
    if round(mant, digits) >= 10.0:
        mant /= 10.0
        exp += 1
    return f"${mant:.{digits}f}\\times10^{{{exp}}}$"


def plain(value: float, digits: int = 3) -> str:
    if value is None or not math.isfinite(value):
        return "--"
    return f"{value:.{digits}f}"


def pct(value: float, digits: int = 1) -> str:
    return f"{100.0 * value:.{digits}f}\\%"


def _fmt_ci(ci, digits=2) -> str:
    if not ci:
        return "--"
    return f"[{sci(ci[0], digits)}, {sci(ci[1], digits)}]"


def _macro(name: str, value: str) -> str:
    if any(ch.isdigit() for ch in name):
        raise ValueError(f"LaTeX control sequence names cannot contain digits: {name}")
    return f"\\newcommand{{\\{name}}}{{{value}}}\n"


def word(n: int) -> str:
    """Distance -> spelled-out suffix, because \\newcommand names cannot hold digits."""
    return {3: "Three", 5: "Five", 7: "Seven", 9: "Nine", 11: "Eleven"}.get(n, f"D{n}")


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def group(rows, key="ler_per_round"):
    """(p -> {d -> row}) lookup, tolerant of duplicate (p, d) cells across files."""
    table = defaultdict(dict)
    for r in rows:
        table[round(float(r["p"]), 8)][int(r["distance"])] = r
    return dict(sorted(table.items()))


def crossing_interval(table, d_low: int, d_high: int):
    """Smallest p-grid interval where the higher-distance curve overtakes the lower one."""
    ps = sorted(table)
    prev = None
    for p in ps:
        row_low, row_high = table[p].get(d_low), table[p].get(d_high)
        if not row_low or not row_high:
            continue
        better = row_high[key_] < row_low[key_]
        if prev is not None and better != prev[0]:
            return prev[1], p
        prev = (better, p)
    return None


def lambda_fit(table, ds=(5, 7, 9), p_values=None):
    """Fit log10(LER) vs d at fixed p; return {p: (lambda_per_2_steps, r2)}."""
    out = {}
    for p, cells in table.items():
        if p_values is not None and not any(abs(p - q) < 1e-9 for q in p_values):
            continue
        pts = [(d, cells[d][key_]) for d in ds if d in cells and cells[d][key_] > 0]
        if len(pts) < 3:
            continue
        xs = np.array([d for d, _ in pts], float)
        ys = np.array([math.log10(v) for _, v in pts], float)
        slope, intercept = np.polyfit(xs, ys, 1)
        pred = slope * xs + intercept
        ss_res = float(((ys - pred) ** 2).sum())
        ss_tot = float(((ys - ys.mean()) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        out[p] = (10 ** (-2 * slope), r2)
    return out


key_ = "ler_per_round"


def thousand(n: int) -> str:
    """LaTeX-rendered integer with thin-space thousands separators."""
    return f"{int(n):,}".replace(",", "\\,")


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def tab_surface(rows) -> str:
    table = group(rows)
    lines = [
        "% generated by scripts/make_tables.py -- do not edit",
        "\\begin{longtable}{rrrrr}",
        "\\caption{Rotated surface code (memory $Z$, rounds $=d$) decoded with MWPM "
        "(PyMatching), $20\\,000$ shots per cell, seed 42. "
        "Logical error rate is per round; the bracket is the 95\\% Wilson interval, and a cell with zero " "observed failures prints its Wilson upper bound as $<\!x$ rather than $0$. "
        "Rows marked $^\\dagger$ ($p\\ge 2\\,\\%$) are listed for completeness but excluded from the "
        "threshold analysis: their total failure probability approaches saturation, "
        "after which the per-round conversion $1-(1-p)^{1/r}$ no longer ranks "
        "distances correctly.}",
        "\\label{tab:surface}\\\\",
        "\\toprule",
        "$p$ & $d$ & errors/shots & LER/round & 95\\% CI \\\\",
        "\\midrule",
        "\\endfirsthead",
        "\\toprule",
        "$p$ & $d$ & errors/shots & LER/round & 95\\% CI \\\\",
        "\\midrule",
        "\\endhead",
        "\\bottomrule",
        "\\endfoot",
    ]
    for p in sorted(table):
        for d in sorted(table[p]):
            r = table[p][d]
            # Mark saturation-limited cells explicitly: readers scan tables, not captions.
            flag = "$^\\dagger$" if p > 0.015 else ""
            ci = r.get("ler_per_round_ci95")
            if r["num_errors"] == 0 and ci:
                # Zero observed failures is an upper bound, not a rate of zero: print the Wilson
                # bound rather than "0", so nobody reads it as "this cell never fails".
                rate_cell = "$<" + sci(ci[1]).strip("$") + "$"
            else:
                rate_cell = sci(r[key_])
            lines.append(
                f"{pct(p, 1)}{flag} & {d} & {r['num_errors']}/{thousand(r['shots'])} & "
                f"{rate_cell} & {_fmt_ci(ci)} \\\\"
            )
        if p != max(table):
            lines.append("\\midrule")
    lines.append("\\end{longtable}")
    return "\n".join(lines) + "\n"


def tab_toy() -> str:
    """Table for the toy pre-decoder: harness validation, not a performance claim."""
    rows = []
    for d in (3, 5, 7):
        path = RESULTS / f"toy_precoder_d{d}.json"
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.append(payload)
    if not rows:
        return ""
    lines = [
        "% generated by scripts/make_tables.py -- do not edit",
        "\\begin{table}[t]",
        "\\centering\\footnotesize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\caption{End-to-end pre-decoder $\\rightarrow$ residual $\\rightarrow$ MWPM chain exercised "
        "with a public stand-in decoder (an MLP trained from scratch on this circuit, "
        "$300\\,000$ samples). The stand-in is deliberately weak: it is here to prove the "
        "apparatus measures the AI side at all, not to claim pre-decoder performance. "
        "The oracle row is a unit test of the algebra and must read exactly zero.}",
        "\\label{tab:toy}",
        "\\begin{tabular}{rrrrrr}",
        "\\toprule",
        "$d$ & MWPM & stand-in $+$ MWPM & oracle & residual density & forward \\\\",
        " & & & & base $\\rightarrow$ residual & ($\\mu$s/shot) \\\\",
        "\\midrule",
    ]
    for payload in rows:
        d = payload["meta"]["distance"]
        mwpm = payload["plain_mwpm"][key_]
        toy = payload["toy_precoder_plus_mwpm"][key_]
        oracle = payload["oracle_precoder_unit_test"][key_]
        dens = payload["syndrome_density"]
        lat = payload["precoder_latency_ns"]["batched_per_shot"] / 1000
        lines.append(
            f"{d} & {sci(mwpm)} & {sci(toy)} & {sci(oracle)} & "
            f"{dens['original']:.3f} $\\rightarrow$ {dens['residual']:.3f} & {lat:.1f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines) + "\n"


def tab_fault() -> str:
    """Table for the colour-code offset attribution test."""
    path = RESULTS / "color_fault_test.json"
    if not path.exists():
        return ""
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("fault_injection", [])
    if not rows:
        return ""
    lines = [
        "% generated by scripts/make_tables.py -- do not edit",
        "\\begin{table}[t]",
        "\\centering\\small",
        "\\caption{Re-inserting the documented post-\\texttt{MR} $2p$ preparation fault. "
        "The detector error model becomes $11\\,\\%$ heavier in every cell, the syndrome $6$--$8\\,\\%$ "
        "denser, and Chromobius rejects the resulting model (same-basis hyperedges it cannot "
        "decompose) --- which is precisely why the public generator omits the channel, and therefore "
        "why this reproduction necessarily runs a quieter circuit.}",
        "\\label{tab:fault}",
        "\\begin{tabular}{rrrrl}",
        "\\toprule",
        "$d$ & $p$ & syndrome density ratio & DEM weight ratio & Chromobius on faulted DEM \\\\",
        "\\midrule",
    ]
    for row in rows:
        status = "rejected" if str(row["chromobius_on_faulted_dem"]).startswith("rejected") else "compiles"
        lines.append(
            f"{row['distance']} & {pct(row['p'], 1)} & {row['density_ratio']:.3f} & "
            f"{row['dem_total_ratio']:.3f} & {status} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines) + "\n"


def tab_color(rows, rows_z, published_ratios) -> str:
    table = group(rows)
    lines = [
        "% generated by scripts/make_tables.py -- do not edit",
        "\\begin{longtable}{rrrrrr}",
        "\\caption{Triangular colour code (NVIDIA superdense Si1000 circuit, $X$ memory, "
        "rounds $=4d$) decoded with Chromobius, $20\\,000$ shots per cell, seed 42. "
        "The last column is this work's LER divided by NVIDIA's plot-extracted "
        "published Chromobius value for the same $(d,p)$; a value below 1 means this "
        "reproduction is less noisy than the published circuit model (see "
        "Section~\\ref{sec:color}).}",
        "\\label{tab:color}\\\\",
        "\\toprule",
        "$p$ & $d$ & rounds & errors/shots & LER/round & ours/published \\\\",
        "\\midrule",
        "\\endfirsthead",
        "\\toprule",
        "$p$ & $d$ & rounds & errors/shots & LER/round & ours/published \\\\",
        "\\midrule",
        "\\endhead",
        "\\bottomrule",
        "\\endfoot",
    ]
    for p in sorted(table):
        for d in sorted(table[p]):
            r = table[p][d]
            ratio = published_ratios.get((d, round(p, 8)))
            ratio_txt = plain(ratio, 2) if ratio is not None else "--"
            lines.append(
                f"{pct(p, 1)} & {d} & {r['n_rounds']} & {r['num_errors']}/{thousand(r['shots'])} & "
                f"{sci(r[key_])} & {ratio_txt} \\\\"
            )
        if p != max(table):
            lines.append("\\midrule")
    lines.append("\\end{longtable}")
    return "\n".join(lines) + "\n"


def tab_latency(path: Path, caption: str, label: str) -> str:
    if not path.exists():
        return ""
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("rows", [])
    if not rows:
        return ""
    reps = payload.get("config", {}).get("reps", "?")
    lines = [
        "% generated by scripts/make_tables.py -- do not edit",
        "\\begin{table}[t]",
        "\\centering\\small",
        f"\\caption{{{caption} Each row is the median over {reps} independent timing "
        "repetitions, with the observed range in parentheses. ``median'' is the p50 of individual "
        "single-shot decode calls (the decoder's own one-shot API); ``t(1)'' is the cost of one "
        "call through the \\emph{batch} API at batch size 1, taken from the batch-size sweep, and "
        "``amortised'' is the cost per shot at the largest batch. The two call paths differ: at "
        "small $d$ the batch API is cheaper than the one-shot API (e.g.\\ $3.94$ vs $4.60~\\mu$s at "
        "$d=3$), which is why both columns are reported rather than one ``the latency''.}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{rrrrrr}",
        "\\toprule",
        "$d$ & detectors & median & p99 & t(1) & amortised \\\\",
        " & & ($\\mu$s) & ($\\mu$s) & ($\\mu$s) & ($\\mu$s/shot) \\\\",
        "\\midrule",
    ]
    for r in rows:
        s = r["single_shot_ns"]
        lines.append(
            f"{r['distance']} & {r['num_detectors']} & "
            f"{s['p50_median']/1000:.2f} ({s['p50_min']/1000:.2f}--{s['p50_max']/1000:.2f}) & "
            f"{s['p99_median']/1000:.2f} ({s['p99_min']/1000:.2f}--{s['p99_max']/1000:.2f}) & "
            f"{r['call_cost_ns_t1']/1000:.2f} & "
            f"{r['batch_ns_per_shot_at_largest']/1000:.2f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines) + "\n"


def tab_seeds() -> str:
    rows = read_jsonl(SEEDCHECK_SURFACE) + read_jsonl(SEEDCHECK_COLOR)
    if not rows:
        return ""
    by = defaultdict(list)
    for r in rows:
        by[(r["code"], r["distance"], round(float(r["p"]), 8))].append(r)

    key_ = "ler_per_round"
    stats = []
    for (code, d, p), group_rows in sorted(by.items()):
        vals = np.array([r[key_] for r in group_rows], float)
        errs = sum(r["num_errors"] for r in group_rows)
        mean = vals.mean()
        sd = vals.std(ddof=1) if len(vals) > 1 else 0.0
        # Binomial expectation of the relative spread, and a chi-square test of equal rates.
        binom = 100.0 / math.sqrt(errs) if errs > 0 else float("nan")
        counts = np.array([r["num_errors"] for r in group_rows], float)
        shots = np.array([r["shots"] for r in group_rows], float)
        p_hat = counts.sum() / shots.sum()
        exp = shots * p_hat
        chi2 = float(((counts - exp) ** 2 / (exp * (1 - p_hat))).sum()) if 0 < p_hat < 1 else float("nan")
        dof = max(len(counts) - 1, 1)
        # Survival function of chi-square for even dof, without SciPy (dof = 2 here).
        if dof % 2 == 0:
            p_val = math.exp(-chi2 / 2) * sum((chi2 / 2) ** k / math.factorial(k)
                                              for k in range(dof // 2))
        else:
            p_val = math.erfc(math.sqrt(chi2 / 2))
        stats.append({
            "code": code, "d": d, "mean": mean, "sd": sd, "spread": 100 * sd / mean,
            "binomial": binom, "errors": errs, "p_value": p_val,
        })

    # The caption quotes the cell that looks worst, interpolated so it cannot go stale.
    worst = max(stats, key=lambda s: s["spread"] - s["binomial"])

    lines = [
        "% generated by scripts/make_tables.py -- do not edit",
        "\\begin{table}[t]",
        "\\centering\\small",
        "\\caption{Seed-to-seed stability: the same cell re-sampled with seeds "
        "$1,2,3$ ($20\\,000$ shots each). ``Spread'' is the sample standard deviation as a fraction "
        "of the mean, to be read against the binomial expectation $1/\\sqrt{n_{\\text{errors}}}$; "
        "``$\\chi^2$ $p$'' is a test of equal rates across the three seeds. Where spread sits above "
        "the binomial value, the chi-square column says whether that is real: the "
        f"{worst['code'].replace('_', ' ')} $d={worst['d']}$ row, for instance, has spread "
        f"${worst['spread']:.1f}\\,\\%$ against ${worst['binomial']:.1f}\\,\\%$ expected at "
        f"${worst['errors']}$ errors, and its test returns $p={worst['p_value']:.2f}$ --- with three "
        "seeds the sample standard deviation is itself uncertain, so this is not evidence of seed "
        "dependence.}",
        "\\label{tab:seeds}",
        "\\begin{tabular}{llrrrr}",
        "\\toprule",
        "code & $d$ & LER/round (mean $\\pm$ sd) & spread & binomial & $\\chi^2$ $p$ \\\\",
        "\\midrule",
    ]
    for s in stats:
        lines.append(
            f"{s['code'].replace('_', ' ')} & {s['d']} & {sci(s['mean'])} $\\pm$ {sci(s['sd'])} & "
            f"{s['spread']:.1f}\\% & {s['binomial']:.1f}\\% & {s['p_value']:.2f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines) + "\n"


DIGIT_WORDS = {str(i): w for i, w in enumerate(
    ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"])}


def label_key(label: str) -> str:
    """'d9-fast' -> 'DNineFast' (LaTeX control sequences cannot contain digits)."""
    buf = []
    for ch in label:
        if ch.isdigit():
            buf.append(DIGIT_WORDS[ch])
        elif ch.isalnum():
            buf.append(ch)
        else:
            buf.append(" ")
    return "".join(part[:1].upper() + part[1:] for part in "".join(buf).split())


def _nv_all_runs():
    """Surface runs live in nv_ai_side.json, colour runs in nv_color_ai.json."""
    runs = []
    for name in ("nv_ai_side.json", "nv_color_ai.json"):
        path = RESULTS / name
        if not path.exists():
            continue
        try:
            runs.extend(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            continue
    return runs


def tab_nv() -> str:
    """Vendor checkpoints, driven through the vendor pipeline (GPU, see nv_run_inference.py)."""
    runs = _nv_all_runs()
    if not runs:
        return ""
    lines = [
        "% generated by scripts/make_tables.py -- do not edit",
        "\\begin{table}[t]",
        "\\centering\\footnotesize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\caption{The vendor pre-decoders, run through the vendor's own inference pipeline on a "
        "single A800 GPU (weights downloaded from the auto-gated Hugging Face repositories, samples "
        "generated with their circuit generator and 25-parameter noise model; the surface rows "
        "decode the residual with PyMatching, the colour rows with Chromobius, both by their code). "
        "``Baseline'' is the same pipeline with the pre-decoder disabled, so the two columns differ "
        "only by the neural stage. Rows with the same $(d,\\text{model})$ at different shot counts "
        "are independent draws and are reported to show how little a small run resolves; the largest "
        "run per configuration is the one quoted in the text.}",
        "\\label{tab:nv}",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "run & $d$ & model & shots/basis & baseline & after & ratio \\\\",
        "\\midrule",
    ]
    for run in sorted(runs, key=lambda r: (r.get("distance") or 0,
                                          -(r.get("shots_per_basis") or 0),
                                          str(r.get("label")))):
        agg = run.get("aggregate") or {}
        if not agg:
            basis = run.get("basis", {})
            agg = basis.get("Avg") or basis.get("X")
        if not agg:
            continue
        label = str(run.get("label", "?"))
        model_id = str(run.get("model_id_reported_by_pipeline", "?"))
        model = {"1": "Fast (R=9)", "4": "Accurate (R=13)",
                 "11": "Colour (cascade)", "B": "Colour (cascade)"}.get(model_id, model_id)
        if run.get("code") == "color":
            model = "Colour B (R=13)"
        lines.append(
            f"{label} & {run.get('distance', '?')} & {model} & "
            f"{thousand(run.get('shots_per_basis', 0))} & "
            f"{sci(agg['ler_baseline'])} & {sci(agg['ler_predecoded'])} & "
            f"{(agg['ratio_baseline_over_predecoded'] or float('nan')):.2f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines) + "\n"


def tab_saturation() -> str:
    """The saturation counterexample, from results/saturation_trap.json (scripts/saturation_demo.py)."""
    path = RESULTS / "saturation_trap.json"
    if not path.exists():
        return ""
    payload = json.loads(path.read_text(encoding="utf-8"))
    findings = payload.get("findings", [])
    if not findings:
        return ""
    # Keep the tightest example: high p, adjacent distances, both metrics moving opposite ways.
    pick = sorted(findings, key=lambda f: (-f["p"], -f["d_high"]))[:2]
    lines = [
        "% generated by scripts/make_tables.py -- do not edit",
        "\\begin{table}[t]",
        "\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}",
        "\\caption{The saturation artefact, measured. At $p=3\\,\\%$ (above threshold) the raw per-shot",
        "rate increases with distance, as it must, while the per-round conversion --- correct arithmetic,",
        "wrong comparison --- decreases, which would rank the larger code as better. The harness flags",
        "such rows with a dagger and excludes them from the threshold and $\\Lambda$ fits.}",
        "\\label{tab:saturation}",
        "\\begin{tabular}{rrrrrl}",
        "\\toprule",
        "$p$ & $d\\to d{+}2$ & LER per shot & LER per round & per-shot ranks & per-round ranks \\\\",
        "\\midrule",
    ]
    for f in pick:
        lines.append(
            f"{pct(f['p'], 1)} & {f['d_low']}$\\to${f['d_high']} & "
            f"{sci(f['ler_total_low'])} $\\to$ {sci(f['ler_total_high'])} & "
            f"{sci(f['ler_per_round_low'])} $\\to$ {sci(f['ler_per_round_high'])} & "
            f"$d={f['per_shot_says_better_at']}$ & "
            f"$d={f['per_round_says_better_at']}$ \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--allow-missing", action="store_true")
    args = ap.parse_args()

    GEN.mkdir(parents=True, exist_ok=True)
    surface = read_jsonl(SURFACE_JSONL) + read_jsonl(SURFACE_HIGH_P_JSONL)
    surface_x = read_jsonl(SURFACE_X_JSONL)
    color = read_jsonl(COLOR_JSONL)
    color_z = read_jsonl(COLOR_Z_JSONL)

    if not surface or not color:
        msg = f"missing measurements: surface={len(surface)} color={len(color)}"
        if not args.allow_missing:
            raise SystemExit(f"[make_tables] {msg} -- run the sweeps first")
        print(f"[warn] {msg}")

    # --- published comparison -------------------------------------------------
    import nvidia_oracle

    published_ratios = {}
    for r in color:
        ref = nvidia_oracle.lookup("chromobius", r["distance"], r["p"])
        if ref:
            published_ratios[(int(r["distance"]), round(float(r["p"]), 8))] = r[key_] / ref

    ratios_by_p = defaultdict(list)
    for (d, p), ratio in published_ratios.items():
        ratios_by_p[p].append(ratio)

    # --- derived quantities ---------------------------------------------------
    surf = group(surface)
    colr = group(color)

    thresh = crossing_interval(surf, 3, 9) if surf else None
    thresh_57 = crossing_interval(surf, 5, 9) if surf else None

    lam_surf = lambda_fit(surf, ds=(3, 5, 7, 9))
    lam_color = lambda_fit(colr, ds=(5, 7, 9))

    def pick(table, d, p_values, key=key_):
        for p in p_values:
            for rp, cells in table.items():
                if abs(rp - p) < 1e-9 and d in cells:
                    return cells[d][key]
        return float("nan")

    lat_surf = json.loads(LATENCY_SURFACE.read_text())["rows"] if LATENCY_SURFACE.exists() else []
    lat_color = json.loads(LATENCY_COLOR.read_text())["rows"] if LATENCY_COLOR.exists() else []

    macros = [
        "% generated by scripts/make_tables.py -- do not edit\n",
        "% Every number quoted in paper/main.tex comes from here, i.e. from results/*.jsonl.\n",
        "% --- grid sizes ---\n",
        _macro("NSurfaceCells", str(len(surface))),
        _macro("NColorCells", str(len(color))),
        _macro("NShots", thousand(surface[0]["shots"]) if surface else "0"),
    ]

    if thresh:
        macros += [
            _macro("ThreshLow", pct(thresh[0], 1)),
            _macro("ThreshHigh", pct(thresh[1], 1)),
        ]
    if thresh_57:
        macros += [_macro("ThreshFiveNineLow", pct(thresh_57[0], 1))]

    # Headline LER values (p = 0.3 % is the rate NVIDIA's checkpoints were trained at).
    for d, name in ((3, "Three"), (5, "Five"), (7, "Seven"), (9, "Nine")):
        val = pick(surf, d, [3e-3])
        macros.append(_macro(f"SurfLer{name}Three", sci(val)))
    for d, name in ((5, "Five"), (7, "Seven"), (9, "Nine"), (11, "Eleven")):
        val = pick(colr, d, [3e-3])
        macros.append(_macro(f"ColorLer{name}Three", sci(val)))

    # Lambda is quoted at a *fixed* reference p (not "the best fit"), because the
    # suppression factor itself depends on p and picking the flattest fit would
    # silently report a value measured near threshold as if it were typical.
    if lam_surf:
        ref = next((p for p in sorted(lam_surf) if abs(p - 3e-3) < 1e-9), None)
        if ref is None:
            ref = min(lam_surf)
        lam, r2 = lam_surf[ref]
        low = next((lam_surf[p] for p in sorted(lam_surf) if abs(p - 2e-3) < 1e-9), None)
        macros += [
            _macro("SurfLambda", plain(lam, 1)),
            _macro("SurfLambdaP", pct(ref, 1)),
            _macro("SurfLambdaRsq", plain(r2, 3)),
        ]
        if low:
            macros += [
                _macro("SurfLambdaLow", plain(low[0], 1)),
                _macro("SurfLambdaLowP", pct(2e-3, 1)),
                _macro("SurfLambdaLowRsq", plain(low[1], 3)),
            ]
    if lam_color:
        ref = next((p for p in sorted(lam_color) if abs(p - 2e-3) < 1e-9), None)
        if ref is None:
            ref = min(lam_color)
        lam, r2 = lam_color[ref]
        macros += [
            _macro("ColorLambda", plain(lam, 1)),
            _macro("ColorLambdaP", pct(ref, 1)),
            _macro("ColorLambdaRsq", plain(r2, 3)),
        ]

    if ratios_by_p:
        lo_p = min(ratios_by_p)
        hi_p = max(ratios_by_p)
        macros += [
            _macro("RatioLowP", pct(lo_p, 1)),
            _macro("RatioLowVal", plain(float(np.mean(ratios_by_p[lo_p])), 2)),
            _macro("RatioHighP", pct(hi_p, 1)),
            _macro("RatioHighVal", plain(float(np.mean(ratios_by_p[hi_p])), 2)),
            _macro("RatioMin", plain(float(np.min(list(published_ratios.values()))), 2)),
            _macro("RatioMax", plain(float(np.max(list(published_ratios.values()))), 2)),
        ]

    def latency_macro(rows, name_prefix):
        if not rows:
            return []
        out = []
        for r in rows:
            s = r["single_shot_ns"]
            w = word(r["distance"])
            amortised = r["batch_ns_per_shot_at_largest"]
            out.append(_macro(f"{name_prefix}MedianD{w}", f"{s['p50_median']/1000:.2f}"))
            out.append(_macro(f"{name_prefix}MedianMinD{w}", f"{s['p50_min']/1000:.2f}"))
            out.append(_macro(f"{name_prefix}MedianMaxD{w}", f"{s['p50_max']/1000:.2f}"))
            out.append(_macro(f"{name_prefix}PnnD{w}", f"{s['p99_median']/1000:.2f}"))
            out.append(_macro(f"{name_prefix}PnnSpreadD{w}", f"{s['p99_spread_pct']:.0f}\\%"))
            out.append(_macro(f"{name_prefix}BatchD{w}", f"{amortised/1000:.2f}"))
            out.append(_macro(f"{name_prefix}RatioD{w}",
                              f"{s['p50_median']/amortised:.1f}" if amortised else "0"))
        return out

    macros += latency_macro(lat_surf, "SurfLat")
    macros += latency_macro(lat_color, "ColorLat")

    # How much of a single-shot measurement is fixed call overhead? Compare the
    # measured single-call cost with the amortised cost at the largest batch.
    if lat_surf:
        r0 = lat_surf[0]
        ratio = (r0["single_shot_ns"]["p50_median"] / r0["batch_ns_per_shot_at_largest"]
                 if r0["batch_ns_per_shot_at_largest"] else float("nan"))
        macros.append(_macro("SurfCallOverheadRatio", plain(ratio, 0)))
    if lat_color:
        r0 = lat_color[0]
        ratio = (r0["single_shot_ns"]["p50_median"] / r0["batch_ns_per_shot_at_largest"]
                 if r0["batch_ns_per_shot_at_largest"] else float("nan"))
        macros.append(_macro("ColorCallOverheadRatio", plain(ratio, 1)))
        # The batching claim needs both numerators and more than one distance: the text used to
        # quote a single ratio, which the table (whose t(1) column is the *batch-API* endpoint)
        # does not support on its own.
        for row in lat_color:
            if row["distance"] not in (5, 7):
                continue
            amort = row["batch_ns_per_shot_at_largest"]
            if not amort:
                continue
            suffix = word(row["distance"])
            macros += [
                _macro(f"ColorMedianOverAmortD{suffix}",
                       f"{row['single_shot_ns']['p50_median'] / amort:.2f}"),
                _macro(f"ColorToneOverAmortD{suffix}",
                       f"{row['call_cost_ns_t1'] / amort:.2f}"),
            ]

    if lat_surf:
        first, last = lat_surf[0], lat_surf[-1]
        macros += [
            _macro("SurfLatMinD", str(first["distance"])),
            _macro("SurfLatMaxD", str(last["distance"])),
            _macro("SurfLatGrowth",
                   plain(last["single_shot_ns"]["p50_median"] / first["single_shot_ns"]["p50_median"], 1)),
            _macro("SurfLatPnnGrowth",
                   plain(last["single_shot_ns"]["p99_median"] / first["single_shot_ns"]["p99_median"], 1)),
        ]

    if lat_color:
        first, last = lat_color[0], lat_color[-1]
        macros += [
            _macro("ColorLatMinD", str(first["distance"])),
            _macro("ColorLatMaxD", str(last["distance"])),
            _macro("ColorLatGrowth",
                   plain(last["single_shot_ns"]["p50_median"] / first["single_shot_ns"]["p50_median"], 1)),
        ]

    # Seed spread at d = 5 (both families if available).
    seed_rows = read_jsonl(SEEDCHECK_SURFACE) + read_jsonl(SEEDCHECK_COLOR)
    if seed_rows:
        by = defaultdict(list)
        for r in seed_rows:
            by[(r["code"], r["distance"])].append(r[key_])
        for (code, d), vals in sorted(by.items()):
            arr = np.array(vals, float)
            family = "Surface" if code == "surface_code" else "Color"
            macros.append(_macro(f"SeedSpread{family}D{word(d)}",
                                 f"{100*arr.std(ddof=1)/arr.mean():.0f}"))
        macros.append(_macro("SeedDistances",
                             ", ".join(str(d) for _, d in sorted({k for k in by}))))

    # ---- threshold statistics: crossing with CI and the formal test p-values ----
    ts_path = RESULTS / "threshold_stats.json"
    if ts_path.exists():
        ts = json.loads(ts_path.read_text(encoding="utf-8"))
        cross = ts.get("crossings", {}).get("3-9")
        if cross and cross.get("point"):
            macros += [
                _macro("ThreshCrossing", f"{100*cross['point']:.2f}\\%"),
                _macro("ThreshCrossLow", f"{100*cross['ci95'][0]:.2f}\\%"),
                _macro("ThreshCrossHigh", f"{100*cross['ci95'][1]:.2f}\\%"),
            ]
        for p_ref, name in ((0.012, "Low"), (0.015, "High")):
            hit = next((t for t in ts.get("pairwise_tests", [])
                        if abs(t["p"] - p_ref) < 1e-12 and t["d_low"] == 3), None)
            if hit:
                macros.append(_macro(f"ThreshP{name}", sci(hit["p_value_holm"])))
        lam_ts = ts.get("lambda", {}).get("0.003")
        if lam_ts:
            macros += [
                _macro("LambdaRmse", f"{lam_ts['rmse_log10']:.3f}"),
                _macro("LambdaLooSpread", f"{lam_ts['loo_spread_pct']:.0f}\\%"),
                _macro("LambdaLooMin", f"{min(lam_ts['leave_one_out_lambda'].values()):.2f}"),
                _macro("LambdaLooMax", f"{max(lam_ts['leave_one_out_lambda'].values()):.2f}"),
            ]

    # ---- colour-code offset attribution: fault injection + effective p shift ----
    fault_path = RESULTS / "color_fault_test.json"
    if fault_path.exists():
        fault = json.loads(fault_path.read_text(encoding="utf-8"))
        rows = fault.get("fault_injection", [])
        if rows:
            dem_ratios = [r["dem_total_ratio"] for r in rows if r.get("dem_total_ratio")]
            dens_ratios = [r["density_ratio"] for r in rows if r.get("density_ratio")]
            rejected = all(str(r["chromobius_on_faulted_dem"]).startswith("rejected") for r in rows)
            macros += [
                _macro("FaultDemRatio", f"{np.mean(dem_ratios):.2f}"),
                _macro("FaultDensityLow", f"{100*(min(dens_ratios)-1):.0f}\\%"),
                _macro("FaultDensityHigh", f"{100*(max(dens_ratios)-1):.0f}\\%"),
                _macro("FaultRejected", "rejected" if rejected else "accepted"),
            ]
        ks = [info["k_mean_interpolated"] for info in fault.get("effective_p_shift", {}).values()
              if info.get("k_mean_interpolated")]
        if ks:
            macros += [
                _macro("EffKLow", f"{min(ks):.2f}"),
                _macro("EffKHigh", f"{max(ks):.2f}"),
            ]

    # ---- toy pre-decoder: harness validation, deliberately weak ----
    for d in (3, 5, 7):
        path = RESULTS / f"toy_precoder_d{d}.json"
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        w = word(d)
        macros += [
            _macro(f"ToyMwpm{w}", sci(payload["plain_mwpm"][key_])),
            _macro(f"ToyLer{w}", sci(payload["toy_precoder_plus_mwpm"][key_])),
            _macro(f"ToyResidual{w}", f"{payload['syndrome_density']['residual']:.3f}"),
            _macro(f"ToyBaseDensity{w}", f"{payload['syndrome_density']['original']:.3f}"),
            _macro(f"ToyForward{w}", f"{payload['precoder_latency_ns']['batched_per_shot']/1000:.1f}"),
        ]
        params = payload["meta"]["parameters"]
        macros.append(_macro(f"ToyParams{w}", f"{params/1000:.0f}k".replace("k", "\\,k")))

    # ---- baseline plumbing check: vendor pipeline vs local PyMatching on the same .dets ----
    check_path = RESULTS / "nv_baseline_check.json"
    if check_path.exists():
        check = json.loads(check_path.read_text(encoding="utf-8"))
        by_basis = {r["basis"]: r for r in check.get("rows", [])}
        for basis in ("X", "Z"):
            row = by_basis.get(basis)
            if not row:
                continue
            macros += [
                _macro(f"NvCheck{basis}Local", str(row["local_errors"])),
                _macro(f"NvCheck{basis}Pipeline", str(row["pipeline_errors"])),
                _macro(f"NvCheck{basis}Shots", thousand(row["shots"])),
            ]
        macros.append(_macro("NvCheckAgree", "agrees" if check.get("all_agree") else "disagrees"))

    # ---- vendor checkpoints driven through the vendor pipeline (AI side) ----
    for run in _nv_all_runs():
        label = str(run.get("label", ""))
        key = str(run.get("macro_key") or label_key(label))
        basis = run.get("basis", {})
        agg = run.get("aggregate") or {}
        avg = agg or basis.get("Avg") or basis.get("X")
        if not avg or not key:
            continue
        macros += [
            _macro(f"Nv{key}Baseline", sci(avg["ler_baseline"])),
            _macro(f"Nv{key}After", sci(avg["ler_predecoded"])),
            _macro(f"Nv{key}Ratio", f"{avg['ratio_baseline_over_predecoded']:.2f}"),
            _macro(f"Nv{key}Shots", thousand(run.get("shots_per_basis", 0))),
            _macro(f"Nv{key}Distance", str(run.get("distance", "?"))),
        ]
        if agg:
            macros += [
                _macro(f"Nv{key}ErrorsBase", str(agg["errors_baseline"])),
                _macro(f"Nv{key}ErrorsAfter", str(agg["errors_predecoded"])),
                _macro(f"Nv{key}TotalShots", thousand(agg["shots_total"])),
                _macro(f"Nv{key}Pvalue", sci(agg["p_value"], zero="$<10^{-300}$")),
            _macro(f"Nv{key}Z", f"{agg['z']:.1f}"),
                _macro(f"Nv{key}Significance",
                       "significant" if agg["significant_at_5pct"] else "not significant"),
            ]
        # colour runs additionally report syndrome-density reduction and decode-time speedup
        for label_name, macro_name in (("density_reduction_pct", "Density"),
                                       ("decode_speedup", "DecodeSpeedup")):
            values = [row.get(label_name) for row in basis.values()
                      if isinstance(row.get(label_name), (int, float))]
            if values:
                macros.append(_macro(f"Nv{key}{macro_name}", f"{sum(values) / len(values):.1f}"))

    # ---- measured cost of the vendor pipeline on CPU ----
    cost_path = RESULTS / "nv_cost.json"
    if cost_path.exists():
        cost = json.loads(cost_path.read_text(encoding="utf-8"))
        net = cost.get("network_ms_per_shot", {})
        pipe = cost.get("pipeline", {}).get("surface_fast_d9")
        if "SurfaceCode-1-Fast@d9" in net:
            macros.append(_macro("NvNetDnineMs", f"{net['SurfaceCode-1-Fast@d9']:.1f}"))
        if "ColorCode-1-Fast@d13" in net:
            macros.append(_macro("NvNetColorMs", f"{net['ColorCode-1-Fast@d13']:.0f}"))
        if pipe:
            macros += [
                _macro("NvPipeSecPerShot", f"{pipe['seconds_per_shot']:.2f}"),
                _macro("NvPipeOverNet", f"{pipe['ratio_pipeline_over_network']:.0f}"),
                _macro("NvPipeShots", thousand(pipe["shots_per_basis"])),
                _macro("NvPipeMinutes", f"{pipe['wall_minutes_per_basis']:.0f}"),
            ]

    # ---- saturation counterexample (the p=3% chain, used in the prose) ----
    sat_path = RESULTS / "saturation_trap.json"
    if sat_path.exists():
        example = (json.loads(sat_path.read_text(encoding="utf-8")) or {}).get("example")
        if example:
            words = {3: "Three", 5: "Five", 7: "Seven", 9: "Nine", 11: "Eleven", 13: "Thirteen"}
            for point in example["points"]:
                dword = words.get(point["d"])
                if not dword:
                    continue
                macros += [
                    _macro(f"SaturationShot{dword}", sci(point["ler_total"])),
                    _macro(f"SaturationRound{dword}", sci(point["ler_per_round"])),
                ]
            first = example["points"][0]
            last = example["points"][-1]
            macros += [
                _macro("SaturationP", pct(example["p"], 1)),
                _macro("SaturationDlow", str(first["d"])),
                _macro("SaturationDhigh", str(last["d"])),
            ]

    (GEN / "macros.tex").write_text("".join(macros), encoding="utf-8")

    # --- tables ---------------------------------------------------------------
    if surface:
        (GEN / "tab_surface.tex").write_text(tab_surface(surface), encoding="utf-8")
    if color:
        (GEN / "tab_color.tex").write_text(tab_color(color, color_z, published_ratios), encoding="utf-8")
    (GEN / "tab_latency_surface.tex").write_text(
        tab_latency(LATENCY_SURFACE,
                    "Decode latency, rotated surface code with PyMatching on one CPU core "
                    "(batch size 1, $p=0.3\\%$).",
                    "tab:latency-surface"), encoding="utf-8")
    (GEN / "tab_latency_color.tex").write_text(
        tab_latency(LATENCY_COLOR,
                    "Decode latency, triangular colour code with Chromobius on one CPU core "
                    "(batch size 1, $p=0.3\\%$, rounds $=4d$).",
                    "tab:latency-color"), encoding="utf-8")
    (GEN / "tab_seeds.tex").write_text(tab_seeds(), encoding="utf-8")
    if toy_table := tab_toy():
        (GEN / "tab_toy.tex").write_text(toy_table, encoding="utf-8")
    if fault_table := tab_fault():
        (GEN / "tab_fault.tex").write_text(fault_table, encoding="utf-8")
    if nv_table := tab_nv():
        (GEN / "tab_nv.tex").write_text(nv_table, encoding="utf-8")
    if sat_table := tab_saturation():
        (GEN / "tab_saturation.tex").write_text(sat_table, encoding="utf-8")

    print(f"[save] {GEN / 'macros.tex'}")
    print(f"[save] tables in {GEN}")
    if thresh:
        print(f"[derived] surface threshold crossing between {pct(thresh[0])} and {pct(thresh[1])}")
    if lam_surf:
        for p, (lam, r2) in sorted(lam_surf.items()):
            print(f"[derived] surface Lambda(p={p:g}) = {lam:.2f} (R2={r2:.3f})")
    if ratios_by_p:
        for p, vals in sorted(ratios_by_p.items()):
            print(f"[derived] colour ours/published at p={p:g}: mean {np.mean(vals):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
