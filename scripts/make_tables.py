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


def sci(value: float, digits: int = 2) -> str:
    """Render a float as $a.bb\\times10^{c}$ (LaTeX math), or the value itself if 0."""
    if value is None or not math.isfinite(value):
        return "--"
    if value == 0:
        return "$0$"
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
        "Logical error rate is per round; the bracket is the 95\\% Wilson interval. "
        "Cells with $p\\ge 2\\,\\%$ are listed for completeness but excluded from the "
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
            lines.append(
                f"{pct(p, 1)} & {d} & {r['num_errors']}/{thousand(r['shots'])} & "
                f"{sci(r[key_])} & {_fmt_ci(r.get('ler_per_round_ci95'))} \\\\"
            )
        if p != max(table):
            lines.append("\\midrule")
    lines.append("\\end{longtable}")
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
    lines = [
        "% generated by scripts/make_tables.py -- do not edit",
        "\\begin{table}[t]",
        "\\centering\\small",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{rrrrrrr}",
        "\\toprule",
        "$d$ & detectors & median & p95 & p99 & batched & batch rate \\\\",
        " & & ($\\mu$s) & ($\\mu$s) & ($\\mu$s) & ($\\mu$s/shot) & (decodes/s) \\\\",
        "\\midrule",
    ]
    for r in rows:
        s = r["single_shot_ns"]
        lines.append(
            f"{r['distance']} & {r['num_detectors']} & {s['p50']/1000:.2f} & "
            f"{s['p95']/1000:.2f} & {s['p99']/1000:.2f} & "
            f"{r['batch_ns_per_shot']/1000:.2f} & {r['batch_decodes_per_s']:.0f} \\\\"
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
    lines = [
        "% generated by scripts/make_tables.py -- do not edit",
        "\\begin{table}[t]",
        "\\centering\\small",
        "\\caption{Seed-to-seed stability: the same cell re-sampled with seeds "
        "$1,2,3$ ($20\\,000$ shots each). Spread is the sample standard deviation "
        "as a fraction of the mean, and should be read against the binomial "
        "expectation $1/\\sqrt{n_{\\text{errors}}}$.}",
        "\\label{tab:seeds}",
        "\\begin{tabular}{llrrr}",
        "\\toprule",
        "code & $d$ & LER/round (mean $\\pm$ sd) & spread & errors \\\\",
        "\\midrule",
    ]
    for (code, d, p), group_rows in sorted(by.items()):
        vals = np.array([r[key_] for r in group_rows], float)
        errs = sum(r["num_errors"] for r in group_rows)
        mean = vals.mean()
        sd = vals.std(ddof=1) if len(vals) > 1 else 0.0
        lines.append(
            f"{code.replace('_', ' ')} & {d} & {sci(mean)} $\\pm$ {sci(sd)} & "
            f"{100*sd/mean:.1f}\\% & {errs} \\\\"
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
            out.append(_macro(f"{name_prefix}MedianD{word(r['distance'])}", f"{s['p50']/1000:.2f}"))
            out.append(_macro(f"{name_prefix}P99D{word(r['distance'])}".replace("99", "nn"),
                              f"{s['p99']/1000:.2f}"))
            out.append(_macro(f"{name_prefix}BatchD{word(r['distance'])}",
                              f"{r['batch_ns_per_shot']/1000:.2f}"))
        return out

    macros += latency_macro(lat_surf, "SurfLat")
    macros += latency_macro(lat_color, "ColorLat")

    # How much of a single-shot measurement is interpreter overhead? Compare it
    # with the amortised batched cost for the smallest code measured.
    if lat_surf:
        r0 = lat_surf[0]
        ratio = (r0["single_shot_ns"]["p50"] / r0["batch_ns_per_shot"]) if r0["batch_ns_per_shot"] else float("nan")
        macros.append(_macro("SurfCallOverheadRatio", plain(ratio, 0)))
    if lat_color:
        r0 = lat_color[0]
        ratio = (r0["single_shot_ns"]["p50"] / r0["batch_ns_per_shot"]) if r0["batch_ns_per_shot"] else float("nan")
        macros.append(_macro("ColorCallOverheadRatio", plain(ratio, 1)))

    if lat_surf:
        first, last = lat_surf[0], lat_surf[-1]
        macros += [
            _macro("SurfLatMinD", str(first["distance"])),
            _macro("SurfLatMaxD", str(last["distance"])),
            _macro("SurfLatGrowth",
                   plain(last["single_shot_ns"]["p50"] / first["single_shot_ns"]["p50"], 1)),
            _macro("SurfLatPnnGrowth",
                   plain(last["single_shot_ns"]["p99"] / first["single_shot_ns"]["p99"], 1)),
        ]

    if lat_color:
        first, last = lat_color[0], lat_color[-1]
        macros += [
            _macro("ColorLatMinD", str(first["distance"])),
            _macro("ColorLatMaxD", str(last["distance"])),
            _macro("ColorLatGrowth",
                   plain(last["single_shot_ns"]["p50"] / first["single_shot_ns"]["p50"], 1)),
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

    (GEN / "macros.tex").write_text("".join(macros), encoding="utf-8")

    # --- tables ---------------------------------------------------------------
    if surface:
        (GEN / "tab_surface.tex").write_text(tab_surface(surface), encoding="utf-8")
    if color:
        (GEN / "tab_color.tex").write_text(tab_color(color, color_z, published_ratios), encoding="utf-8")
    (GEN / "tab_latency_surface.tex").write_text(
        tab_latency(LATENCY_SURFACE,
                    "Single-shot decode latency, rotated surface code with PyMatching on one CPU "
                    "core (batch size 1), $p=0.3\\%$. ``Batched'' is the amortised cost in a large "
                    "batch, i.e. pure decoder throughput without the per-call overhead.",
                    "tab:latency-surface"), encoding="utf-8")
    (GEN / "tab_latency_color.tex").write_text(
        tab_latency(LATENCY_COLOR,
                    "Single-shot decode latency, triangular colour code with Chromobius on one CPU "
                    "core (batch size 1), $p=0.3\\%$, rounds $=4d$.",
                    "tab:latency-color"), encoding="utf-8")
    (GEN / "tab_seeds.tex").write_text(tab_seeds(), encoding="utf-8")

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
