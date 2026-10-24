"""threshold_stats.py — statistical support for the threshold claim and the Lambda fit.

Why this file exists
--------------------
The first version of the paper located the code's threshold by eye ("the d = 3 and d = 9 curves
overlap at 1.2 % and reverse at 1.5 %"). A reviewer is right to reject that: overlapping confidence
intervals are **not** an equivalence test, and a crossing point read off a plot grid has no
uncertainty attached.

This script produces, from the same raw rows:

1. **Two-proportion z-tests** for d = 3 vs d = 9 (and d = 5 vs d = 9) at every p, with Holm
   correction across the tested grid, so "statistically indistinguishable" is an actual test result
   rather than an impression.
2. **A crossing estimate with uncertainty.** For each distance we fit
   ``log10(LER) = a + b*log10(p) + c*log10(p)^2`` on the sub-threshold grid (p <= 1.5 %), solve for
   the pairwise crossing p, and bootstrap the whole procedure by resampling the observed error
   counts binomially. The reported interval is the 95 % percentile interval of the crossing.
3. **Lambda robustness**: the log-linear fit of LER vs d at the reference p, with leave-one-distance-
   out refits and residual RMS, so an R^2 driven by one endpoint is visible.

Everything is written to ``results/threshold_stats.json`` and consumed by ``make_tables.py``.

Usage
-----
    python scripts/threshold_stats.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qec_metrics import RESULTS, read_jsonl, write_json  # noqa: E402

SURFACE = RESULTS / "sweep_surface_code_pymatching.jsonl"
SURFACE_HIGH = RESULTS / "sweep_surface_code_pymatching_highp.jsonl"
P_MAX_FIT = 0.015


def load_grid():
    rows = read_jsonl(SURFACE) + read_jsonl(SURFACE_HIGH)
    grid: dict[float, dict[int, dict]] = {}
    for r in rows:
        grid.setdefault(round(float(r["p"]), 8), {})[int(r["distance"])] = r
    return dict(sorted(grid.items()))


def two_proportion_z(err_a: int, n_a: int, rounds_a: int,
                     err_b: int, n_b: int, rounds_b: int) -> dict:
    """Two-sided z-test on **per-round** rates, with delta-method standard errors.

    Comparing the raw per-shot failure counts across distances would be wrong: the number of rounds
    is ``rounds = d``, so a larger code accumulates more rounds by construction and its total failure
    probability is larger even when it is strictly better per round. The quantity the threshold plot
    uses is the per-round rate ``p_round = g(p_total)`` with ``g(x) = 1 - (1-x)^(1/r)``; its variance
    follows from the delta method on the binomial variance of ``p_total``.
    """
    p_a, p_b = err_a / n_a, err_b / n_b

    def per_round_and_var(p_total: float, rounds: int, n: int) -> tuple[float, float]:
        g = 1 - (1 - p_total) ** (1 / rounds)
        dgdx = (1 / rounds) * (1 - p_total) ** (1 / rounds - 1)
        var_total = p_total * (1 - p_total) / n
        return float(g), float(dgdx ** 2 * var_total)

    g_a, var_a = per_round_and_var(p_a, rounds_a, n_a)
    g_b, var_b = per_round_and_var(p_b, rounds_b, n_b)
    se = math.sqrt(var_a + var_b)
    z = (g_a - g_b) / se if se > 0 else 0.0
    p_value = math.erfc(abs(z) / math.sqrt(2))
    return {"z": z, "p_value": min(1.0, p_value), "ler_a": g_a, "ler_b": g_b,
            "se_diff": se}


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (family-wise error control)."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    m = len(p_values)
    adjusted = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p_values[idx])
        running = max(running, value)
        adjusted[idx] = running
    return adjusted


def fit_curve(points: list[tuple[float, float]]) -> np.poly1d | None:
    """Quadratic fit of log10 LER against log10 p."""
    pts = [(math.log10(p), math.log10(v)) for p, v in points if p > 0 and v > 0]
    if len(pts) < 3:
        return None
    xs = np.array([x for x, _ in pts])
    ys = np.array([y for _, y in pts])
    return np.poly1d(np.polyfit(xs, ys, 2))


def crossing(coef_a, coef_b) -> float | None:
    """Solve coef_a(log p) = coef_b(log p) for p; return the root inside the fitted range."""
    if coef_a is None or coef_b is None:
        return None
    diff = coef_a - coef_b
    roots = np.roots(diff)
    real = [r.real for r in roots if abs(r.imag) < 1e-9]
    real = [r for r in real if -3.5 < r < -1.5]  # p between ~3e-4 and ~3e-2
    if not real:
        return None
    # Prefer the root closest to where the curves actually swap order.
    return 10 ** float(min(real, key=lambda r: abs(r - math.log10(0.012))))


def lambda_fit(table: dict[int, dict], p: float, distances=(3, 5, 7, 9)) -> dict | None:
    cells = []
    for d in distances:
        row = table.get(d)
        if not row or row["ler_per_round"] <= 0:
            continue
        cells.append((d, row["ler_per_round"]))
    if len(cells) < 3:
        return None
    xs = np.array([d for d, _ in cells], float)
    ys = np.array([math.log10(v) for _, v in cells], float)
    slope, intercept = np.polyfit(xs, ys, 1)
    pred = slope * xs + intercept
    rmse = float(np.sqrt(((ys - pred) ** 2).mean()))
    loo = {}
    for i, (d, _) in enumerate(cells):
        keep = [j for j in range(len(cells)) if j != i]
        s, _ = np.polyfit(xs[keep], ys[keep], 1)
        loo[str(d)] = float(10 ** (-2 * s))
    return {
        "lambda_per_two_distance": float(10 ** (-2 * slope)),
        "slope": float(slope),
        "rmse_log10": rmse,
        "leave_one_out_lambda": loo,
        "loo_spread_pct": 100 * (max(loo.values()) - min(loo.values())) / min(loo.values()),
        "distances": [d for d, _ in cells],
        "p": p,
    }


def main() -> int:
    grid = load_grid()
    if not grid:
        raise SystemExit("[threshold_stats] no surface rows; run the sweep first")

    # ---------- 1. pairwise tests across the grid ----------
    tests = []
    for p, cells in grid.items():
        for d_lo, d_hi in ((3, 9), (5, 9)):
            a, b = cells.get(d_lo), cells.get(d_hi)
            if not a or not b:
                continue
            res = two_proportion_z(a["num_errors"], a["shots"], a["n_rounds"],
                                   b["num_errors"], b["shots"], b["n_rounds"])
            tests.append({"p": p, "d_low": d_lo, "d_high": d_hi,
                          "ler_low": res["ler_a"], "ler_high": res["ler_b"],
                          "z": res["z"], "p_value": res["p_value"],
                          "se_diff": res["se_diff"]})
    for key in ((3, 9), (5, 9)):
        block = [t for t in tests if (t["d_low"], t["d_high"]) == key]
        adj = holm([t["p_value"] for t in block])
        for t, a in zip(block, adj):
            t["p_value_holm"] = a

    # ---------- 2. crossing with bootstrap ----------
    sub = {p: cells for p, cells in grid.items() if p <= P_MAX_FIT}
    curves = {}
    for d in (3, 5, 7, 9):
        pts = [(p, cells[d]["ler_per_round"]) for p, cells in sub.items() if d in cells]
        curves[d] = fit_curve(pts)

    observed = {f"{a}-{b}": crossing(curves[a], curves[b]) for a, b in ((3, 9), (5, 9), (3, 7), (5, 7))}

    rng = np.random.default_rng(7)
    boot = {name: [] for name in observed}
    for _ in range(400):
        resampled = {}
        for d in (3, 5, 7, 9):
            pts = []
            for p, cells in sub.items():
                row = cells.get(d)
                if not row:
                    continue
                n = row["shots"]
                k = int(rng.binomial(n, row["num_errors"] / n))
                if k > 0:
                    # per-round conversion, same as the reported metric
                    total = k / n
                    pts.append((p, 1 - (1 - total) ** (1 / row["n_rounds"])))
            resampled[d] = fit_curve(pts)
        for a, b in ((3, 9), (5, 9), (3, 7), (5, 7)):
            value = crossing(resampled[a], resampled[b])
            if value is not None:
                boot[f"{a}-{b}"].append(value)

    crossing_stats = {}
    for name, point in observed.items():
        samples = np.array(boot[name])
        if point is None:
            crossing_stats[name] = {"point": None, "ci95": None}
            continue
        if len(samples) >= 20:
            lo, hi = np.percentile(samples, [2.5, 97.5])
        else:
            lo = hi = float("nan")
        crossing_stats[name] = {
            "point": float(point),
            "ci95": [float(lo), float(hi)],
            "bootstrap_n": int(len(samples)),
        }

    # ---------- 3. Lambda robustness ----------
    lam = {str(p): lambda_fit(cells, p) for p, cells in grid.items() if p in (2e-3, 3e-3, 5e-3)}

    payload = {
        "p_max_fitted": P_MAX_FIT,
        "pairwise_tests": tests,
        "curve_model": "log10(LER) = a + b*log10(p) + c*log10(p)^2 on p <= 1.5%",
        "crossings": crossing_stats,
        "lambda": lam,
        "n_bootstrap": 400,
    }
    write_json(RESULTS / "threshold_stats.json", payload)

    print("# pairwise two-proportion z-tests (Holm-adjusted)")
    print("| p | d3 vs d9 p-value | d5 vs d9 p-value |")
    print("|---|---|---|")
    for p in sorted({t["p"] for t in tests}):
        row = []
        for key in ((3, 9), (5, 9)):
            hit = next((t for t in tests if t["p"] == p and (t["d_low"], t["d_high"]) == key), None)
            row.append(f"{hit['p_value_holm']:.2e}" if hit else "--")
        print(f"| {p:.1%} | {row[0]} | {row[1]} |")

    print("\n# curve crossings (95% bootstrap interval)")
    for name, stats in crossing_stats.items():
        if stats["point"] is None:
            print(f"| d{name} | no crossing in range |")
            continue
        lo, hi = stats["ci95"]
        print(f"| d{name} | {stats['point']:.2%} [{lo:.2%}, {hi:.2%}] "
              f"(n={stats['bootstrap_n']}) |")

    print("\n# Lambda robustness")
    for p, fit in lam.items():
        if not fit:
            continue
        loo = ", ".join(f"d{d}:{v:.2f}" for d, v in fit["leave_one_out_lambda"].items())
        print(f"| p={p} | Lambda={fit['lambda_per_two_distance']:.2f} "
              f"rmse_log10={fit['rmse_log10']:.3f} loo_spread={fit['loo_spread_pct']:.0f}% ({loo}) |")

    print(f"\n[save] {RESULTS / 'threshold_stats.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
