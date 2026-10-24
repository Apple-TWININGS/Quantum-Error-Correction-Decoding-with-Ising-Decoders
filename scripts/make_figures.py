"""make_figures.py — turn the measured JSONL rows into the paper's figures.

Every figure is regenerated from ``results/*.jsonl`` / ``results/*.json`` only;
nothing is hard-coded, so the plots and the numbers in ``results/RESULTS.md``
cannot drift apart. Outputs vector ``.pdf`` (for LaTeX) and ``.png`` (for the
GitHub README).

Also emits ``results/derived_analysis.json`` with the quantities the paper
quotes:

* Lambda — the logical error suppression factor per two units of distance,
  obtained from a least-squares fit of ``log(LER)`` against ``d`` at fixed p;
* the ratio between this repository's Chromobius baseline and NVIDIA's
  plot-extracted published curve (trend reproduction check);
* the median/p99 single-shot decode latency per distance.

Usage
-----
    python scripts/make_figures.py
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import nvidia_oracle  # noqa: E402
from qec_metrics import RESULTS, ROOT, read_jsonl, write_json  # noqa: E402

FIGDIR = ROOT / "paper" / "figures"

SURFACE_JSONL = RESULTS / "sweep_surface_code_pymatching.jsonl"
SURFACE_X_JSONL = RESULTS / "sweep_surface_code_pymatching_x.jsonl"
SURFACE_HIGH_P_JSONL = RESULTS / "sweep_surface_code_pymatching_highp.jsonl"
COLOR_JSONL = RESULTS / "sweep_color_code_chromobius.jsonl"
COLOR_Z_JSONL = RESULTS / "sweep_color_code_chromobius_z.jsonl"
LATENCY_SURFACE = RESULTS / "latency_surface_code.json"
LATENCY_COLOR = RESULTS / "latency_color_code.json"


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 8,
    })


def _save(fig, name: str) -> None:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    # Drop the timestamp/producer metadata so re-running the script produces
    # byte-identical PDFs: a figure that changes on every rebuild for no reason
    # makes "did the numbers change?" impossible to answer with git.
    fixed_meta = {"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None}
    for ext in ("pdf", "png"):
        fig.savefig(FIGDIR / f"{name}.{ext}", bbox_inches="tight",
                    metadata=fixed_meta if ext == "pdf" else None)
    plt.close(fig)
    print(f"[figure] {FIGDIR / name}.pdf")


def _group_by_distance(rows, key="ler_per_round"):
    by_d = defaultdict(list)
    for r in rows:
        by_d[int(r["distance"])].append((float(r["p"]), float(r[key]),
                                         r.get("ler_per_round_ci95")))
    for d in by_d:
        by_d[d].sort()
    return by_d


# ---------------------------------------------------------------------------
# Surface code: threshold plot
# ---------------------------------------------------------------------------


def _plot_ler_series(ax, series, color, marker, label, linestyle="-", hollow=False):
    """Plot (p, ler, ci) points.

    A cell that observed **zero** logical errors has an LER of exactly 0, which
    cannot be drawn on a log axis. Rather than dropping it (hiding a result) or
    plotting it at an arbitrary floor (inventing one), it is drawn as a
    downward marker at the 95% Wilson upper bound, i.e. as an upper limit.
    """
    finite = [(p, ler, ci) for p, ler, ci in series if ler > 0]
    if finite:
        ps = [x[0] for x in finite]
        lers = [x[1] for x in finite]
        lower = [max(x[1] - (x[2][0] if x[2] else x[1]), 1e-12) for x in finite]
        upper = [max((x[2][1] if x[2] else x[1]) - x[1], 1e-12) for x in finite]
        if linestyle != "none":
            # Connect only cells that actually have a measured rate, so the line
            # never appears to interpolate through a zero-error upper limit.
            ax.plot(ps, lers, ls=linestyle, lw=1.0, color=color, alpha=0.9)
        ax.errorbar(ps, lers, yerr=[lower, upper], marker=marker, ms=3.5,
                    linestyle="none", capsize=2, color=color,
                    mfc="none" if hollow else color, label=label)

    zero = [(p, ci) for p, ler, ci in series if ler == 0 and ci and ci[1] > 0]
    for p, ci in zero:
        ax.plot([p], [ci[1]], marker="v", ms=4, mfc="none", mew=1.0, ls="none",
                color=color, alpha=0.9)


def fig_surface_threshold() -> dict:
    rows = read_jsonl(SURFACE_JSONL) + read_jsonl(SURFACE_HIGH_P_JSONL)
    surface_x = read_jsonl(SURFACE_X_JSONL)
    if not rows:
        print("[skip] no surface-code rows")
        return {}

    # Only cells whose total failure probability is small enough for the
    # per-round conversion to remain informative are drawn. Above p ~ 1.5% the
    # total failure probability saturates (approaching 1/2 at the largest d),
    # and p_round = 1-(1-p_total)^(1/r) then stops ranking distances correctly,
    # which would put a misleading "larger d is better" tail on the plot.
    rows = [r for r in rows if r["p"] <= 0.015]
    surface_x = [r for r in surface_x if r["p"] <= 0.015]

    by_d = _group_by_distance(rows)
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    markers = {3: "o", 5: "s", 7: "^", 9: "D", 11: "v", 13: "P"}
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(by_d)))
    for (d, series), color in zip(sorted(by_d.items()), colors):
        _plot_ler_series(ax, series, color, markers.get(d, "o"), f"d = {d}")

    # A basis-X control (memory_x) at d = 5/7, drawn hollow, to show the result
    # is not an artefact of the memory-Z choice.
    if surface_x:
        bx = _group_by_distance(surface_x)
        for (d, series), color in zip(sorted(bx.items()), colors):
            _plot_ler_series(ax, series, color, markers.get(d, "o"),
                             f"d = {d} (X memory)", linestyle="none", hollow=True)

    ax.plot([], [], marker="v", ms=4, mfc="none", mew=1.0, ls="none", color="0.3",
            label="zero errors (95% upper limit)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("physical error rate $p$")
    ax.set_ylabel("logical error rate per round")
    ax.set_title("Rotated surface code, MWPM (PyMatching)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=6.5)
    _save(fig, "fig_surface_threshold")

    return {
        d: [{"p": p, "ler_per_round": ler} for p, ler, _ in series]
        for d, series in by_d.items()
    }


# ---------------------------------------------------------------------------
# Suppression factor Lambda
# ---------------------------------------------------------------------------


def _lambda_fit(points: list[tuple[int, float]]) -> dict | None:
    """Fit log(LER) = a - b*d; Lambda = exp(2*b) (per two distance steps)."""
    pts = [(d, ler) for d, ler in points if ler > 0 and math.isfinite(ler)]
    if len(pts) < 3:
        return None
    xs = np.array([d for d, _ in pts], dtype=float)
    ys = np.array([math.log(ler) for _, ler in pts], dtype=float)
    slope, intercept = np.polyfit(xs, ys, 1)
    ss_res = float(((ys - (slope * xs + intercept)) ** 2).sum())
    ss_tot = float(((ys - ys.mean()) ** 2).sum())
    return {
        "slope_per_distance": float(slope),
        "lambda_per_2_distance": float(math.exp(2.0 * slope)),
        "r_squared": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "distances": [int(d) for d, _ in pts],
    }


def fig_suppression() -> dict:
    """LER vs distance at fixed p (both families) + fitted Lambda annotation."""
    out = {}
    surface = read_jsonl(SURFACE_JSONL) + read_jsonl(SURFACE_HIGH_P_JSONL)
    color = read_jsonl(COLOR_JSONL)
    if not surface and not color:
        return out

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    for ax, rows, title, pset in (
        (axes[0], surface, "Surface code (PyMatching)", [2e-3, 3e-3, 5e-3]),
        (axes[1], color, "Color code (Chromobius)", [1e-3, 2e-3, 3e-3, 4e-3]),
    ):
        if not rows:
            ax.set_visible(False)
            continue
        lut = defaultdict(dict)
        for r in rows:
            lut[round(float(r["p"]), 6)][int(r["distance"])] = float(r["ler_per_round"])
        for p in pset:
            key = round(p, 6)
            if key not in lut:
                continue
            cells = [(d, ler) for d, ler in sorted(lut[key].items()) if ler > 0]
            if not cells:
                continue
            ds = [d for d, _ in cells]
            lers = [ler for _, ler in cells]
            ax.plot(ds, lers, marker="o", ms=3.5, lw=1.1, label=f"p = {p:.1e}")
            fit = _lambda_fit(cells)
            if fit:
                out.setdefault(title, {})[f"{p:g}"] = fit
        ax.set_yscale("log")
        ax.set_xlabel("code distance $d$")
        ax.set_title(title)
        ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=6.5)
    axes[0].set_ylabel("logical error rate per round")
    _save(fig, "fig_distance_suppression")
    return out


# ---------------------------------------------------------------------------
# Color code vs the published curve
# ---------------------------------------------------------------------------


def fig_color_vs_official() -> dict:
    rows = read_jsonl(COLOR_JSONL)
    rows_z = read_jsonl(COLOR_Z_JSONL)
    if not rows:
        print("[skip] no colour-code rows")
        return {}

    by_d = _group_by_distance(rows)
    fig, ax = plt.subplots(figsize=(4.2, 3.3))
    colors = plt.cm.plasma(np.linspace(0.1, 0.75, len(by_d)))
    ratios = {}
    p_lo = min(p for _, series in by_d.items() for p, _, _ in series)
    p_hi = max(p for _, series in by_d.items() for p, _, _ in series)
    for (d, series), color in zip(sorted(by_d.items()), colors):
        _plot_ler_series(ax, series, color, "o", f"this work, d = {d}")

        # NVIDIA's published Chromobius curve for the same cells. Drawn in one
        # neutral style with a single legend entry, so it stays visually
        # subordinate to the measurement it is being compared against. Limited
        # to our own p range: the published curve reaches down to p=1e-4, which
        # would rescale the axes and bury the comparison.
        oracle = [(p, r) for p, r in sorted(nvidia_oracle.ORACLE_CHROMOBIUS.get(d, {}).items())
                  if p_lo * 0.999 <= p <= p_hi * 1.001]
        if oracle:
            ax.plot([p for p, _ in oracle], [r for _, r in oracle], ls="--", lw=0.9,
                    marker="x", ms=3, color="0.35", alpha=0.8,
                    label="NVIDIA published (plot-extracted)" if d == min(by_d) else None)
        for p, ler, _ in series:
            ref = nvidia_oracle.lookup("chromobius", d, p)
            if ref:
                ratios.setdefault(d, []).append(ler / ref)

    if rows_z:
        bz = _group_by_distance(rows_z)
        for (d, series), color in zip(sorted(bz.items()), colors):
            _plot_ler_series(ax, series, color, "s", f"this work, d = {d} (Z memory)",
                             linestyle="none", hollow=True)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([1e-3, 2e-3, 4e-3])
    ax.set_xticklabels(["$10^{-3}$", "$2\\times10^{-3}$", "$4\\times10^{-3}$"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("physical error rate $p$")
    ax.set_ylabel("logical error rate per round")
    ax.set_title("Triangular colour code, Chromobius")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=6)
    _save(fig, "fig_color_vs_official")

    return {
        str(d): {
            "mean_ratio_ours_over_published": float(np.mean(v)),
            "min_ratio": float(np.min(v)),
            "max_ratio": float(np.max(v)),
        }
        for d, v in ratios.items()
    }


# ---------------------------------------------------------------------------
# Latency
# ---------------------------------------------------------------------------


def fig_latency() -> dict:
    files = [(LATENCY_SURFACE, "Surface code / PyMatching", "fig_latency_surface"),
             (LATENCY_COLOR, "Color code / Chromobius", "fig_latency_color")]
    out = {}
    for path, title, name in files:
        if not path.exists():
            print(f"[skip] {path.name} missing")
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload.get("rows", [])
        if not rows:
            continue
        ds = [r["distance"] for r in rows]
        p50 = np.array([r["single_shot_ns"]["p50_median"] / 1000 for r in rows])
        p50_lo = np.array([r["single_shot_ns"]["p50_min"] / 1000 for r in rows])
        p50_hi = np.array([r["single_shot_ns"]["p50_max"] / 1000 for r in rows])
        p95 = np.array([r["single_shot_ns"]["p95_median"] / 1000 for r in rows])
        p99 = np.array([r["single_shot_ns"]["p99_median"] / 1000 for r in rows])
        batch = np.array([r["batch_ns_per_shot_at_largest"] / 1000 for r in rows])

        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        xs = np.arange(len(ds))
        ax.errorbar(xs, p50, yerr=[np.maximum(p50 - p50_lo, 0), np.maximum(p50_hi - p50, 0)],
                    marker="o", ms=4, lw=1.3, capsize=2,
                    label="single-shot median (range over reps)")
        ax.plot(xs, p95, marker="s", ms=4, lw=1.3, label="single-shot p95")
        ax.plot(xs, p99, marker="^", ms=4, lw=1.3, label="single-shot p99")
        ax.plot(xs, batch, marker="D", ms=3.5, lw=1.3, ls="--", label="amortised, per shot")
        ax.axhline(1.0, color="crimson", lw=1.0, ls=":",
                   label="1 $\\mu$s cycle (transmon)")

        ax.set_xticks(xs)
        ax.set_xticklabels([f"d={d}" for d in ds])
        ax.set_yscale("log")
        ax.set_ylabel("decode latency [$\\mu$s]")
        ax.set_title(title + " (CPU, batch 1)")
        ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=6.5)
        _save(fig, name)

        out[path.stem] = {
            "distances": ds,
            "single_shot_median_us": [float(v) for v in p50],
            "single_shot_p95_us": [float(v) for v in p95],
            "single_shot_p99_us": [float(v) for v in p99],
            "amortised_us_per_shot": [float(v) for v in batch],
        }
    return out


def fig_batch_scaling() -> dict:
    """Measured cost of a batched decode call versus batch size.

    The figure deliberately shows the raw points instead of a fitted line: a
    single large-N point can dominate a linear fit and produce a nonsensical
    intercept, so we report the two measured endpoints (one call, and the
    amortised cost at the largest batch) and let the reader see the response.
    """
    panels = [(LATENCY_SURFACE, 5, "Surface code / PyMatching, $d=5$", "fig_batch_surface"),
              (LATENCY_COLOR, 7, "Colour code / Chromobius, $d=7$", "fig_batch_color")]
    out = {}
    for path, pick_d, title, name in panels:
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        row = next((r for r in payload.get("rows", []) if r["distance"] == pick_d), None)
        if not row or "batch_sizes" not in row:
            continue
        N = np.array(row["batch_sizes"], float)
        t = np.array(row["batch_ns_per_call"], float) / 1e3
        amortised = row["batch_ns_per_shot_at_largest"] / 1e3
        t1 = row["call_cost_ns_t1"] / 1e3

        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        ax.plot(N, t, marker="o", ms=4, lw=1.3, label="measured per-call time")
        ax.plot(N, amortised * N, ls="--", lw=1.0,
                label=f"pure decoding: {amortised:.2f} $\\mu$s $\\times$ $N$")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("batch size $N$")
        ax.set_ylabel("time per batched call [$\\mu$s]")
        ax.set_title(title + " (CPU)")
        ax.text(0.03, 0.97,
                f"one call: $t(1)$ = {t1:.2f} $\\mu$s\n"
                f"amortised: {amortised:.2f} $\\mu$s/shot\n"
                f"ratio: {t1/amortised:.0f}$\\times$",
                transform=ax.transAxes, va="top", fontsize=6.5)
        ax.legend(loc="lower right", fontsize=7)
        _save(fig, name)
        out[name] = {"distance": pick_d, "t1_us": t1,
                     "amortised_us_per_shot": amortised,
                     "overhead_ratio": t1 / amortised if amortised else None}
    return out


def main() -> int:
    _style()
    analysis = {
        "source_files": [str(p.relative_to(ROOT)) for p in
                         (SURFACE_JSONL, SURFACE_HIGH_P_JSONL, SURFACE_X_JSONL,
                          COLOR_JSONL, COLOR_Z_JSONL) if p.exists()],
        "surface_threshold": fig_surface_threshold(),
        "lambda": fig_suppression(),
        "color_vs_published": fig_color_vs_official(),
        "latency": fig_latency(),
        "batch_scaling": fig_batch_scaling(),
        "oracle_source": nvidia_oracle.ORACLE_SOURCE,
    }
    write_json(RESULTS / "derived_analysis.json", analysis)
    print(f"[save] {RESULTS / 'derived_analysis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
