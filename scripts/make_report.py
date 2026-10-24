"""make_report.py — auto-generate the Markdown measurement tables in ``results/``.

``results/RESULTS.md`` is narrative and must stay hand-editable, but the numbers
inside it must never be retyped from a terminal scrollback. This script writes
``results/measured_tables.md`` (pure tables, regenerated on demand) plus a
``results/headline.txt`` summary, both derived exclusively from the raw
measurement rows. RESULTS.md quotes the headline block verbatim and links to the
table file.

Usage
-----
    python scripts/make_report.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from qec_metrics import RESULTS, read_jsonl

SURFACE = RESULTS / "sweep_surface_code_pymatching.jsonl"
SURFACE_HIGH = RESULTS / "sweep_surface_code_pymatching_highp.jsonl"
SURFACE_X = RESULTS / "sweep_surface_code_pymatching_x.jsonl"
COLOR = RESULTS / "sweep_color_code_chromobius.jsonl"
COLOR_Z = RESULTS / "sweep_color_code_chromobius_z.jsonl"
SEEDS = [RESULTS / "seedcheck_surface.jsonl", RESULTS / "seedcheck_color.jsonl"]
LATENCY = [RESULTS / "latency_surface_code.json", RESULTS / "latency_color_code.json"]


def sci(v: float, digits: int = 2) -> str:
    if v is None or not np.isfinite(v):
        return "--"
    if v == 0:
        return "0"
    exp = int(np.floor(np.log10(abs(v))))
    mant = v / (10.0 ** exp)
    return f"{mant:.{digits}f}e{exp}"


def ci(ci_pair) -> str:
    if not ci_pair:
        return "--"
    return f"[{sci(ci_pair[0])}, {sci(ci_pair[1])}]"


def grid(rows) -> dict:
    out = defaultdict(dict)
    for r in rows:
        out[round(float(r["p"]), 8)][int(r["distance"])] = r
    return {p: dict(sorted(v.items())) for p, v in sorted(out.items())}


def main() -> int:
    surface = read_jsonl(SURFACE) + read_jsonl(SURFACE_HIGH)
    color = read_jsonl(COLOR)
    lines: list[str] = []
    headline: list[str] = []

    import nvidia_oracle

    # ---------------- surface ----------------
    if surface:
        g = grid(surface)
        ps = sorted(g)
        ds = sorted({d for cells in g.values() for d in cells})
        lines += ["## Surface code (PyMatching, memory Z, rounds = d, 20 000 shots, seed 42)", "",
                  "LER per round; bracket = 95% Wilson interval. Full grid:", "",
                  "| p | " + " | ".join(f"d={d}" for d in ds) + " |",
                  "|---|" + "|".join("---" for _ in ds) + "|"]
        for p in ps:
            cells = [g[p].get(d) for d in ds]
            row = [f"{100*p:.1f}%"]
            for c in cells:
                row.append(f"**{sci(c['ler_per_round'])}** {ci(c['ler_per_round_ci95'])}" if c else "--")
            lines.append("| " + " | ".join(row) + " |")
        lines += ["",
                  "> **Caveat.** For `p >= 2%` the total failure probability reaches 0.4-0.6, where the "
                  "per-round conversion `1-(1-p)^(1/r)` saturates and no longer ranks distances "
                  "correctly (a larger distance can then appear *better*). Those rows are recorded "
                  "for completeness and excluded from every threshold statement.", ""]

        # threshold crossing: use the fitted crossing when available
        ts_path = RESULTS / "threshold_stats.json"
        if ts_path.exists():
            ts = json.loads(ts_path.read_text(encoding="utf-8"))
            cross = ts.get("crossings", {}).get("3-9")
            if cross and cross.get("point"):
                headline.append(
                    f"surface threshold (fitted crossing d=3 vs d=9): "
                    f"{100*cross['point']:.2f}% "
                    f"[{100*cross['ci95'][0]:.2f}%, {100*cross['ci95'][1]:.2f}%]")
        else:
            prev = None
            for p in ps:
                a, b = g[p].get(ds[0]), g[p].get(ds[-1])
                if not a or not b:
                    continue
                better = b["ler_per_round"] < a["ler_per_round"]
                if prev and better != prev[0]:
                    headline.append(f"surface threshold (grid crossing): between "
                                    f"{100*prev[1]:.1f}% and {100*p:.1f}%")
                    break
                prev = (better, p)

        for d in ds:
            p = 3e-3
            c = g.get(round(p, 8), {}).get(d)
            if c:
                headline.append(f"surface LER/round at p=0.3%, d={d}: "
                                f"{sci(c['ler_per_round'])} {ci(c['ler_per_round_ci95'])}")

    # ---------------- colour ----------------
    if color:
        g = grid(color)
        ps = sorted(g)
        ds = sorted({d for cells in g.values() for d in cells})
        lines += ["## Triangular colour code (Chromobius, superdense Si1000, X memory, "
                  "rounds = 4d, 20 000 shots, seed 42)", "",
                  "`ratio` = this work / NVIDIA's plot-extracted published value.", "",
                  "| p | d | rounds | errors/shots | LER/round | ratio |",
                  "|---|---|---|---|---|---|"]
        ratios = defaultdict(list)
        for p in ps:
            for d in ds:
                c = g[p].get(d)
                if not c:
                    continue
                ref = nvidia_oracle.lookup("chromobius", d, p)
                ratio = c["ler_per_round"] / ref if ref else None
                if ratio:
                    ratios[p].append(ratio)
                ratio_txt = f"{ratio:.2f}" if ratio else "--"
                lines.append(f"| {100*p:.1f}% | {d} | {c['n_rounds']} | "
                             f"{c['num_errors']}/{c['shots']} | {sci(c['ler_per_round'])} | "
                             f"{ratio_txt} |")
        lines.append("")
        for p in sorted(ratios):
            headline.append(f"colour ours/published at p={100*p:.1f}%: "
                            f"mean {np.mean(ratios[p]):.2f} "
                            f"(min {np.min(ratios[p]):.2f}, max {np.max(ratios[p]):.2f})")

    # ---------------- colour-code offset attribution ----------------
    fault_path = RESULTS / "color_fault_test.json"
    if fault_path.exists():
        fault = json.loads(fault_path.read_text(encoding="utf-8"))
        rows = fault.get("fault_injection", [])
        if rows:
            dem = np.mean([r["dem_total_ratio"] for r in rows if r.get("dem_total_ratio")])
            dens = [r["density_ratio"] for r in rows if r.get("density_ratio")]
            rejected = all(str(r["chromobius_on_faulted_dem"]).startswith("rejected") for r in rows)
            lines += ["## Colour-code offset attribution (fault injection)", "",
                      "Re-inserting the documented post-MR $2p$ fault:", "",
                      f"- detector-error-model weight ratio: **{dem:.3f}x** (constant across cells)",
                      f"- syndrome density ratio: **{min(dens):.3f}-{max(dens):.3f}**",
                      f"- Chromobius on the faulted DEM: **{'rejected' if rejected else 'accepted'}**",
                      ""]
            headline.append(f"colour fault injection: DEM x{dem:.2f}, density "
                            f"x{min(dens):.2f}-{max(dens):.2f}, chromobius "
                            f"{'rejected' if rejected else 'accepted'}")
        ks = [info["k_mean_interpolated"] for info in fault.get("effective_p_shift", {}).values()
              if info.get("k_mean_interpolated")]
        if ks:
            headline.append(f"colour effective p shift: k = {min(ks):.2f}-{max(ks):.2f}")

    # ---------------- toy pre-decoder ----------------
    for d in (3, 5, 7):
        toy_path = RESULTS / f"toy_precoder_d{d}.json"
        if not toy_path.exists():
            continue
        payload = json.loads(toy_path.read_text(encoding="utf-8"))
        headline.append(
            f"toy pre-decoder d={d}: MWPM {sci(payload['plain_mwpm']['ler_per_round'])} vs "
            f"toy+MWPM {sci(payload['toy_precoder_plus_mwpm']['ler_per_round'])}, "
            f"residual density {payload['syndrome_density']['original']:.3f}->"
            f"{payload['syndrome_density']['residual']:.3f}")

    # ---------------- latency ----------------
    for path in LATENCY:
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload.get("rows", [])
        if not rows:
            continue
        title = "Surface code / PyMatching" if "surface" in path.name else "Colour code / Chromobius"
        reps = payload.get("config", {}).get("reps", "?")
        lines += [f"## Latency — {title} ({reps} timing repetitions, batch size 1, one CPU core, "
                  f"p = 0.3%)", "",
                  "| d | detectors | median us (range) | p99 us (range) | t(1) us | amortised us/shot |",
                  "|---|---|---|---|---|---|"]
        for r in rows:
            s = r["single_shot_ns"]
            lines.append(
                f"| {r['distance']} | {r['num_detectors']} | "
                f"{s['p50_median']/1000:.2f} ({s['p50_min']/1000:.2f}-{s['p50_max']/1000:.2f}) | "
                f"{s['p99_median']/1000:.2f} ({s['p99_min']/1000:.2f}-{s['p99_max']/1000:.2f}) | "
                f"{r['call_cost_ns_t1']/1000:.2f} | {r['batch_ns_per_shot_at_largest']/1000:.2f} |")
            headline.append(
                f"{title} d={r['distance']}: median {s['p50_median']/1000:.2f} us "
                f"(range {s['p50_min']/1000:.2f}-{s['p50_max']/1000:.2f}), "
                f"amortised {r['batch_ns_per_shot_at_largest']/1000:.2f} us/shot")
        lines.append("")

    # ---------------- seeds ----------------
    seed_rows = []
    for path in SEEDS:
        seed_rows += read_jsonl(path)
    if seed_rows:
        by = defaultdict(list)
        for r in seed_rows:
            by[(r["code"], r["distance"], round(float(r["p"]), 8))].append(r)
        lines += ["## Seed-to-seed stability (seeds 1, 2, 3; 20 000 shots each)", "",
                  "| code | d | p | LER/round mean | sd | spread | errors |",
                  "|---|---|---|---|---|---|---|"]
        for (code, d, p), rows_ in sorted(by.items()):
            vals = np.array([r["ler_per_round"] for r in rows_], float)
            sd = vals.std(ddof=1) if len(vals) > 1 else 0.0
            lines.append(f"| {code} | {d} | {100*p:.1f}% | {sci(vals.mean())} | {sci(sd)} | "
                         f"{100*sd/vals.mean():.1f}% | {sum(r['num_errors'] for r in rows_)} |")
            headline.append(f"{code} d={d} p={100*p:.1f}%: LER/round {sci(vals.mean())} "
                            f"+- {100*sd/vals.mean():.1f}% over 3 seeds")
        lines.append("")

    (RESULTS / "measured_tables.md").write_text(
        "# Measured tables (auto-generated)\n\n"
        "> Generated by `scripts/make_report.py` from the raw JSONL rows in this directory.\n"
        "> Do not edit by hand; re-run the script instead. Every row carries a seed, a shot\n"
        "> count and an environment fingerprint in the source JSONL.\n\n"
        + "\n".join(lines), encoding="utf-8")
    (RESULTS / "headline.txt").write_text("\n".join(headline) + "\n", encoding="utf-8")
    print(f"[save] {RESULTS / 'measured_tables.md'}")
    print(f"[save] {RESULTS / 'headline.txt'}")
    print("\n".join(headline))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
