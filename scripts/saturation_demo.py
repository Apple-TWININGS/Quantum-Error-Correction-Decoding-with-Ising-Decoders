"""saturation_demo.py — the counterexample behind the "saturation trap".

`qec_metrics.ler_per_round` converts a per-shot rate with 1 - (1 - p_total)^(1/rounds). That is
correct arithmetic, and it is wrong as a *comparison* tool once the per-shot rate is large: the
conversion is nonlinear, so cells with different `rounds` (= different `d`) are no longer ranked the
same way as by the raw per-shot rate.

This script scans the measured surface-code sweep for a place where the two rankings disagree, and
writes the table used by README.md / results/SOURCES and by the paper (generated, never hand-typed).

Usage:
    python scripts/saturation_demo.py            # writes results/saturation_trap.md + .json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qec_metrics import RESULTS, wilson_ci, write_json  # noqa: E402


def load_rows() -> list[dict]:
    rows = []
    for path in sorted(RESULTS.glob("sweep_surface_code_pymatching*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> int:
    rows = load_rows()
    by_p: dict[float, dict[int, dict]] = {}
    for row in rows:
        if row.get("code") != "surface_code" or row.get("basis") not in ("X", "Z", None):
            continue
        by_p.setdefault(float(row["p"]), {})[int(row["distance"])] = row

    findings = []
    for p, cells in sorted(by_p.items()):
        ds = sorted(cells)
        if len(ds) < 3:
            continue
        # Rank by the two metrics and look for a disagreement in monotonicity.
        shot = {d: cells[d]["ler_total"] for d in ds}
        rnd = {d: cells[d]["ler_per_round"] for d in ds}
        for a, b in zip(ds, ds[1:]):
            if b - a != 2:
                continue
            shot_drops = shot[b] < shot[a]
            rnd_drops = rnd[b] < rnd[a]
            if shot_drops != rnd_drops:
                findings.append({
                    "p": p,
                    "d_low": a, "d_high": b,
                    "ler_total_low": shot[a], "ler_total_high": shot[b],
                    "ler_per_round_low": rnd[a], "ler_per_round_high": rnd[b],
                    "per_shot_says_better_at": b if shot_drops else a,
                    "per_round_says_better_at": b if rnd_drops else a,
                    "rounds_low": int(cells[a]["n_rounds"]),
                    "rounds_high": int(cells[b]["n_rounds"]),
                    "num_errors_low": cells[a]["num_errors"], "shots_low": cells[a]["shots"],
                    "num_errors_high": cells[b]["num_errors"], "shots_high": cells[b]["shots"],
                })

    payload = {"n_rows_scanned": len(rows), "findings": findings}

    # A single illustrative chain at the highest disagreeing p, for the prose and the LaTeX table.
    example = None
    if findings:
        p_ex = max(f["p"] for f in findings)
        cells = by_p[p_ex]
        chain = [d for d in sorted(cells) if d in (3, 5, 7, 9)]
        example = {
            "p": p_ex,
            "points": [
                {"d": d, "ler_total": cells[d]["ler_total"],
                 "ler_per_round": cells[d]["ler_per_round"],
                 "rounds": int(cells[d]["n_rounds"]),
                 "num_errors": cells[d]["num_errors"], "shots": cells[d]["shots"]}
                for d in chain
            ],
        }
    payload["example"] = example
    write_json(RESULTS / "saturation_trap.json", payload)

    lines = [
        "# The saturation trap, with a measured counterexample",
        "",
        f"Scanned {len(rows)} surface-code rows; {len(findings)} consecutive-distance pair(s) where the",
        "per-round conversion and the raw per-shot rate disagree about which distance is better.",
        "",
        "| p | d → d+2 | per-shot LER (low → high) | per-round LER (low → high) | per-shot says | per-round says |",
        "|---|---|---|---|---|---|",
    ]
    for f in findings:
        lines.append(
            f"| {f['p']:.1%} | {f['d_low']} → {f['d_high']} | "
            f"{f['ler_total_low']:.3e} → {f['ler_total_high']:.3e} | "
            f"{f['ler_per_round_low']:.3e} → {f['ler_per_round_high']:.3e} | "
            f"d={f['per_shot_says_better_at']} better | d={f['per_round_says_better_at']} better |"
        )
    if not findings:
        lines.append("| — | — | — | — | — | — |")
    lines += [
        "",
        "When this shows up, the per-round column is *not* saying the larger code is better; it is",
        "saying that dividing by `rounds` changed the ordering of two heavily-saturated cells. The",
        "harness therefore flags `p >= 2%` rows with a dagger and excludes them from the paper's",
        "threshold and Λ fits, keeping the raw rows for inspection.",
    ]
    (RESULTS / "saturation_trap.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"scanned {len(rows)} rows, found {len(findings)} disagreeing pair(s)")
    for f in findings:
        print(f"  p={f['p']:.3f} d={f['d_low']}->{f['d_high']}: per-shot {f['ler_total_low']:.3e}"
              f"->{f['ler_total_high']:.3e}, per-round {f['ler_per_round_low']:.3e}->{f['ler_per_round_high']:.3e}")
    print(f"[save] {RESULTS / 'saturation_trap.md'}")
    print(f"[save] {RESULTS / 'saturation_trap.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
