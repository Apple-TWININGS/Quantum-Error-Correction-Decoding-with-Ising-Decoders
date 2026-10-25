"""nv_parse_color.py — turn the colour-code inference JSON into one result row.

The colour path writes `<repo>/outputs/<exp_tag>/inference_results.json` with, per basis,
`logical_errors` (pre-decoder + Chromobius), `chromobius_errors` (Chromobius alone), the shot
count, and a `chromobius_timing` block. This script computes the ratio, Wilson intervals, a
two-proportion test on the pooled counts, and keeps the two useful timing numbers.

Usage:
    python scripts/nv_parse_color.py --results-json outputs/color_d9_200k/inference_results.json \
        --label color-d9-200k-gpu --distance 9 --shots 200000 \
        --checkpoint "ColorCode-1-Fast model B (R=13)" --out results/nv_color_ai.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qec_metrics import RESULTS, wilson_ci, write_json  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-json", required=True)
    ap.add_argument("--out", default=str(RESULTS / "nv_color_ai.json"))
    ap.add_argument("--label", required=True)
    ap.add_argument("--distance", type=int, required=True)
    ap.add_argument("--shots", type=int, required=True)
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    payload = json.loads(Path(args.results_json).read_text(encoding="utf-8"))
    bases = [b for b in ("X", "Z") if b in payload]
    if not bases:
        raise SystemExit(f"no per-basis rows in {args.results_json}")

    rows = {}
    for b in bases:
        entry = payload[b]
        shots = int(entry.get("num_shots", args.shots))
        pre = int(entry["logical_errors"])
        base = int(entry["chromobius_errors"])
        lo_b, hi_b = wilson_ci(base, shots)
        lo_p, hi_p = wilson_ci(pre, shots)
        timing = entry.get("chromobius_timing", {}) or {}
        rows[b] = {
            "shots": shots,
            "errors_predecoded": pre,
            "errors_baseline": base,
            "ler_predecoded": pre / shots,
            "ler_baseline": base / shots,
            "ratio_baseline_over_predecoded": (base / pre) if pre else None,
            "base_ci95": [lo_b, hi_b],
            "after_ci95": [lo_p, hi_p],
            "density_reduction_pct": timing.get("density_reduction_pct"),
            "decode_speedup": timing.get("total_speedup"),
            "single_shot_speedup": (timing.get("single_shot_latency") or {}).get("speedup"),
            "baseline_us_per_round": timing.get("baseline_decode_time_us_per_round"),
            "predecoder_us_per_round": timing.get("predecoder_decode_time_us_per_round"),
        }

    shots_total = sum(r["shots"] for r in rows.values())
    pre_total = sum(r["errors_predecoded"] for r in rows.values())
    base_total = sum(r["errors_baseline"] for r in rows.values())
    p_base, p_pre = base_total / shots_total, pre_total / shots_total
    p_pool = (base_total + pre_total) / (2 * shots_total)
    se = (p_pool * (1 - p_pool) * (2 / shots_total)) ** 0.5
    z = (p_base - p_pre) / se if se > 0 else 0.0
    p_value = math.erfc(abs(z) / math.sqrt(2))
    lo_b, hi_b = wilson_ci(base_total, shots_total)
    lo_p, hi_p = wilson_ci(pre_total, shots_total)

    aggregate = {
        "bases": list(rows),
        "shots_total": shots_total,
        "errors_baseline": base_total,
        "errors_predecoded": pre_total,
        "ler_baseline": p_base,
        "ler_predecoded": p_pre,
        "ratio_baseline_over_predecoded": (p_base / p_pre) if p_pre else None,
        "base_ci95": [lo_b, hi_b],
        "after_ci95": [lo_p, hi_p],
        "z": z,
        "p_value": p_value,
        "significant_at_5pct": bool(p_value < 0.05),
    }

    record = {
        "label": args.label,
        "code": "color",
        "distance": args.distance,
        "shots_per_basis": args.shots,
        "checkpoint": args.checkpoint,
        "notes": args.notes,
        "basis": rows,
        "aggregate": aggregate,
        "source_json": str(args.results_json),
    }

    out = Path(args.out)
    if not out.is_absolute():
        out = RESULTS / out.name
    existing = []
    if out.exists():
        try:
            existing = json.loads(out.read_text(encoding="utf-8"))
        except Exception:
            existing = []
    if not isinstance(existing, list):
        existing = [existing]
    existing = [e for e in existing if e.get("label") != record["label"]]
    existing.append(record)
    write_json(out, existing)

    agg = aggregate
    print(f"{args.label}: Chromobius {agg['errors_baseline']} -> pre-decoded "
          f"{agg['errors_predecoded']} errors in {agg['shots_total']} shots, "
          f"ratio {agg['ratio_baseline_over_predecoded']:.2f}, "
          f"z={agg['z']:.2f}, p={agg['p_value']:.3g}")
    for b, row in rows.items():
        print(f"  {b}: {row['ler_baseline']:.5f} -> {row['ler_predecoded']:.5f} "
              f"({row['ratio_baseline_over_predecoded']:.2f}x), "
              f"density -{row['density_reduction_pct']:.1f}%, "
              f"decode speedup {row['decode_speedup']:.2f}x")
    print(f"[save] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
