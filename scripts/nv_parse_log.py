"""nv_parse_log.py — turn NVIDIA's inference log into a machine-readable result row.

The official pipeline prints its comparison table to stdout and returns nothing, so the
numbers have to be read back from the log. This parser does that, reconstructs the error
counts from ``LER x shots`` (the printed rate is a ratio of two integers, so the
reconstruction is exact whenever the multiplication lands on an integer), and attaches a
Wilson interval so the AI-side numbers get the same statistical treatment as the rest of
this repository.

Usage
-----
    python scripts/nv_parse_log.py --log results/nv_inference_d9_fast.log \\
        --out results/nv_ai_side.json --label "d=9 Fast" --checkpoint <name> --shots 20000
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qec_metrics import RESULTS, wilson_ci, write_json  # noqa: E402

LER_RE = re.compile(
    r"LER\s*-\s*(X|Z|Avg)\s*(?:basis)?\s*:\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)")
MODEL_RE = re.compile(r"model_id:\s*(\S+)")
PARAMS_RE = re.compile(r"parameters:\s*([0-9,]+)")
D_RE = re.compile(r"d=(\d+),\s*n_rounds=(\d+)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--decode-mode", default="ising_decoding_pymatching")
    ap.add_argument("--shots", type=int, required=True, help="shots per basis")
    ap.add_argument("--distance", type=int, default=None)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--notes", default=None)
    args = ap.parse_args()

    raw = Path(args.log).read_bytes()
    # PowerShell's Tee-Object writes UTF-16LE on this platform; be explicit about trying.
    text = None
    for encoding in ("utf-8", "utf-16", "utf-16-le", "latin-1"):
        try:
            text = raw.decode(encoding)
            break
        except (UnicodeDecodeError, LookupError):
            continue
    if text is None:
        raise SystemExit(f"could not decode {args.log}")

    rows = {}
    for match in LER_RE.finditer(text):
        kind, base, after = match.group(1), float(match.group(2)), float(match.group(3))
        rows[kind] = {"ler_baseline": base, "ler_predecoded": after,
                      "ratio": (base / after) if after > 0 else None,
                      "improvement_factor": (after / base) if base > 0 else None}

    if not rows:
        raise SystemExit(f"no LER table found in {args.log}")

    d_match = D_RE.search(text)
    model_match = MODEL_RE.search(text)
    params_match = PARAMS_RE.search(text)

    def enrich(kind: str, base: float, after: float) -> dict:
        # Reconstruct counts; the pipeline only prints rates.
        n_base = round(base * args.shots)
        n_after = round(after * args.shots)
        lo_b, hi_b = wilson_ci(n_base, args.shots)
        lo_a, hi_a = wilson_ci(n_after, args.shots)
        return {
            "ler_baseline": base, "ler_predecoded": after,
            "errors_baseline": n_base, "errors_predecoded": n_after,
            "base_ci95": [lo_b, hi_b], "after_ci95": [lo_a, hi_a],
            "ratio_baseline_over_predecoded": (base / after) if after > 0 else None,
        }

    basis_rows = {kind: enrich(kind, r["ler_baseline"], r["ler_predecoded"])
                  for kind, r in rows.items()}

    # Aggregate over the bases present, then test on the *counts*. Overlapping Wilson
    # intervals are a weak criterion here, so the paper quotes the two-proportion z-test.
    pooled_basis = [k for k in ("X", "Z") if k in basis_rows]
    aggregate = None
    if pooled_basis:
        n_shots_total = args.shots * len(pooled_basis)
        err_base = sum(basis_rows[k]["errors_baseline"] for k in pooled_basis)
        err_after = sum(basis_rows[k]["errors_predecoded"] for k in pooled_basis)
        p_base, p_after = err_base / n_shots_total, err_after / n_shots_total
        p_pool = (err_base + err_after) / (2 * n_shots_total)
        se = (p_pool * (1 - p_pool) * (2 / n_shots_total)) ** 0.5
        z = (p_base - p_after) / se if se > 0 else 0.0
        p_value = math.erfc(abs(z) / math.sqrt(2))
        lo_b, hi_b = wilson_ci(err_base, n_shots_total)
        lo_a, hi_a = wilson_ci(err_after, n_shots_total)
        aggregate = {
            "bases": pooled_basis,
            "shots_total": n_shots_total,
            "errors_baseline": err_base,
            "errors_predecoded": err_after,
            "ler_baseline": p_base,
            "ler_predecoded": p_after,
            "ratio_baseline_over_predecoded": (p_base / p_after) if p_after > 0 else None,
            "base_ci95": [lo_b, hi_b],
            "after_ci95": [lo_a, hi_a],
            "z": z,
            "p_value": p_value,
            "significant_at_5pct": bool(p_value < 0.05),
        }

    payload = {
        "label": args.label,
        "checkpoint": args.checkpoint,
        "decode_mode": args.decode_mode,
        "distance": args.distance if args.distance is not None else (int(d_match.group(1)) if d_match else None),
        "rounds": args.rounds if args.rounds is not None else (int(d_match.group(2)) if d_match else None),
        "shots_per_basis": args.shots,
        "model_id_reported_by_pipeline": model_match.group(1) if model_match else None,
        "parameters_reported_by_pipeline": int(params_match.group(1).replace(",", "")) if params_match else None,
        "notes": args.notes,
        "basis": basis_rows,
        "aggregate": aggregate,
        "source_log": str(Path(args.log)),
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
    existing = [e for e in existing if e.get("label") != payload["label"]]
    existing.append(payload)
    write_json(out, existing)

    print(f"| {'basis':4s} | errors base | errors after | shots | LER base | LER after | ratio |")
    print("|---|---|---|---|---|---|---|")
    for kind, row in payload["basis"].items():
        print(f"| {kind:4s} | {row['errors_baseline']} | {row['errors_predecoded']} | "
              f"{args.shots} | {row['ler_baseline']:.6f} | {row['ler_predecoded']:.6f} | "
              f"{row['ratio_baseline_over_predecoded']:.3f} |")
    if aggregate:
        agg = aggregate
        print(f"\naggregate over {agg['bases']}: {agg['errors_baseline']} -> "
              f"{agg['errors_predecoded']} errors in {agg['shots_total']} shots, "
              f"ratio {agg['ratio_baseline_over_predecoded']:.3f}, "
              f"two-proportion z={agg['z']:.2f}, p={agg['p_value']:.3g} "
              f"({'significant' if agg['significant_at_5pct'] else 'not significant'} at 5%)")
    print(f"[save] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
