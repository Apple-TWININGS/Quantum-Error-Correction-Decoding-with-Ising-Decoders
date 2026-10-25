"""nv_check_baseline.py — the plumbing check behind Section 4.6.

Claim under test
----------------
The vendor pipeline's `pymatching_only` column must reproduce the failure counts that
`nv_make_samples.py` obtained with plain PyMatching on the **same** `.dets` files. If it
does, the pipeline is reading our samples rather than quietly regenerating its own data —
which is the premise of every AI-side statement in the paper.

What this is, and is not
------------------------
It is a **plumbing** check on identical inputs, not a physics check: both sides decode
the same detector samples of the same circuit, so the noise model cancels out. (Both also
use the vendor's 25-parameter model, not the uniform four-knob convention of the sweep
section; the two conventions are not comparable and this script does not compare them.)

The comparison is on integer failure counts, not on rounded rates, and each side is
reported with a Wilson interval so a reader can check the arithmetic.

Usage
-----
    python scripts/nv_check_baseline.py \
        --local results/nv_local_baseline.json \
        --pipeline-log results/nv_inference_d9_baseline.log \
        --distance 9 --shots 20000 --out results/nv_baseline_check.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qec_metrics import RESULTS, wilson_ci, write_json  # noqa: E402

LER_RE = re.compile(r"LER\s*-\s*(X|Z|Avg)\s*(?:basis)?\s*:\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)")


def read_text_any(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8", "utf-16", "utf-16-le", "latin-1"):
        try:
            return raw.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    raise SystemExit(f"could not decode {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--local", default=str(RESULTS / "nv_local_baseline.json"))
    ap.add_argument("--pipeline-log", required=True)
    ap.add_argument("--distance", type=int, default=9)
    ap.add_argument("--shots", type=int, default=20000)
    ap.add_argument("--out", default=str(RESULTS / "nv_baseline_check.json"))
    args = ap.parse_args()

    local = json.loads(Path(args.local).read_text(encoding="utf-8"))
    local_by_basis = {e["basis"]: e for e in local
                      if e["distance"] == args.distance and e["shots"] == args.shots}

    text = read_text_any(Path(args.pipeline_log))
    pipeline = {}
    for match in LER_RE.finditer(text):
        kind = match.group(1)
        if kind in ("X", "Z"):
            pipeline[kind] = float(match.group(2))  # baseline column (before pre-decoder)

    if not pipeline:
        raise SystemExit(f"no LER table in {args.pipeline_log}")

    rows = []
    agree = True
    for basis in ("X", "Z"):
        if basis not in pipeline or basis not in local_by_basis:
            continue
        local_errors = int(local_by_basis[basis]["errors"])
        pipeline_errors = round(pipeline[basis] * args.shots)
        lo_l, hi_l = wilson_ci(local_errors, args.shots)
        lo_p, hi_p = wilson_ci(pipeline_errors, args.shots)
        same = local_errors == pipeline_errors
        agree = agree and same
        rows.append({
            "basis": basis,
            "shots": args.shots,
            "local_errors": local_errors,
            "pipeline_errors": pipeline_errors,
            "agree": same,
            "local_ci95": [lo_l, hi_l],
            "pipeline_ci95": [lo_p, hi_p],
            "local_rate": local_errors / args.shots,
            "pipeline_rate": pipeline[basis],
        })

    payload = {
        "distance": args.distance,
        "shots": args.shots,
        "noise_model": local_by_basis.get("X", {}).get("noise_model"),
        "what_is_compared": ("integer failure counts from plain PyMatching on the .dets written by "
                             "nv_make_samples.py vs the vendor pipeline's pymatching_only column "
                             "on the same directory"),
        "not_compared_to": ("the uniform four-knob convention of scripts/sweep_bench.py -- the two "
                            "noise models are different and their LERs are not comparable"),
        "rows": rows,
        "all_agree": agree,
        "pipeline_log": str(args.pipeline_log),
    }
    write_json(Path(args.out), payload)

    print(f"| basis | local errors | pipeline errors | shots | agree | 95% CI (local) |")
    print("|---|---|---|---|---|---|")
    for row in rows:
        lo, hi = row["local_ci95"]
        print(f"| {row['basis']} | {row['local_errors']} | {row['pipeline_errors']} | "
              f"{row['shots']} | {row['agree']} | [{lo:.5f}, {hi:.5f}] |")
    print(f"\nall_agree = {agree} -> {args.out}")
    return 0 if agree else 1


if __name__ == "__main__":
    raise SystemExit(main())
