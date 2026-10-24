"""quantum_bench.py — single-cell benchmark CLI.

One circuit, one decoder, one number — the workflow you want while iterating.
It is deliberately a thin wrapper: the circuits, the decoders and the statistics
all live in ``sweep_bench.py`` and ``qec_metrics.py``, so this CLI cannot drift
away from the sweep harness that produces the numbers in ``results/`` and in
``paper/main.tex``.

What it reports (for the classical decoders)
--------------------------------------------
* total and per-round logical error rate, with a 95 % Wilson interval;
* observed errors and shot count;
* decode wall-clock time and amortised throughput.

What it refuses to report
-------------------------
An LER for the NVIDIA Ising pre-decoder. Its checkpoints are gated and the
official pipeline consumes in-memory syndromes from its own datapipe, so a
hand-rolled ``preprocess -> forward -> postprocess`` here would produce numbers
that are not the published protocol. ``--decoder ising`` explains exactly what
to run instead; it never emits a synthetic value.

Usage
-----
    python scripts/quantum_bench.py --code surface_code --distance 5 --shots 20000 --save

    python scripts/quantum_bench.py --code color_code --decoder chromobius \\
        --nvidia-code-dir /path/to/ising-decoding/code --distance 5 --shots 20000

    python scripts/quantum_bench.py --self-test
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qec_metrics import RESULTS, environment_fingerprint, write_json  # noqa: E402
from sweep_bench import run_cell  # noqa: E402

try:
    import stim
except ImportError:  # pragma: no cover
    stim = None


# ---------------------------------------------------------------------------
# The one decoder this repository does not wire
# ---------------------------------------------------------------------------


_ISING_INSTRUCTIONS = """\
[ising] Not wired, by design — no synthetic LER is reported.

The NVIDIA Ising 3D-CNN pre-decoders are gated on Hugging Face and the official
pipeline does not consume a bare syndrome tensor: its datapipe generates
syndromes in memory, the colour code needs a precomputed augmented-DEM bundle,
and the residual is decoded by Chromobius (colour) or PyMatching (surface).

Correct procedure (GPU host, per bench_official/README_RUN.md):
  1) accept the terms on each model page, e.g.
       https://huggingface.co/nvidia/Ising-Decoder-ColorCode-1-Fast
  2) create a Read token: https://huggingface.co/settings/tokens
  3) export HF_TOKEN=hf_xxxxxxxx
  4) clone https://github.com/NVIDIA/ising-decoding and run
       bash bench_official/run_bench.sh all
  5) python bench_official/extract_metrics.py   # writes results/benchmark_*.json

This keeps the AI-side numbers traceable to NVIDIA's own pipeline instead of a
look-alike re-implementation.
"""


def _check_ising_dependencies() -> dict:
    """Report what is / is not available, so the message above is actionable."""
    status = {}
    for name in ("torch", "huggingface_hub"):
        try:
            mod = __import__(name)
            status[name] = getattr(mod, "__version__", "installed")
        except Exception:
            status[name] = None
    status["HF_TOKEN"] = "set" if os.environ.get("HF_TOKEN") else None
    return status


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _self_test() -> None:
    """Tiny deterministic run to prove the stim + PyMatching path works."""
    if stim is None:
        raise SystemExit("[deps] stim not installed: pip install stim")
    row = run_cell(
        code="surface_code", decoder_name="pymatching", distance=3, p=0.01,
        rounds=3, basis="Z", shots=200, seed=42, nvidia_code_dir=None,
    )
    print(json.dumps(row, indent=2, ensure_ascii=False))
    if not (0.0 <= row["ler_total"] <= 1.0):
        raise SystemExit("[self-test] implausible LER -- pipeline is broken")


def main() -> int:
    p = argparse.ArgumentParser(description="Single-cell QEC decoding benchmark")
    p.add_argument("--code", choices=["surface_code", "color_code"], default="surface_code")
    p.add_argument("--decoder", choices=["pymatching", "chromobius", "ising"], default="pymatching")
    p.add_argument("--distance", type=int, default=3)
    p.add_argument("--rounds", type=int, default=None, help="syndrome rounds (default: see --rounds-mult)")
    p.add_argument("--rounds-mult", type=int, default=None,
                   help="rounds = mult * d (default 1 for surface_code, 4 for color_code)")
    p.add_argument("--shots", type=int, default=20000)
    p.add_argument("--noise", type=float, default=0.003, help="physical error rate p")
    p.add_argument("--basis", choices=["X", "Z"], default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--nvidia-code-dir", default=os.environ.get("NV_ISING_CODECODE_DIR"))
    p.add_argument("--save", action="store_true", help="write results/bench_<code>_d<d>.json")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        _self_test()
        return 0

    if stim is None:
        raise SystemExit("[deps] stim not installed: pip install stim")

    if args.decoder == "ising":
        print(_ISING_INSTRUCTIONS)
        print("[ising] dependency status: " + json.dumps(_check_ising_dependencies()))
        return 2

    basis = args.basis or ("X" if args.code == "color_code" else "Z")
    rounds_mult = args.rounds_mult if args.rounds_mult is not None else (4 if args.code == "color_code" else 1)
    rounds = args.rounds if args.rounds is not None else rounds_mult * args.distance

    print(f"===== code={args.code} decoder={args.decoder} d={args.distance} "
          f"rounds={rounds} p={args.noise} shots={args.shots} seed={args.seed} =====")
    row = run_cell(
        code=args.code, decoder_name=args.decoder, distance=args.distance, p=args.noise,
        rounds=rounds, basis=basis, shots=args.shots, seed=args.seed,
        nvidia_code_dir=args.nvidia_code_dir,
    )
    row["environment"] = environment_fingerprint()
    print(json.dumps(row, indent=2, ensure_ascii=False))

    if args.save:
        RESULTS.mkdir(exist_ok=True)
        out = RESULTS / f"bench_{args.code}_d{args.distance}.json"
        write_json(out, {"meta": vars(args), "result": row})
        print(f"[save] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
