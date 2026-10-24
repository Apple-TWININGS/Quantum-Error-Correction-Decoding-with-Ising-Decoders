"""bench_latency.py — single-shot (batch size 1) decode latency distribution.

Why this exists
---------------
A real-time QEC decoder has to return a correction *inside* the control loop:
roughly 1 us for superconducting transmon cycles, and the budget shrinks as the
code grows. Reporting only "decodes/s" hides the tail: a decoder that averages
2 us but has a 40 us p99 breaks a 1 us loop every hundredth cycle. So this
script times **individual** ``decode`` calls on the CPU and reports the full
percentile ladder, plus the amortised batch throughput for comparison.

What is measured
----------------
* ``surface_code`` + ``pymatching`` (sparse Blossom, MWPM) for d = 3..9
* ``color_code``  + ``chromobius`` for d = 5..11  (needs the NVIDIA generator)

Both are the *classical global decoders* that an AI pre-decoder would sit in
front of, so these numbers are exactly the "budget" the pre-decoder has to eat
into — the motivation for this project.

Honesty notes
-------------
* This is a **CPU** measurement on the machine recorded in the output; the
  published NVIDIA figures are GPU numbers and are not comparable.
* Single-shot timing includes Python interpreter overhead, and that overhead is
  not small. At ``d=3`` PyMatching costs 0.62 us per shot when batched but
  ~18 us per individual Python call, so the single-shot ladder for the surface
  code largely measures the interpreter, not the matching. We therefore report
  both: the percentiles bound a *Python-level* control loop, and the amortised
  batch column measures the decoder itself. For Chromobius the two agree to
  within a few percent, because its decode cost dwarfs the call overhead.

Usage
-----
    python scripts/bench_latency.py --distances 3 5 7 9 --shots 1000
    python scripts/bench_latency.py --code color_code --nvidia-code-dir <repo>/code \\
        --distances 5 7 9 11 --shots 1000
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qec_metrics import (  # noqa: E402
    RESULTS,
    environment_fingerprint,
    write_json,
)
from sweep_bench import (  # noqa: E402
    color_code_circuit,
    decode_batch_chromobius,
    make_decoder,
    surface_code_circuit,
)

try:
    import stim  # noqa: F401
except ImportError:  # pragma: no cover
    stim = None

try:
    import pymatching  # noqa: F401
except ImportError:  # pragma: no cover
    pymatching = None


def _percentiles(samples_ns: np.ndarray) -> dict:
    qs = [50, 90, 95, 99, 99.9]
    vals = np.percentile(samples_ns, qs)
    return {f"p{q:g}": float(v) for q, v in zip(qs, vals)}


def time_single_shot(*, code, distance, p, rounds, basis, shots, seed, nvidia_code_dir, warmup=100):
    """Time individual decode calls (batch size 1) and amortised batch decoding."""
    if code == "surface_code":
        circuit = surface_code_circuit(distance, rounds, p, basis)
        decoder = make_decoder(circuit, "pymatching")

        def decode_one(dets, obs):
            return np.asarray(decoder.decode(dets))

        def decode_many(dets, obs):
            return np.asarray(decoder.decode_batch(dets))

        decoder_name = "pymatching"
    else:
        circuit = color_code_circuit(distance, rounds, p, basis, nvidia_code_dir)
        decoder = make_decoder(circuit, "chromobius")
        num_obs = int(circuit.num_observables)

        def decode_one(dets, obs):
            packed = np.packbits(np.asarray(dets, dtype=np.uint8)[None, :], axis=1, bitorder="little")
            return np.asarray(decoder.predict_obs_flips_from_dets_bit_packed(packed))

        def decode_many(dets, obs):
            return decode_batch_chromobius(decoder, dets, num_obs)

        decoder_name = "chromobius"

    sampler = circuit.compile_detector_sampler(seed=seed)
    detectors, observables = sampler.sample(shots, separate_observables=True)
    detectors = np.asarray(detectors, dtype=bool)
    observables = np.asarray(observables, dtype=bool)

    # Warm-up: first-call cost (allocator, caches, JIT of internal matchers)
    # must not be charged to the tail we report.
    for i in range(min(warmup, shots)):
        decode_one(detectors[i], observables[i])

    samples = np.empty(shots, dtype=np.int64)
    for i in range(shots):
        dets = detectors[i]
        t0 = time.perf_counter_ns()
        decode_one(dets, observables[i])
        samples[i] = time.perf_counter_ns() - t0

    # Amortised batch cost: what a batched service would pay per shot.
    t0 = time.perf_counter()
    preds = decode_many(detectors, observables)
    batch_s = time.perf_counter() - t0

    preds = np.asarray(preds).reshape(shots, -1) != 0
    obs = observables.reshape(shots, -1)
    num_errors = int(np.any(preds != obs, axis=1).sum())

    return {
        "code": code,
        "decoder": decoder_name,
        "distance": int(distance),
        "p": float(p),
        "n_rounds": int(rounds),
        "basis": basis.upper(),
        "shots": int(shots),
        "num_detectors": int(circuit.num_detectors),
        "num_errors": num_errors,
        "single_shot_ns": {**_percentiles(samples), "mean": float(samples.mean())},
        "batch_ns_per_shot": float(batch_s / shots * 1e9),
        "batch_decodes_per_s": float(shots / batch_s),
        "batch_shots": int(shots),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", choices=["surface_code", "color_code"], default="surface_code")
    ap.add_argument("--distances", nargs="+", type=int, default=None)
    ap.add_argument("--p", type=float, default=3e-3)
    ap.add_argument("--shots", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--basis", default=None)
    ap.add_argument("--rounds-mult", type=int, default=None)
    ap.add_argument("--nvidia-code-dir", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if stim is None:
        raise SystemExit("[deps] stim not installed: pip install stim")

    basis = args.basis or ("X" if args.code == "color_code" else "Z")
    rounds_mult = args.rounds_mult if args.rounds_mult is not None else (4 if args.code == "color_code" else 1)
    distances = args.distances or ([5, 7, 9, 11] if args.code == "color_code" else [3, 5, 7, 9])

    out = Path(args.out) if args.out else RESULTS / f"latency_{args.code}.json"
    rows = []
    print(f"# latency code={args.code} basis={basis} p={args.p:.1%} shots={args.shots} "
          f"(single-shot calls, CPU)")
    print("| d | detectors | median us | p95 us | p99 us | mean us | batch ns/shot | batch decodes/s |")
    print("|---|---|---|---|---|---|---|---|")
    for d in distances:
        row = time_single_shot(
            code=args.code,
            distance=d,
            p=args.p,
            rounds=rounds_mult * d,
            basis=basis,
            shots=args.shots,
            seed=args.seed,
            nvidia_code_dir=args.nvidia_code_dir,
        )
        rows.append(row)
        s = row["single_shot_ns"]
        print(f"| {d} | {row['num_detectors']} | {s['p50']/1000:.3f} | {s['p95']/1000:.3f} | "
              f"{s['p99']/1000:.3f} | {s['mean']/1000:.3f} | {row['batch_ns_per_shot']:.1f} | "
              f"{row['batch_decodes_per_s']:.0f} |")
        sys.stdout.flush()

    payload = {
        "environment": environment_fingerprint(),
        "config": {
            "code": args.code,
            "p": args.p,
            "shots": args.shots,
            "seed": args.seed,
            "basis": basis.upper(),
            "rounds_mult": rounds_mult,
            "timing": "perf_counter_ns around individual decode calls, batch size 1",
        },
        "rows": rows,
    }
    write_json(out, payload)
    print(f"\n[save] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
