"""bench_latency.py — single-shot decode latency, with repetition and decomposition.

Why this is not just "time the decoder"
---------------------------------------
Two mistakes make latency numbers from a laptop untrustworthy, and both were in
the first version of this script:

1. **A single timing run.** Repeated runs of the identical command on the same
   machine differ by several factors depending on power state, background
   activity and CPU frequency scaling. A number without a between-run spread is
   not a measurement, it is an anecdote. This script therefore runs ``--reps``
   independent timing repetitions and reports the median of the per-run
   percentiles together with the observed range.

2. **Conflating fixed and marginal cost.** "Throughput" (per shot, amortised)
   and "latency" (per call) differ by the call overhead, which for a Python API
   can dominate at small distances. Fitting ``t(N) = a + bN`` naively is also
   unsafe: a single large-N point dominates the fit and can produce a
   nonsensical intercept. We therefore *measure* the two endpoints — the cost of
   one call, ``t(1)``, and the amortised cost at the largest batch, ``t(N)/N`` —
   and report their ratio, keeping the raw per-batch numbers in the JSON so the
   decomposition can be checked rather than trusted.

Outputs
-------
``results/latency_surface_code.json`` / ``results/latency_color_code.json`` with,
per distance: per-repetition percentiles, their median and range, bootstrap
intervals from the merged samples, and the batch-size response.

Usage
-----
    python scripts/bench_latency.py --distances 3 5 7 9 --reps 5 --shots 1000
    python scripts/bench_latency.py --code color_code --distances 5 7 9 11 \\
        --reps 3 --shots 500 --nvidia-code-dir <repo>/code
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


def _percentiles(samples_ns: np.ndarray, iters: int = 500, seed: int = 7) -> dict:
    qs = [50, 90, 95, 99]
    vals = np.percentile(samples_ns, qs)
    rng = np.random.default_rng(seed)
    boot = np.empty((iters, len(qs)), dtype=float)
    n = len(samples_ns)
    for i in range(iters):
        boot[i] = np.percentile(samples_ns[rng.integers(0, n, n)], qs)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    out = {}
    for q, v, l, h in zip(qs, vals, lo, hi):
        out[f"p{q:g}"] = float(v)
        out[f"p{q:g}_ci95"] = [float(l), float(h)]
    out["mean"] = float(samples_ns.mean())
    out["n"] = int(n)
    return out


def _summarize_reps(rep_stats: list[dict]) -> dict:
    """Median across repetitions plus the observed range (the honest interval)."""
    out = {}
    for key in ("p50", "p90", "p95", "p99", "mean"):
        vals = np.array([r[key] for r in rep_stats if key in r], dtype=float)
        if len(vals) == 0:
            continue
        out[f"{key}_median"] = float(np.median(vals))
        out[f"{key}_min"] = float(vals.min())
        out[f"{key}_max"] = float(vals.max())
        out[f"{key}_spread_pct"] = float(100 * (vals.max() - vals.min()) / np.median(vals))
    out["reps"] = len(rep_stats)
    return out


def time_single_shot(*, code, distance, p, rounds, basis, shots, seed, nvidia_code_dir,
                     reps: int, warmup: int = 100):
    """Time individual decode calls (batch size 1) over ``reps`` repetitions."""
    if code == "surface_code":
        circuit = surface_code_circuit(distance, rounds, p, basis)
        decoder = make_decoder(circuit, "pymatching")

        def decode_one(dets):
            return np.asarray(decoder.decode(dets))

        def decode_many(dets):
            return np.asarray(decoder.decode_batch(dets))

        decoder_name = "pymatching"
    else:
        circuit = color_code_circuit(distance, rounds, p, basis, nvidia_code_dir)
        decoder = make_decoder(circuit, "chromobius")
        num_obs = int(circuit.num_observables)

        def decode_one(dets):
            packed = np.packbits(np.asarray(dets, dtype=np.uint8)[None, :], axis=1, bitorder="little")
            return np.asarray(decoder.predict_obs_flips_from_dets_bit_packed(packed))

        def decode_many(dets):
            return decode_batch_chromobius(decoder, dets, num_obs)

        decoder_name = "chromobius"

    sampler = circuit.compile_detector_sampler(seed=seed)
    detectors, observables = sampler.sample(shots, separate_observables=True)
    detectors = np.asarray(detectors, dtype=bool)
    observables = np.asarray(observables, dtype=bool)

    for i in range(min(warmup, shots)):
        decode_one(detectors[i])

    rep_stats = []
    for _ in range(reps):
        samples = np.empty(shots, dtype=np.int64)
        for i in range(shots):
            t0 = time.perf_counter_ns()
            decode_one(detectors[i])
            samples[i] = time.perf_counter_ns() - t0
        rep_stats.append(_percentiles(samples))

    merged = _summarize_reps(rep_stats)

    # Batch-size response: measured, not fitted.
    sizes = [s for s in (1, 4, 16, 64, 256, 1024, 4096) if s <= shots]
    if sizes[-1] != shots:
        sizes.append(shots)
    ns_per_call = []
    for N in sizes:
        reps_batch = max(3, min(50, int(2000 / max(N, 1))))
        t0 = time.perf_counter()
        for _ in range(reps_batch):
            decode_many(detectors[:N])
        ns_per_call.append((time.perf_counter() - t0) / reps_batch * 1e9)

    t1 = ns_per_call[sizes.index(1)] if 1 in sizes else float("nan")
    amortised = ns_per_call[-1] / sizes[-1]
    marginal = (ns_per_call[-1] - ns_per_call[-2]) / (sizes[-1] - sizes[-2]) \
        if len(sizes) >= 2 else amortised

    # LER of the same samples, so the file also documents what was decoded.
    preds = np.asarray(decode_many(detectors)).reshape(shots, -1) != 0
    obs = observables.reshape(shots, -1)
    num_errors = int(np.any(preds != obs, axis=1).sum())

    return {
        "code": code,
        "decoder": decoder_name,
        "distance": int(distance),
        "p": float(p),
        "n_rounds": int(rounds),
        "basis": basis.upper(),
        "shots_per_rep": int(shots),
        "num_detectors": int(circuit.num_detectors),
        "num_errors": num_errors,
        "single_shot_ns": merged,
        "per_rep_ns": rep_stats,
        "batch_ns_per_shot_at_largest": float(amortised),
        "batch_sizes": [int(s) for s in sizes],
        "batch_ns_per_call": [float(v) for v in ns_per_call],
        "call_cost_ns_t1": float(t1),
        "marginal_ns_per_shot": float(marginal),
        "amortised_over_call_ratio": float(amortised / merged["p50_median"]) if merged.get("p50_median") else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", choices=["surface_code", "color_code"], default="surface_code")
    ap.add_argument("--distances", nargs="+", type=int, default=None)
    ap.add_argument("--p", type=float, default=3e-3)
    ap.add_argument("--shots", type=int, default=1000, help="timed calls per repetition")
    ap.add_argument("--reps", type=int, default=5, help="independent timing repetitions")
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
    print(f"# latency code={args.code} basis={basis} p={args.p:.1%} "
          f"{args.reps} repetitions x {args.shots} timed calls, CPU")
    print("| d | detectors | median us (range over reps) | p99 us (range) | t(1) us | amortised us/shot |")
    print("|---|---|---|---|---|---|")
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
            reps=args.reps,
        )
        rows.append(row)
        s = row["single_shot_ns"]
        print(f"| {d} | {row['num_detectors']} | "
              f"{s['p50_median']/1000:.2f} ({s['p50_min']/1000:.2f}-{s['p50_max']/1000:.2f}) | "
              f"{s['p99_median']/1000:.2f} ({s['p99_min']/1000:.2f}-{s['p99_max']/1000:.2f}) | "
              f"{row['call_cost_ns_t1']/1000:.2f} | "
              f"{row['batch_ns_per_shot_at_largest']/1000:.2f} |")
        sys.stdout.flush()

    payload = {
        "environment": environment_fingerprint(),
        "config": {
            "code": args.code,
            "p": args.p,
            "shots_per_rep": args.shots,
            "reps": args.reps,
            "seed": args.seed,
            "basis": basis.upper(),
            "rounds_mult": rounds_mult,
            "timing": "perf_counter_ns around individual decode() calls, batch size 1",
            "caveat": "absolute latencies depend on machine state; compare ratios and order of magnitude",
        },
        "rows": rows,
    }
    write_json(out, payload)
    print(f"\n[save] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
