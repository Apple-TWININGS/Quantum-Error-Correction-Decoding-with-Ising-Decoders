"""sweep_bench.py — (p, distance) sweep of the *classical* global decoders.

This is the measurement engine behind the numbers reported in ``results/`` and
in ``paper/main.tex``. It answers one question per row: *for this code family,
code distance, physical error rate and decoder, what is the logical error rate
per round, and how long does a decode take?*

What is measured (real, no placeholders)
---------------------------------------
=====================  ===========================================  ==================
code family            circuit source                                global decoder
=====================  ===========================================  ==================
``surface_code``       ``stim.Circuit.generated`` (rotated memory)   ``pymatching``
``color_code``         NVIDIA ``build_color_memory_circuit``          ``chromobius``
=====================  ===========================================  ==================

The pairing is deliberate: the colour code's detector error model is *not* a
matching graph, so PyMatching is the wrong decoder for it and Chromobius is the
decoder NVIDIA's baseline uses. See ``results/RESULTS.md`` section 2b.

What is *not* measured here
---------------------------
The NVIDIA Ising 3D-CNN pre-decoder. Its three public checkpoints are gated
(``HF_TOKEN`` + accepted terms), and the official pipeline consumes in-memory
syndromes from its own datapipe. ``scripts/quantum_bench.py --decoder ising``
therefore refuses to emit an LER instead of inventing one.

Reproducibility
---------------
Every row is written as one JSON line (``--out``), including the environment
fingerprint and the sampler ``seed``. Re-running the same command with the same
``--force`` overwrites; without ``--force`` completed cells are skipped, so an
interrupted sweep resumes instead of silently mixing.

Usage
-----
    # Surface code, rotated memory Z, rounds = d, 20k shots, p in [1e-3, 1e-2]
    python scripts/sweep_bench.py --code surface_code --decoder pymatching \\
        --distances 3 5 7 9 --p-list 1e-3,2e-3,3e-3,4e-3,5e-3,6e-3,8e-3,1e-2

    # Triangular colour code, NVIDIA superdense Si1000 circuit, rounds = 4d
    python scripts/sweep_bench.py --code color_code --decoder chromobius \\
        --nvidia-code-dir /path/to/ising-decoding/code \\
        --distances 5 7 9 --p-list 1e-3,2e-3,3e-3,4e-3 --compare-oracle
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import nvidia_oracle  # noqa: E402
from qec_metrics import (  # noqa: E402
    RESULTS,
    append_jsonl,
    environment_fingerprint,
    read_jsonl,
    reset_file,
    summarize_counts,
    write_json,
)

try:
    import stim
except ImportError:  # pragma: no cover
    stim = None

try:
    import pymatching
except ImportError:  # pragma: no cover
    pymatching = None

try:
    import chromobius
except ImportError:  # pragma: no cover
    chromobius = None


# ---------------------------------------------------------------------------
# Circuits
# ---------------------------------------------------------------------------


def surface_code_circuit(distance: int, rounds: int, p: float, basis: str) -> "stim.Circuit":
    """Rotated surface-code memory circuit with uniform circuit-level depolarizing noise.

    All four stim noise knobs are set to the same ``p``, which is the standard
    "circuit-level depolarizing" convention: every 2-qubit Clifford gets a
    two-qubit depolarizing channel, and reset/measurement/1-qubit faults are
    drawn at the same rate. Under this convention the surface-code threshold is
    ≈0.5-0.7 %, i.e. inside the swept range, so the sweep actually crosses it.
    """
    kind = "surface_code:rotated_memory_x" if basis.upper() == "X" else "surface_code:rotated_memory_z"
    return stim.Circuit.generated(
        kind,
        distance=int(distance),
        rounds=int(rounds),
        after_clifford_depolarization=float(p),
        before_round_data_depolarization=float(p),
        before_measure_flip_probability=float(p),
        after_reset_flip_probability=float(p),
    )


def color_code_circuit(
    distance: int, rounds: int, p: float, basis: str, nvidia_code_dir: str
) -> "stim.Circuit":
    """Triangular colour-code memory circuit from NVIDIA's validated generator.

    Why not ``stim``'s built-in ``color_code:memory_xyz``: Chromobius requires a
    fourth detector coordinate encoding (basis, colour) with
    RedX=0..BlueZ=5, while stim's native colour-code circuit emits only
    ``(x, y, t)``. The colour is not recoverable from the layout by any clean
    arithmetic rule (measured: 9 detectors and 3 distinct (x, y) sites at d=3,
    (x+y)%3 splits 6/3, (x-y)%3 yields only 2 classes), so guessing it would
    produce a plausible-looking but wrong LER. See results/RESULTS.md §2b.

    ``noise_model_family='si1000'`` / ``noise_instruction_semantics='current'``
    are the settings NVIDIA's published colour-code baseline uses.
    """
    code_dir = Path(nvidia_code_dir).resolve()
    if not (code_dir / "qec").is_dir():
        raise SystemExit(
            f"[color_code] NVIDIA code dir not found: {code_dir}\n"
            "  git clone --depth 1 https://github.com/NVIDIA/ising-decoding.git\n"
            "  then pass --nvidia-code-dir <repo>/code"
        )
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    from qec.color_code.reference_superdense_noise import build_color_memory_circuit

    mc = build_color_memory_circuit(
        distance=int(distance),
        n_rounds=int(rounds),
        basis=str(basis).upper(),
        p_error=float(p),
        noise_model=None,
        gidney_style_noise=False,
        noise_model_family="si1000",
        noise_instruction_semantics="current",
        schedule="nearest-neighbor",
        add_boundary_detectors=True,
    )
    return mc.stim_circuit


# ---------------------------------------------------------------------------
# Decoders
# ---------------------------------------------------------------------------


def make_decoder(circuit: "stim.Circuit", decoder: str):
    """Compile the global decoder for this circuit's detector error model."""
    if decoder == "pymatching":
        if pymatching is None:
            raise SystemExit("[deps] pymatching not installed: pip install pymatching")
        dem = circuit.detector_error_model(decompose_errors=True)
        return pymatching.Matching.from_detector_error_model(dem)

    if decoder == "chromobius":
        if chromobius is None:
            raise SystemExit("[deps] chromobius not installed: pip install chromobius")
        # Chromobius handles hyperedges natively, so the DEM is *not* decomposed
        # into graphlike edges; decomposing would be both lossy and slower.
        dem = circuit.detector_error_model(
            decompose_errors=False,
            approximate_disjoint_errors=True,
            ignore_decomposition_failures=True,
        )
        return chromobius.compile_decoder_for_dem(dem)

    raise ValueError(f"unknown decoder {decoder!r}")


def decode_batch_chromobius(decoder, detectors: np.ndarray, num_observables: int) -> np.ndarray:
    """Bit-pack in, unpack out — Chromobius' prediction API returns packed bytes."""
    packed = np.packbits(detectors.astype(np.uint8), axis=1, bitorder="little")
    preds = np.asarray(decoder.predict_obs_flips_from_dets_bit_packed(packed))
    if preds.ndim == 1:
        return preds.reshape(-1, 1)
    unpacked = np.unpackbits(preds, axis=1, bitorder="little")
    return unpacked[:, :num_observables]


# ---------------------------------------------------------------------------
# One cell
# ---------------------------------------------------------------------------


def run_cell(
    *,
    code: str,
    decoder_name: str,
    distance: int,
    p: float,
    rounds: int,
    basis: str,
    shots: int,
    seed: int,
    nvidia_code_dir: str | None,
    chunk: int = 100_000,
) -> dict:
    """Run one (code, d, p) cell and return a metrics row."""
    t_build = time.perf_counter()
    if code == "surface_code":
        circuit = surface_code_circuit(distance, rounds, p, basis)
    else:
        circuit = color_code_circuit(distance, rounds, p, basis, nvidia_code_dir)
    build_s = time.perf_counter() - t_build

    num_detectors = int(circuit.num_detectors)
    num_observables = int(circuit.num_observables)

    t0 = time.perf_counter()
    decoder = make_decoder(circuit, decoder_name)
    compile_s = time.perf_counter() - t0

    sampler = circuit.compile_detector_sampler(seed=seed)
    remaining = int(shots)
    sample_s = decode_s = 0.0
    num_errors = 0
    while remaining > 0:
        batch = min(remaining, int(chunk))
        t0 = time.perf_counter()
        detectors, observables = sampler.sample(batch, separate_observables=True)
        sample_s += time.perf_counter() - t0

        t0 = time.perf_counter()
        if decoder_name == "pymatching":
            preds = np.asarray(decoder.decode_batch(detectors))
        else:
            preds = decode_batch_chromobius(decoder, detectors, num_observables)
        decode_s += time.perf_counter() - t0

        preds = np.asarray(preds).reshape(batch, -1) != 0
        obs = np.asarray(observables).reshape(batch, -1) != 0
        num_errors += int(np.any(preds != obs, axis=1).sum())
        remaining -= batch

    return summarize_counts(
        num_errors,
        shots=shots,
        n_rounds=rounds,
        extra={
            "code": code,
            "decoder": decoder_name,
            "distance": int(distance),
            "p": float(p),
            "basis": basis.upper(),
            "num_detectors": num_detectors,
            "num_observables": num_observables,
            "seed": int(seed),
            "build_s": round(build_s, 4),
            "decoder_compile_s": round(compile_s, 4),
            "sample_s": round(sample_s, 4),
            "decode_s": round(decode_s, 4),
            "throughput_decodes_per_s": round(shots / decode_s, 1) if decode_s > 0 else None,
        },
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", choices=["surface_code", "color_code"], required=True)
    ap.add_argument("--decoder", choices=["pymatching", "chromobius"], required=True)
    ap.add_argument("--distances", nargs="+", type=int, required=True)
    ap.add_argument("--p-list", required=True, help="comma-separated physical error rates")
    ap.add_argument("--shots", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--basis", choices=["X", "Z"], default=None)
    ap.add_argument(
        "--rounds-mult",
        type=int,
        default=None,
        help="syndrome rounds = rounds_mult * d (default: 1 for surface_code, 4 for color_code)",
    )
    ap.add_argument("--rounds", type=int, default=None, help="fixed number of rounds (overrides --rounds-mult)")
    ap.add_argument("--nvidia-code-dir", default=os.environ.get("NV_ISING_CODECODE_DIR"))
    ap.add_argument("--out", default=None, help="JSONL path (default results/sweep_<code>_<decoder>.jsonl)")
    ap.add_argument("--force", action="store_true", help="re-run cells already present in --out")
    ap.add_argument("--compare-oracle", action="store_true", help="compare colour-code rows against NVIDIA's published curve")
    ap.add_argument("--chunk", type=int, default=100_000, help="sampling batch size (memory control)")
    args = ap.parse_args()

    if stim is None:
        raise SystemExit("[deps] stim not installed: pip install stim")

    # Defaults that match each family's literature convention.
    if args.basis is None:
        args.basis = "X" if args.code == "color_code" else "Z"
    if args.rounds_mult is None:
        args.rounds_mult = 4 if args.code == "color_code" else 1

    p_values = [float(x) for x in args.p_list.split(",") if x.strip()]
    for p in p_values:
        if not (0.0 < p < 0.5):
            raise SystemExit(f"--p-list entry out of range: {p}")

    out = Path(args.out) if args.out else RESULTS / f"sweep_{args.code}_{args.decoder}.jsonl"
    if args.force:
        reset_file(out)

    done = {
        (r["code"], r["decoder"], r["distance"], round(r["p"], 12), r["n_rounds"], r["basis"], r["seed"], r["shots"])
        for r in read_jsonl(out)
    }

    print(f"# sweep code={args.code} decoder={args.decoder} basis={args.basis} "
          f"shots={args.shots} seed={args.seed} out={out}")
    print(f"# d={args.distances} p={p_values} rounds_mult={args.rounds_mult}")
    print("| d | p | rounds | shots | errors | LER/round | 95% CI | decode ms/shot | decodes/s |")
    print("|---|---|---|---|---|---|---|---|---|")

    for d in args.distances:
        rounds = args.rounds if args.rounds is not None else args.rounds_mult * d
        for p in p_values:
            key = (args.code, args.decoder, int(d), round(p, 12), int(rounds), args.basis.upper(), args.seed, args.shots)
            if key in done and not args.force:
                print(f"| {d} | {p:g} | {rounds} | - | (cached) | - | - | - | - |")
                continue

            row = run_cell(
                code=args.code,
                decoder_name=args.decoder,
                distance=d,
                p=p,
                rounds=rounds,
                basis=args.basis,
                shots=args.shots,
                seed=args.seed,
                nvidia_code_dir=args.nvidia_code_dir,
                chunk=args.chunk,
            )
            row["environment"] = environment_fingerprint()
            append_jsonl(out, row)

            lo, hi = row["ler_per_round_ci95"]
            ms = 1000.0 * (row["decode_s"] / row["shots"]) if row["shots"] else float("nan")
            print(f"| {d} | {p:g} | {rounds} | {row['shots']} | {row['num_errors']} | "
                  f"{row['ler_per_round']:.4e} | [{lo:.2e}, {hi:.2e}] | {ms:.4f} | "
                  f"{row['throughput_decodes_per_s']:.0f} |")
            if row["ler_total"] > 0.25:
                # Above this level the per-round conversion 1-(1-p)^(1/r) no longer
                # ranks distances correctly (the total failure probability
                # saturates), so the cell is recorded but must not be used in a
                # threshold plot without that caveat.
                print(f"  ! warning: total failure probability {row['ler_total']:.2f} at d={d} "
                      f"p={p:g} -- per-round rate is saturation-limited, exclude from threshold fits")
            sys.stdout.flush()

    rows = read_jsonl(out)
    summary = {
        "config": {
            "code": args.code,
            "decoder": args.decoder,
            "distances": args.distances,
            "p_values": p_values,
            "shots": args.shots,
            "seed": args.seed,
            "basis": args.basis.upper(),
            "rounds_mult": args.rounds_mult,
            "rounds_fixed": args.rounds,
        },
        "environment": environment_fingerprint(),
        "oracle_source": nvidia_oracle.ORACLE_SOURCE if args.compare_oracle else None,
        "rows": rows,
    }

    if args.compare_oracle:
        comparisons = []
        for row in rows:
            ref = nvidia_oracle.lookup("chromobius", row["distance"], row["p"])
            if ref is None:
                continue
            ours = row["ler_per_round"]
            comparisons.append({
                "distance": row["distance"],
                "p": row["p"],
                "ours_ler_per_round": ours,
                "official_ler_per_round": ref,
                "ratio_ours_over_official": ours / ref,
            })
        summary["oracle_comparison"] = comparisons
        print("\n# comparison against NVIDIA's published Chromobius curve (plot-extracted)")
        print("| d | p | ours LER/round | official | ours/official |")
        print("|---|---|---|---|---|")
        for c in comparisons:
            print(f"| {c['distance']} | {c['p']:g} | {c['ours_ler_per_round']:.4e} | "
                  f"{c['official_ler_per_round']:.4e} | {c['ratio_ours_over_official']:.3f} |")

    summary_path = out.with_suffix(".summary.json")
    write_json(summary_path, summary)
    print(f"\n[save] raw rows  -> {out}")
    print(f"[save] summary   -> {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
