"""color_fault_test.py — quantitative test of the colour-code offset attribution.

The paper attributes the systematically lower colour-code LER to one documented
modelling difference: the public generator omits the post-``MR`` reset fault,
because adding it would create same-basis hyperedges that Chromobius cannot
represent on this detector layout. A reviewer is right to ask whether that is
*tested* or merely *consistent with the trend*. This script makes it testable in
two independent ways.

Test 1 — magnitude (fault injection)
    Build the same circuit twice: as published by the generator, and with the
    documented 2p post-``MR`` basis flip re-inserted (X after ``MR``, Z after
    ``MRX``). Measure the resulting detector density and the total detector
    error model weight. Their ratio is an *independent* estimate of how much
    quieter our circuit is. Then check whether Chromobius can still compile the
    modified model — the documented reason for the omission predicts that it
    cannot.

Test 2 — consistency (effective p shift from the LER comparison)
    From this repository's Chromobius LER grid and NVIDIA's plot-extracted
    published curve, solve for the multiplicative factor k such that our LER at
    ``p*k`` matches the published LER at ``p``. A missing noise channel implies
    ``k > 1``; the question is whether a *single* k explains all cells, and
    whether that k agrees with the magnitude measured in Test 1.

What this does and does not establish
    If k from Test 2 is close to the density ratio from Test 1, the attribution
    is quantitatively supported: re-inserting exactly the documented channel
    would restore the published noise level. It is still an attribution to a
    documented difference rather than a bit-exact reproduction of NVIDIA's
    internal model, because the decoder cannot be run on the modified circuit.
    The script therefore reports the numbers, and the paper words the claim
    accordingly.

Usage
-----
    python scripts/color_fault_test.py --nvidia-code-dir /path/to/ising-decoding/code
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import nvidia_oracle  # noqa: E402
from qec_metrics import RESULTS, read_jsonl, write_json  # noqa: E402
from sweep_bench import color_code_circuit  # noqa: E402

try:
    import stim
except ImportError:  # pragma: no cover
    stim = None

try:
    import chromobius
except ImportError:  # pragma: no cover
    chromobius = None


def inject_post_mr_fault(circuit: "stim.Circuit", p: float) -> tuple["stim.Circuit", int]:
    """Re-insert the documented post-``MR`` 2p preparation fault.

    ``MR`` resets an ancilla to |0>, so a basis flip there is an X error;
    ``MRX`` resets to |+>, so it is a Z error. Returns the new circuit and the
    number of ancilla resets that received the extra channel.
    """
    out = stim.Circuit()
    count = 0
    for inst in circuit.flattened():
        out.append(inst)
        if inst.name == "MR":
            qubits = [t for t in inst.targets_copy() if t.is_qubit_target]
            if qubits:
                out.append("X_ERROR", qubits, 2 * p)
                count += len(qubits)
        elif inst.name == "MRX":
            qubits = [t for t in inst.targets_copy() if t.is_qubit_target]
            if qubits:
                out.append("Z_ERROR", qubits, 2 * p)
                count += len(qubits)
    return out, count


def dem_weight(circuit: "stim.Circuit") -> dict:
    """Total probability mass of the detector error model, and its size."""
    try:
        dem = circuit.detector_error_model(
            decompose_errors=False, approximate_disjoint_errors=True,
            ignore_decomposition_failures=True)
    except Exception as exc:  # pragma: no cover - documented failure mode
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    total = 0.0
    mechanisms = 0
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        mechanisms += 1
        total += inst.args_copy()[0]
    return {"ok": True, "mechanisms": mechanisms, "total_probability": float(total)}


def detector_density(circuit: "stim.Circuit", shots: int, seed: int) -> float:
    sampler = circuit.compile_detector_sampler(seed=seed)
    dets = sampler.sample(shots)
    return float(np.asarray(dets, dtype=bool).mean())


def effective_p_shift(rows: list[dict]) -> dict:
    """Solve our LER(p*k) = published LER(p) for k, per distance."""
    by_d: dict[int, list[tuple[float, float]]] = {}
    for row in rows:
        by_d.setdefault(int(row["distance"]), []).append(
            (float(row["p"]), float(row["ler_per_round"])))
    out = {}
    for d, cells in sorted(by_d.items()):
        cells = sorted((p, v) for p, v in cells if v > 0 and p > 0)
        if len(cells) < 3:
            continue
        xs = np.log10([p for p, _ in cells])
        ys = np.log10([v for _, v in cells])
        coef = np.poly1d(np.polyfit(xs, ys, 2))
        shifted = []
        for p_ref, published in sorted(nvidia_oracle.ORACLE_CHROMOBIUS.get(d, {}).items()):
            target = math.log10(published)
            roots = np.roots(coef - target)
            real = [r.real for r in roots if abs(r.imag) < 1e-9]
            real = [r for r in real if xs.min() - 0.35 <= r <= xs.max() + 0.35]
            if not real:
                continue
            log_p_star = min(real, key=lambda r: abs(r - math.log10(p_ref)))
            shifted.append({
                "published_p": p_ref,
                "our_p_that_matches": 10 ** float(log_p_star),
                "k": 10 ** float(log_p_star) / p_ref,
                "extrapolated": bool(log_p_star > xs.max() or log_p_star < xs.min()),
            })
        if shifted:
            ks = [s["k"] for s in shifted if not s["extrapolated"]]
            out[d] = {
                "cells": shifted,
                "k_mean_interpolated": float(np.mean(ks)) if ks else None,
                "k_min": float(np.min(ks)) if ks else None,
                "k_max": float(np.max(ks)) if ks else None,
                "n_interpolated": len(ks),
            }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nvidia-code-dir", default=None)
    ap.add_argument("--distances", nargs="+", type=int, default=[5, 7, 11])
    ap.add_argument("--p-list", default="1e-3,2e-3,3e-3,4e-3")
    ap.add_argument("--shots", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if stim is None:
        raise SystemExit("[deps] stim not installed")

    p_values = [float(x) for x in args.p_list.split(",") if x.strip()]
    density_rows = []
    print("# fault injection: does re-inserting the documented post-MR channel")
    print("# change detector density / DEM weight, and does Chromobius still compile?")
    print("| d | p | resets | density base | density fault | ratio | DEM weight ratio | Chromobius |")
    print("|---|---|---|---|---|---|---|---|")
    for d in args.distances:
        for p in p_values:
            try:
                base = color_code_circuit(d, 4 * d, p, "X", args.nvidia_code_dir)
            except SystemExit as exc:
                raise SystemExit(str(exc))
            faulted, resets = inject_post_mr_fault(base, p)
            dens_base = detector_density(base, args.shots, args.seed)
            dens_fault = detector_density(faulted, args.shots, args.seed)
            dem_base = dem_weight(base)
            dem_fault = dem_weight(faulted)

            compiled = "not tested"
            if chromobius is not None and dem_fault.get("ok"):
                try:
                    dem = faulted.detector_error_model(
                        decompose_errors=False, approximate_disjoint_errors=True,
                        ignore_decomposition_failures=True)
                    chromobius.compile_decoder_for_dem(dem)
                    compiled = "compiles"
                except Exception as exc:
                    compiled = f"rejected ({type(exc).__name__})"

            weight_ratio = (
                dem_fault["total_probability"] / dem_base["total_probability"]
                if dem_base.get("ok") and dem_fault.get("ok") and dem_base["total_probability"]
                else None)
            row = {
                "distance": d,
                "p": p,
                "num_resets": resets,
                "density_base": dens_base,
                "density_fault_injected": dens_fault,
                "density_ratio": dens_fault / dens_base if dens_base else None,
                "dem_base": dem_base,
                "dem_fault_injected": dem_fault,
                "dem_total_ratio": weight_ratio,
                "chromobius_on_faulted_dem": compiled,
            }
            density_rows.append(row)
            print(f"| {d} | {p:g} | {resets} | {dens_base:.4f} | {dens_fault:.4f} | "
                  f"{(row['density_ratio'] or float('nan')):.3f} | "
                  f"{(f'{weight_ratio:.3f}' if weight_ratio else '--')} | {compiled} |")
            sys.stdout.flush()

    # Test 2: effective p shift from the LER comparison.
    color_rows = read_jsonl(RESULTS / "sweep_color_code_chromobius.jsonl")
    shifts = effective_p_shift(color_rows) if color_rows else {}

    print("\n# effective p shift inferred from the LER comparison (k = p_ours/p_published)")
    print("| d | k mean (interpolated) | range | cells |")
    print("|---|---|---|---|")
    for d, info in shifts.items():
        print(f"| {d} | {info['k_mean_interpolated']:.2f} | "
              f"[{info['k_min']:.2f}, {info['k_max']:.2f}] | {info['n_interpolated']} |")

    payload = {
        "description": __doc__,
        "fault_injection": density_rows,
        "effective_p_shift": shifts,
        "oracle_source": nvidia_oracle.ORACLE_SOURCE,
        "shots": args.shots,
        "seed": args.seed,
    }
    out = Path(args.out) if args.out else RESULTS / "color_fault_test.json"
    write_json(out, payload)
    print(f"\n[save] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
