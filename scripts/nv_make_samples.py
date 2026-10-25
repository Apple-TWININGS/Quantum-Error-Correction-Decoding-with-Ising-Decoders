"""nv_make_samples.py — generate NVIDIA-format detector samples with NVIDIA's own circuit.

Why this exists
---------------
The official `code/export/generate_test_data.py` CLI imports `beliefmatching` at module
import time (for the CUDA-Q check-matrix artefacts), which is not installable on this
CPU-only Windows box. The Stim-only part of that function does not need it, so this
script reproduces exactly that part:

    circuit  : NVIDIA `MemoryCircuit` (their builder, their simple-noise convention)
    samples  : `samples_<basis>.dets` + `metadata_<basis>.json` via their own
               `write_stim_detector_samples` / `build_stim_sample_metadata`

The result is the supported input of the official inference runner
(`PREDECODER_STIM_SAMPLES_DIR`), so the pre-decoder is finally driven by the vendor's
own pipeline rather than a re-implementation.

Note on the noise convention: with ``--simple-noise`` the builder receives
``p_error = p`` for idle/1q/2q and ``spam = 2p/3``, i.e. this is *their* convention.
Numbers produced from these samples are therefore "under NVIDIA's generator", and are
labelled that way; they are not the four-knob uniform convention used in
``scripts/sweep_bench.py``.

Usage
-----
    python scripts/nv_make_samples.py --nvidia-code-dir <repo>/code \\
        --distance 5 --rounds 5 --basis X --p 0.003 --shots 5000 --out test_data/d5_T5_X
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nvidia-code-dir", required=True, help="path to <NVIDIA/ising-decoding>/code")
    ap.add_argument("--distance", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--basis", choices=["X", "Z"], default="X")
    ap.add_argument("--rotation", default="XV", help="XV, XH, ZV, ZH (or O1..O4)")
    ap.add_argument("--p", type=float, default=3e-3)
    ap.add_argument("--shots", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--twenty-five-param", action="store_true",
                    help="use the public 25-parameter noise model from conf/config_public.yaml "
                         "(the distribution the checkpoints were trained on) instead of simple noise")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    code_dir = Path(args.nvidia_code_dir).resolve()
    if not (code_dir / "qec").is_dir():
        raise SystemExit(f"not an NVIDIA code dir: {code_dir}")
    sys.path.insert(0, str(code_dir))

    # Imported *after* the path insert, and only the pieces that do not need beliefmatching.
    from qec.surface_code.memory_circuit import MemoryCircuit
    from qec.surface_code.stim_sample_io import (
        build_stim_sample_metadata,
        normalize_code_rotation,
        write_metadata_json,
        write_stim_detector_samples,
    )

    rounds = args.rounds or args.distance
    rotation = normalize_code_rotation(args.rotation)
    p = float(args.p)
    spam = (2.0 / 3.0) * p

    noise_model = None
    if args.twenty_five_param:
        from omegaconf import OmegaConf
        from qec.noise_model import NoiseModel

        conf = OmegaConf.load(Path(args.nvidia_code_dir).resolve().parent / "conf" / "config_public.yaml")
        params = OmegaConf.to_container(conf.data.noise_model, resolve=True)
        reference = NoiseModel.from_config_dict(params)
        # The public 25 parameters are `_single_p_mapping(p)` at p = 0.003 ("defaults are chosen
        # for p=0.003" in the config). Rebuilding from the requested p keeps the same *shape* and is
        # how the vendor defines the model at another nominal p; at p=0.003 it must reproduce the
        # shipped file exactly, which we assert rather than assume.
        nominal_p = 3e-3
        noise_model = NoiseModel.from_single_p(p)
        max_diff = 0.0
        for key, value in reference.canonical_parameters().items():
            max_diff = max(max_diff, abs(float(getattr(noise_model, key)) - float(value)))
        if abs(p - nominal_p) < 1e-15:
            verdict = "matches config_public exactly" if max_diff == 0.0 else \
                      f"DIFFERS from config_public by up to {max_diff:.3g}"
            print(f"[noise] 25-parameter model at p={p}: {verdict}")
        else:
            print(f"[noise] 25-parameter model at p={p} "
                  f"(rescaled from the shipped p={nominal_p} defaults)")
        p_placeholder = float(noise_model.get_max_probability())
        spam = (2.0 / 3.0) * p_placeholder
    else:
        p_placeholder = p

    print(f"[build] D={args.distance} T={rounds} basis={args.basis} rotation={rotation} p={p}")
    t0 = time.perf_counter()
    circ = MemoryCircuit(
        distance=args.distance,
        idle_error=p_placeholder, sqgate_error=p_placeholder, tqgate_error=p_placeholder,
        spam_error=spam,
        n_rounds=rounds, basis=args.basis.upper(), code_rotation=rotation,
        noise_model=noise_model, add_boundary_detectors=True,
    )
    circ.set_error_rates()
    circuit = circ.stim_circuit
    print(f"[build] done in {time.perf_counter()-t0:.2f}s | "
          f"detectors={circuit.num_detectors} observables={circuit.num_observables} "
          f"measurements={circuit.num_measurements}")

    dem = circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)

    t0 = time.perf_counter()
    sampler = circuit.compile_sampler(seed=args.seed)
    measurements = sampler.sample(shots=args.shots)
    converter = circuit.compile_m2d_converter()
    dets_and_obs = converter.convert(measurements=measurements, append_observables=True)
    print(f"[sample] {args.shots} shots in {time.perf_counter()-t0:.2f}s")

    dets = np.asarray(dets_and_obs[:, :-circuit.num_observables], dtype=np.int32)
    obs = np.asarray(dets_and_obs[:, -circuit.num_observables:], dtype=np.int32)
    assert dets.shape[1] == dem.num_detectors

    # Same-protocol baseline with plain MWPM (their circuit, their samples).
    import pymatching
    matcher = pymatching.Matching.from_detector_error_model(dem)
    preds = np.asarray(matcher.decode_batch(np.asarray(dets, dtype=np.uint8))).reshape(-1, obs.shape[1])
    errors = int((preds != obs).any(axis=1).sum())
    ler = errors / args.shots
    print(f"[baseline] PyMatching errors={errors}/{args.shots} LER_per_shot={ler:.5f} "
          f"LER_per_round={1-(1-ler)**(1/rounds):.5f}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    basis_label = args.basis.upper()

    # Local baseline on *exactly the same* samples that get written below. This is the
    # other half of the plumbing check in the paper: the vendor pipeline's
    # `pymatching_only` column must return these same failure counts, which proves it is
    # reading these files rather than regenerating its own data.
    local_baseline = {
        "distance": args.distance,
        "rounds": rounds,
        "basis": basis_label,
        "shots": args.shots,
        "errors": errors,
        "ler_per_shot": ler,
        "p_error": p,
        "noise_model": "25-param" if noise_model is not None else "simple",
        "seed": args.seed,
        "source": "PyMatching on the .dets written by this script (nv_make_samples.py)",
    }
    write_stim_detector_samples(
        path=out / f"samples_{basis_label}.dets",
        dets_and_obs=dets_and_obs,
        num_detectors=dem.num_detectors,
        num_observables=dem.num_observables,
        sample_format="dets",
    )
    noise_label = "25-param" if noise_model is not None else "simple"
    noise_params_for_meta = noise_model.canonical_parameters() if noise_model is not None else None
    noise_sha_for_meta = noise_model.sha256() if noise_model is not None else None
    metadata = build_stim_sample_metadata(
        distance=args.distance, n_rounds=rounds, basis=basis_label,
        code_rotation=rotation, num_detectors=dem.num_detectors,
        num_observables=dem.num_observables, num_shots=args.shots,
        sample_format="dets", append_observables=True,
        p_error=p, noise_model_label=noise_label,
        noise_model_params=noise_params_for_meta, noise_model_sha256=noise_sha_for_meta,
        extra={"generator": "scripts/nv_make_samples.py", "seed": args.seed},
    )
    write_metadata_json(out / f"metadata_{basis_label}.json", metadata)
    # Accumulate the local baseline counts in one JSON so the comparison against the
    # vendor pipeline can be reproduced mechanically rather than by reading a terminal.
    import json as _json
    ledger_path = Path(__file__).resolve().parent.parent / "results" / "nv_local_baseline.json"
    ledger = []
    if ledger_path.exists():
        try:
            ledger = _json.loads(ledger_path.read_text(encoding="utf-8"))
        except Exception:
            ledger = []
    ledger = [e for e in ledger
              if not (e["distance"] == args.distance and e["basis"] == basis_label
                      and e["shots"] == args.shots and e["seed"] == args.seed)]
    ledger.append(local_baseline)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(_json.dumps(sorted(ledger, key=lambda e: (e["distance"], e["basis"])),
                                       indent=2), encoding="utf-8")
    print(f"[baseline-ledger] {ledger_path}")
    print(f"[save] {out / f'samples_{basis_label}.dets'} and metadata")
    for f in sorted(out.iterdir()):
        print(f"   {f.name:30s} {f.stat().st_size:>12,d} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
