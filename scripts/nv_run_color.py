"""nv_run_color.py — drive the *colour-code* inference path of NVIDIA/Ising-Decoding.

Why a separate driver from `nv_run_inference.py`: the surface path is
`evaluation.inference.run_inference` and consumes our `.dets` samples, while the colour path
dispatches to `evaluation.logical_error_rate_color.count_logical_errors_color` (Chromobius on an
in-memory torch datapipe fed by the precomputed augmented-DEM bundle in `<repo>/frames_data`).
Their shared entry point is `workflows.run.run_color`, so that is what this script calls.

Prerequisites on the machine (see README "Color code support"):

    PYTHONPATH=code python code/qec/precompute_dem.py --code color \
        --distance 9 --n_rounds 9 --basis X --dem_output_dir frames_data   # and --basis Z

Usage:

    python scripts/nv_run_color.py --nvidia-repo /root/nvrepo \
        --distance 9 --rounds 9 --model-id B --num-samples 20000 --p-error 3e-3 \
        --checkpoint models/ColorCode-1-Fast/ising_decoder_color_code_1_fast_r13_v1.0.400_fp16.safetensors
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nvidia-repo", required=True)
    ap.add_argument("--distance", type=int, default=9)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--model-id", default="B", help="registry id: 1, 2, 4, 5 or B (cascade)")
    ap.add_argument("--num-samples", type=int, default=20000)
    ap.add_argument("--p-error", type=float, default=3e-3)
    ap.add_argument("--basis", choices=["X", "Z", "both"], default="both")
    ap.add_argument("--checkpoint", required=True, help="safetensors path")
    ap.add_argument("--exp-tag", default="color_inference")
    args = ap.parse_args()

    repo = Path(args.nvidia_repo).resolve()
    if not (repo / "code" / "workflows" / "run.py").is_file():
        raise SystemExit(f"not an NVIDIA/Ising-Decoding checkout: {repo}")
    frames = repo / "frames_data"
    if not frames.is_dir():
        raise SystemExit(f"no augmented-DEM bundles at {frames}; run qec/precompute_dem.py first")
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {checkpoint}")

    sys.path.insert(0, str(repo / "code"))
    os.chdir(repo)

    os.environ["PREDECODER_SAFETENSORS_CHECKPOINT"] = str(checkpoint)
    os.environ.setdefault("PREDECODER_TORCH_COMPILE", "0")
    os.environ.setdefault("PREDECODER_INFERENCE_LATENCY_SAMPLES", "16")
    os.environ["PYTHONUNBUFFERED"] = "1"

    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict
    from workflows.config_validator import apply_public_defaults_and_model, validate_public_config
    from workflows.run import run_color

    rounds = args.rounds or args.distance
    overrides = [
        f"distance={args.distance}",
        f"n_rounds={rounds}",
        "code=color",
        f"model_id={args.model_id}",
        "workflow.task=inference",
        f"++exp_tag={args.exp_tag}",
    ]
    print(f"[color-driver] repo={repo} frames={frames} checkpoint={checkpoint.name}")

    with initialize_config_dir(version_base="1.3", config_dir=str(repo / "conf")):
        cfg = compose(config_name="config_public", overrides=overrides)

    model_spec = validate_public_config(cfg)
    cfg = apply_public_defaults_and_model(cfg, model_spec)

    with open_dict(cfg):
        cfg.test.meas_basis_test = args.basis
        cfg.test.p_error = float(args.p_error)
        cfg.test.num_samples = int(args.num_samples)
        cfg.test.latency_num_samples = int(os.environ["PREDECODER_INFERENCE_LATENCY_SAMPLES"])

    print(f"[color-driver] code={cfg.code} | model={model_spec.model_id} "
          f"| R={model_spec.receptive_field} | shots/basis={args.num_samples} | p={args.p_error}")

    run_color(cfg)
    print("[color-driver] finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
