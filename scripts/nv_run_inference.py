"""nv_run_inference.py — drive NVIDIA's official inference pipeline on CPU.

Why this wrapper exists
-----------------------
The official launcher (`code/scripts/local_run.sh`) hard-requires `nvidia-smi` and
`torch.cuda.is_available()` for every workflow except `generate_stim_data`, even though
the inference code itself falls back to CPU (`DistributedManager` sets
`torch.device("cpu")` when CUDA is absent, and the model cards state that CPU inference
is supported but slow).

We therefore reproduce exactly what the launcher does — compose `conf/config_public.yaml`,
run the same validator, build the same model, call the same `run_inference` — while
calling it from Python instead of through the shell gate. No decoding or pre-processing
logic is re-implemented here: if NVIDIA's code changes, this wrapper changes with it.

Two modes, matching the official `PREDECODER_DECODE_MODE` values:
    --decode-mode pymatching_only         # baseline: no pre-decoder
    --decode-mode ising_decoding_pymatching  # pre-decoder + PyMatching residual

Inputs are the official `samples_<basis>.dets` + `metadata_<basis>.json` produced by
`scripts/nv_make_samples.py` and pointed at with `PREDECODER_STIM_SAMPLES_DIR`.

Usage
-----
    python scripts/nv_run_inference.py --nvidia-repo D:\\_nv_ising_tmp \\
        --distance 5 --rounds 5 --samples-dir test_data/d5_T5_X \\
        --decode-mode pymatching_only

    python scripts/nv_run_inference.py --nvidia-repo D:\\_nv_ising_tmp \\
        --distance 5 --rounds 5 --samples-dir test_data/d5_T5_X \\
        --decode-mode ising_decoding_pymatching \\
        --checkpoint models/SurfaceCode-1-Fast/ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main() -> int:
    # The upstream printer emits non-ASCII units ("µs"); on a GBK console that raises
    # UnicodeEncodeError *after* the numbers have been computed. Reconfigure, don't crash.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    os.environ.setdefault("PYTHONUTF8", "1")

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nvidia-repo", required=True, help="path to the cloned NVIDIA/Ising-Decoding")
    ap.add_argument("--code", choices=["surface", "color"], default="surface")
    ap.add_argument("--distance", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--model-id", default=None, help="registry id; auto-detected from checkpoint metadata by default")
    ap.add_argument("--samples-dir", default=None,
                    help="directory with samples_{X,Z}.dets + metadata (required for surface; "
                         "the colour path samples in memory)")
    ap.add_argument("--decode-mode", required=True,
                    choices=["pymatching_only", "ising_decoding_pymatching", "ising_decoding_chromobius"])
    ap.add_argument("--checkpoint", default=None, help="safetensors path (required unless pymatching_only)")
    ap.add_argument("--p-error", type=float, default=3e-3)
    ap.add_argument("--basis", choices=["X", "Z", "both"], default="both",
                    help="bases present in --samples-dir; the pipeline's result handler expects 'both'")
    ap.add_argument("--num-samples", type=int, default=None,
                    help="shots in the sample files (defaults to the number the config asks for)")
    ap.add_argument("--exp-tag", default="cpu_inference")
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()

    repo = Path(args.nvidia_repo).resolve()
    if not (repo / "code" / "workflows" / "run.py").is_file():
        raise SystemExit(f"not an NVIDIA/Ising-Decoding checkout: {repo}")
    samples_dir = Path(args.samples_dir).resolve() if args.samples_dir else None
    # Surface codes read our `.dets`; the colour path samples in memory through the official
    # torch generator (their README: "the color-code inference pipeline ... Chromobius rather
    # than reading .dets files"), so no samples directory is required for `--code color`.
    if samples_dir is not None and not samples_dir.is_dir():
        raise SystemExit(f"samples dir not found: {samples_dir}")
    if samples_dir is None and args.code == "surface":
        raise SystemExit("--samples-dir is required for code=surface")
    rounds = args.rounds or args.distance
    # Resolve every user path *before* chdir: the official code runs from the repo root.
    checkpoint = Path(args.checkpoint).resolve() if args.checkpoint else None
    output_dir = Path(args.output_dir).resolve() if args.output_dir else None
    if checkpoint is not None and not checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {checkpoint}")

    sys.path.insert(0, str(repo / "code"))
    os.chdir(repo)  # hydra config paths and relative outputs are repo-relative

    # --- environment contract of the official pipeline ---
    if samples_dir is not None:
        os.environ["PREDECODER_STIM_SAMPLES_DIR"] = str(samples_dir)
    os.environ["PREDECODER_DECODE_MODE"] = args.decode_mode
    os.environ["PREDECODER_INFERENCE_NUM_WORKERS"] = os.environ.get("PREDECODER_INFERENCE_NUM_WORKERS", "0")
    os.environ["TORCH_COMPILE"] = os.environ.get("TORCH_COMPILE", "0")
    # torch.compile's inductor backend needs MSVC `cl.exe`; without a compiler the warm-up
    # dies inside Inductor. The upstream switch for this path is PREDECODER_TORCH_COMPILE.
    os.environ.setdefault("PREDECODER_TORCH_COMPILE", "0")
    # The pipeline times 10,000 single-shot decodes by default; on CPU that dominates the
    # run. LER does not need it, so keep a token subset (override with the same env var).
    os.environ.setdefault("PREDECODER_INFERENCE_LATENCY_SAMPLES", "16")
    # The samples were generated with the simple-noise convention (p = 0.003), while the
    # public config's default noise model carries a different maximum probability; that
    # is a bookkeeping mismatch in the metadata fingerprint, not a structural one. The
    # structural checks (distance, rounds, detector count, observable, rotation) stay
    # fatal; only the noise fingerprint is downgraded to a warning, as documented in the
    # README ("when sweeping p_error for a calibration study, set PREDECODER_STIM_STRICT_NOISE=0").
    os.environ.setdefault("PREDECODER_STIM_STRICT_NOISE", "0")
    if checkpoint is not None:
        os.environ["PREDECODER_SAFETENSORS_CHECKPOINT"] = str(checkpoint)
    if output_dir is not None:
        os.environ["PREDECODER_DECODE_OUTPUT_DIR"] = str(output_dir)

    import torch
    from hydra import compose, initialize_config_dir
    from training.distributed import DistributedManager
    from workflows.config_validator import (
        apply_public_defaults_and_model,
        validate_public_config,
    )
    from evaluation.inference import run_inference
    from workflows.run import _load_model

    overrides = [
        f"distance={args.distance}",
        f"n_rounds={rounds}",
        f"code={args.code}",
        "workflow.task=inference",
        f"++exp_tag={args.exp_tag}",
    ]
    if args.model_id is not None:
        overrides.append(f"model_id={args.model_id}")

    print(f"[driver] repo={repo}")
    for key in ("PREDECODER_STIM_SAMPLES_DIR", "PREDECODER_DECODE_MODE",
                "PREDECODER_SAFETENSORS_CHECKPOINT"):
        if os.environ.get(key):
            print(f"[driver] {key}={os.environ[key]}")

    with initialize_config_dir(version_base="1.3", config_dir=str(repo / "conf")):
        cfg = compose(config_name="config_public", overrides=overrides)

    model_spec = validate_public_config(cfg)
    cfg = apply_public_defaults_and_model(cfg, model_spec)

    # The public config validates *before* default merging and rejects user-provided
    # `test` fields; after merging, the internal `test` block exists and is exactly what
    # this run needs to be narrowed to (one basis, one p) to match the sample artifacts.
    from omegaconf import open_dict
    with open_dict(cfg):
        cfg.test.meas_basis_test = args.basis
        cfg.test.p_error = float(args.p_error)
        if args.num_samples:
            cfg.test.num_samples = int(args.num_samples)

    torch.backends.cuda.matmul.allow_tf32 = bool(cfg.enable_matmul_tf32)
    torch.backends.cudnn.allow_tf32 = bool(cfg.enable_cudnn_tf32)

    DistributedManager.initialize()
    dist = DistributedManager()
    print(f"[driver] device={dist.device} | code={cfg.code} | model={model_spec.model_id} "
          f"| R={model_spec.receptive_field} | decode_mode={args.decode_mode}")

    if args.decode_mode == "pymatching_only":
        model = torch.nn.Identity()
    else:
        model = _load_model(cfg, dist)
        # The checkpoints are fp16 exports; CPU kernels are happiest in fp32.
        if str(dist.device) == "cpu":
            model = model.float()
        model.eval()

    run_inference(model, dist.device, dist, cfg)
    print("[driver] inference finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
