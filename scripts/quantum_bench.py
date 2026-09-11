"""
quantum_bench.py — Phase 1 benchmark: Ising Decoding vs pyMatching.

A real, reproducible benchmark that:
  * builds a stabilizer code circuit with ``stim`` (surface code by default so it
    runs out-of-the-box; color code is a switchable target),
  * samples syndromes and decodes with the industry baseline ``pymatching``,
  * integrates the NVIDIA 3D-CNN Ising decoder (loaded from HuggingFace) at a
    clearly-marked plugin point,
  * reports real *throughput* (decodes/s) and *logical error rate (LER)*,
  * writes deterministic, seeded results to ``results/``.

Honesty note: this script never fabricates results. If ``stim``/``pymatching``
are not installed, or a code family / the Ising pre-post-processing is not
wired, it raises a clear error instead of emitting synthetic numbers.

Usage:
    python scripts/quantum_bench.py --decoder pymatching --code surface_code --distance 5 --shots 2000
    python scripts/quantum_bench.py --decoder both --code surface_code --distance 5 --shots 2000 --save
    python scripts/quantum_bench.py --self-test          # tiny run to sanity-check the pipeline

Dependencies (see pyproject.toml):
    pip install stim pymatching
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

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

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DEFAULT_NOISE = 0.01


# ============================================================
# Circuit construction
# ============================================================
def build_circuit(code: str, distance: int, rounds: int, noise: float,
                  circuit_file: str | None = None, *, basis: str = "X",
                  nvidia_code_dir: str | None = None) -> "stim.Circuit":
    """Build a stabilizer code circuit.

    ``code``:
      - ``surface_code``  : rotated memory-Z, via ``stim.Circuit.generated`` (runs out-of-the-box);
      - ``color_code``    : uses NVIDIA's tested triangular color-code memory-circuit
                            generator (``build_color_memory_circuit`` from NVIDIA/ising-decoding);
                            requires that repo cloned and its ``code/`` dir importable;
      - ``custom``        : load a ``.stim`` file from ``circuit_file``.
    """
    if stim is None:
        raise RuntimeError("stim is not installed: run `pip install stim`.")

    if circuit_file:
        return stim.Circuit.from_file(circuit_file)

    if code == "surface_code":
        return stim.Circuit.generated(
            "surface_code:rotated_memory_z",
            distance=distance,
            rounds=rounds,
            after_clifford_depolarization=noise,
            before_round_data_depolarization=noise,
            before_measure_flip_probability=noise,
            after_reset_flip_probability=noise,
        )
    if code == "color_code":
        return build_color_code_circuit(distance, rounds, noise, basis, nvidia_code_dir)
    raise ValueError(f"unknown code: {code!r} (use surface_code | color_code | custom)")


def build_color_code_circuit(distance: int, rounds: int, noise: float, basis: str,
                             nvidia_code_dir: str | None = None) -> "stim.Circuit":
    """Build a triangular color-code memory circuit via NVIDIA's tested generator.

    Reuses ``qec.color_code.reference_superdense_noise.build_color_memory_circuit``
    from ``NVIDIA/ising-decoding`` (Apache-2.0) rather than reimplementing the
    superdense schedule, so the circuit is the validated one. Returns the
    ``MemoryCircuit`` object's ``.stim_circuit`` (a ``stim.Circuit``).

    Raises a clear error (never a fabricated circuit) if the NVIDIA repo or its
    dependencies (stim) are unavailable.
    """
    NV_DIR = nvidia_code_dir or os.environ.get("NV_ISING_CODECODE_DIR", "NVIDIA/ising-decoding/code")
    code_dir = Path(NV_DIR).resolve()

    if not (code_dir / "qec").is_dir():
        # 曾经尝试回退到 stim 原生的 "color_code:memory_xyz"，但**行不通**，原因如下：
        #
        #   Chromobius 要求每个探测器带第 4 个坐标，标识基底与颜色
        #   （RedX=0, GreenX=1, BlueX=2, RedZ=3, GreenZ=4, BlueZ=5）。
        #   而 stim 原生电路只给 3 个坐标 (x, y, t)。
        #
        #   实测（d=3, 3 轮）：9 个探测器、仅 3 个不同 (x,y) 位置，
        #   且没有任何简单表达式能给出干净的 3 色划分
        #   （(x+y)%3 -> {1:6, 2:3}；(x-y)%3 -> 只剩 2 类）。
        #   因此颜色**无法安全推导**——臆测坐标会产出看似合理但错误的 LER。
        #
        #   结论：色彩码电路必须来自自带颜色标注的生成器（NVIDIA 的
        #   build_color_memory_circuit 即为 Chromobius 而设计）。
        raise RuntimeError(
            "色彩码需要带「基底+颜色」第 4 坐标的探测器，stim 原生电路不满足，"
            "因此必须使用 NVIDIA 的电路生成器。\n"
            "  git clone https://github.com/NVIDIA/ising-decoding.git\n"
            "  然后设置 --nvidia-code-dir <repo>/code 或 NV_ISING_CODECODE_DIR。\n"
            "（surface code 的 pyMatching 基线不需要它，可直接跑。）"
        )

    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    try:
        from qec.color_code.reference_superdense_noise import build_color_memory_circuit
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Failed to import NVIDIA color-code circuit builder. Ensure `pip install stim` "
            "and that NVIDIA/ising-decoding's `code/` dir is on the path. Underlying error: %s"
            % e
        ) from e

    mc = build_color_memory_circuit(
        distance=int(distance),
        n_rounds=int(rounds),
        basis=str(basis).upper(),
        p_error=float(noise),
        noise_model=None,
        gidney_style_noise=False,
        noise_model_family="legacy",
        noise_instruction_semantics="current",
        schedule="nearest-neighbor",
        add_boundary_detectors=True,
    )
    return mc.stim_circuit


# ============================================================
# Decoders
# ============================================================
def decode_chromobius(circuit: "stim.Circuit", detectors: np.ndarray) -> np.ndarray:
    """用 ``chromobius`` 解码探测器综合征（色彩码的行业标准全局解码器）。

    为什么单独一个函数：色彩码的全局解码器是 **Chromobius**，不是 PyMatching。
    PyMatching 面向 surface code 的匹配图；色彩码的图不是匹配图，
    因此拿 pyMatching 跑色彩码是错的配对。

    返回预测的观测翻转，形状 (shots, num_observables)。
    """
    if chromobius is None:
        raise RuntimeError("chromobius is not installed: run `pip install chromobius`.")
    dem = circuit.detector_error_model(decompose_errors=True)
    matcher = chromobius.compile_decoder_for_dem(dem)
    return np.array(
        [matcher.predict_obs_flips_from_dets(d) for d in detectors],
        dtype=bool,
    ).reshape(len(detectors), -1)


def decode_pymatching(circuit: "stim.Circuit", detectors: np.ndarray) -> np.ndarray:
    """Decode detector syndromes with ``pymatching``. Returns predicted observable flips."""
    if pymatching is None:
        raise RuntimeError("pymatching is not installed: run `pip install pymatching`.")
    dem = circuit.detector_error_model(decompose_errors=True)
    matching = pymatching.Matching.from_detector_error_model(dem)
    return matching.decode_batch(detectors)


def decode_ising(circuit: "stim.Circuit", detectors: np.ndarray, model_size: str,
                 code: str = "color_code"):
    """Ising decoder integration point (NVIDIA 3D-CNN predecoder from HuggingFace).

    This is deliberately split into real ``_load_ising_model`` plus the two
    model-specific plugins ``_ising_preprocess`` / ``_ising_postprocess``, whose
    exact tensor formats depend on the NVIDIA ising-decoding recipes. Until those
    are wired, this raises a descriptive error rather than fabricating an LER.
    """
    model = _load_ising_model(model_size, code)
    # --- PLUGIN POINT (NVIDIA-specific) -------------------------------------
    # _ising_preprocess(detectors, circuit) -> tensor of shape (B, T, D, D, C)
    #   maps raw detector samples to the 3D-CNN input expected by NVIDIA's Ising
    #   decoder (spacetime syndromes / flux variables). See NVIDIA/ising-decoding.
    # logits = model(tensor)
    # _ising_postprocess(logits) -> predicted observable flips (bool, (B, num_obs))
    # -------------------------------------------------------------------------
    raise NotImplementedError(
        "Ising decoding requires the NVIDIA ising-decoding preprocessing / "
        "postprocessing to be wired (the exact 3D-CNN tensor I/O is model-specific). "
        "The pretrained model was loaded (see above), but decode is not yet "
        "implemented; no synthetic LER is reported. See scripts/quantum_bench.py "
        "for the two plugin points."
    )


def _load_ising_model(model_size: str, code: str = "color_code"):
    """Load a NVIDIA Ising pretrained pre-decoder from HuggingFace (real).

    Model availability was verified against the NVIDIA/Ising model list:
      surface code  fast     -> Ising-Decoder-SurfaceCode-1-Fast     (0.91M, R=9)
      surface code  accurate -> Ising-Decoder-SurfaceCode-1-Accurate (1.79M, R=13)
      color   code  fast     -> Ising-Decoder-ColorCode-1-Fast       (2.94M, R=13)

    Two earlier bugs are fixed here:
      * the repo pointed at ``Ising-Decoder-ColorCode-1-Accurate``, which
        **does not exist** (HF returns 404), so that path could never work;
      * the model was selected without regard to the code family, so a
        surface-code run still downloaded the color-code checkpoint.
    All three checkpoints are *gated*: you must accept the terms on the model
    page and authenticate (``export HF_TOKEN=...``); otherwise HuggingFace
    returns 401 and we raise a clear message instead of a raw traceback.
    """
    try:
        import torch  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("Ising decoding needs PyTorch: `pip install torch`.") from e
    import huggingface_hub

    MODELS = {
        ("surface_code", "fast"): "nvidia/Ising-Decoder-SurfaceCode-1-Fast",
        ("surface_code", "accurate"): "nvidia/Ising-Decoder-SurfaceCode-1-Accurate",
        ("color_code", "fast"): "nvidia/Ising-Decoder-ColorCode-1-Fast",
    }
    repo_id = MODELS.get((code, model_size))
    if repo_id is None:
        avail = sorted({k[1] for k in MODELS if k[0] == code})
        raise ValueError(
            f"code={code!r} 没有可用的 --model-size={model_size!r}。"
            f"该 code 支持: {avail}。"
            + ("（注意：ColorCode 只有 fast，没有 accurate）"
               if code == "color_code" else "")
        )

    print(f"[ising] loading {repo_id} from HuggingFace ...")
    try:
        path = Path(huggingface_hub.snapshot_download(repo_id=repo_id))
    except Exception as e:
        name = type(e).__name__
        if "Gated" in name or "401" in str(e) or "403" in str(e):
            raise SystemExit(
                f"\n[Ising] 无法下载 {repo_id}：该仓库是 gated（访问受限）。\n"
                f"  1) 登录 https://huggingface.co 并在模型页接受条款：\n"
                f"       https://huggingface.co/{repo_id}\n"
                f"  2) 建 Read token：https://huggingface.co/settings/tokens\n"
                f"  3) export HF_TOKEN=hf_xxxxxxxx  然后重跑\n"
            ) from e
        raise
    print(f"[ising] downloaded to {path}")
    # NOTE: instantiate the model once the NVIDIA recipe's model class is available.
    return {"repo_id": repo_id, "local_dir": str(path)}


# ============================================================
# Measurement
# ============================================================
def measure(circuit: "stim.Circuit", decoder: str, shots: int, seed: int,
            model_size: str, circuit_name: str,
            distance: int | None = None, code: str = "color_code") -> dict:
    """Run ``decoder`` on ``circuit`` and return real metrics.

    Returns a dict with num_detectors, num_observables, throughput (decodes/s),
    logical_error_rate (+ 95% CI) for the pyMatching path. For the Ising path,
    it loads the model and raises until the plugins are wired.
    """
    sampler = circuit.compile_detector_sampler(seed=seed)
    t0 = time.perf_counter()
    detectors, observable_flips = sampler.sample(shots=shots, separate_observables=True)
    sample_time = time.perf_counter() - t0
    num_detectors = detectors.shape[1]
    num_observables = observable_flips.shape[1]
    num_measurements = int(getattr(circuit, "num_measurements", 0) or 0)

    if decoder == "ising":
        # Real model load happens here; decode raises until plugins wired.
        decode_ising(circuit, detectors, model_size, code)
        raise SystemExit("unreachable")  # pragma: no cover

    # --- classical global decoders (real) ---
    t0 = time.perf_counter()
    if decoder == "chromobius":
        preds = decode_chromobius(circuit, detectors)
    else:
        preds = decode_pymatching(circuit, detectors)
    decode_time = time.perf_counter() - t0
    errors = np.any(preds != observable_flips, axis=1)
    ler = float(errors.mean())
    ler_ci = _bootstrap_ci(errors, n_iter=1000, seed=seed)
    throughput = shots / decode_time if decode_time > 0 else float("inf")

    return {
        "circuit": circuit_name,
        "decoder": decoder,
        "distance": distance,
        "num_measurements": num_measurements,
        "shots": shots,
        "num_detectors": num_detectors,
        "num_observables": num_observables,
        "sample_time_s": round(sample_time, 4),
        "decode_time_s": round(decode_time, 4),
        "throughput_decode_s": round(throughput, 2),
        "logical_error_rate": ler,
        "logical_error_rate_ci95": ler_ci,
        "seed": seed,
    }


def _bootstrap_ci(errors: np.ndarray, n_iter: int, seed: int) -> list:
    """95% CI on the logical error rate via bootstrap (machine-independent)."""
    import random

    rng = random.Random(seed)
    arr = errors.tolist()
    n = len(arr)
    if n == 0:
        return [float("nan"), float("nan")]
    means = sorted(_mean(rng.choices(arr, k=n)) for _ in range(n_iter))
    lo = means[int(0.025 * n_iter)]
    hi = means[int(0.975 * n_iter)]
    return [float(lo), float(hi)]


def _mean(xs) -> float:
    return sum(xs) / len(xs)


# ============================================================
# CLI
# ============================================================
def _self_test() -> None:
    """Tiny run to sanity-check the stim+pymatching pipeline (real numbers)."""
    if stim is None or pymatching is None:
        raise SystemExit("self-test needs `pip install stim pymatching`.")
    circ = build_circuit("surface_code", distance=3, rounds=3, noise=DEFAULT_NOISE)
    res = measure(circ, "pymatching", shots=200, seed=42, model_size="fast",
                  circuit_name="surface_code_d3_self_test", distance=3)
    print(json.dumps(res, indent=2, ensure_ascii=False))


def main() -> None:
    p = argparse.ArgumentParser(description="Ising vs pyMatching benchmark (Phase 1)")
    p.add_argument("--decoder", choices=["ising", "pymatching", "chromobius", "both"],
                   default="pymatching",
                   help="pymatching=surface code 的匹配解码器；"
                        "chromobius=色彩码的全局解码器；both=依次跑 ising 与 pymatching")
    p.add_argument("--code", choices=["surface_code", "color_code", "custom"],
                   default="surface_code", help="code family (default surface_code for reproducibility)")
    p.add_argument("--basis", choices=["X", "Z"], default="X",
                   help="memory basis (color_code; surface_code is always memory-Z)")
    p.add_argument("--nvidia-code-dir", default=None,
                   help="path to <NVIDIA/ising-decoding>/code (for --code color_code)")
    p.add_argument("--circuit-file", default=None, help="custom .stim file (with --code custom)")
    p.add_argument("--distance", type=int, default=3, help="code distance")
    p.add_argument("--rounds", type=int, default=None, help="number of syndrome rounds (default = distance)")
    p.add_argument("--shots", type=int, default=1000, help="number of decoding shots")
    p.add_argument("--noise", type=float, default=DEFAULT_NOISE, help="depolarization / flip probability")
    p.add_argument("--model-size", choices=["fast", "accurate"], default="fast")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save", action="store_true", help="write results to results/")
    p.add_argument("--self-test", action="store_true", help="tiny sanity run")
    args = p.parse_args()

    if args.self_test:
        _self_test()
        return

    # dependency guard (so missing deps give a clear message, not a traceback / fake data)
    if stim is None:
        raise SystemExit("[missing deps] stim not installed: `pip install stim`.")

    rounds = args.rounds or args.distance
    circuit = build_circuit(args.code, args.distance, rounds, args.noise, args.circuit_file,
                            basis=args.basis, nvidia_code_dir=args.nvidia_code_dir)
    circuit_name = f"{args.code}_d{args.distance}_r{rounds}_{args.noise}"

    decoders = {
        "pymatching": ["pymatching"],
        "chromobius": ["chromobius"],
        "ising": ["ising"],
        "both": ["ising", "pymatching"],
    }[args.decoder]
    results = {}
    for dec in decoders:
        print(f"\n===== decoder={dec} | code={args.code} d={args.distance} shots={args.shots} =====")
        try:
            res = measure(circuit, dec, args.shots, args.seed, args.model_size, circuit_name,
                          distance=args.distance, code=args.code)
            results[dec] = res
            print(json.dumps(res, indent=2, ensure_ascii=False))
        except NotImplementedError as e:
            print(f"[skip] {e}")
        except RuntimeError as e:
            print(f"[error] {e}")
    if not results:
        raise SystemExit("no decoder produced results (check dependencies / wiring).")

    if args.save:
        RESULTS.mkdir(exist_ok=True)
        out = RESULTS / f"bench_{args.code}_d{args.distance}.json"
        out.write_text(
            json.dumps({"meta": vars(args), "results": results},
                       indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[save] {out}")


if __name__ == "__main__":
    main()
