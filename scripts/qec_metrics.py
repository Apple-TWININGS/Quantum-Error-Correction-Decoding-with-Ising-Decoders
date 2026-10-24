"""qec_metrics.py — shared measurement utilities for the QEC benchmark scripts.

Design rules (same honesty contract as ``quantum_bench.py``):

* no fabricated numbers — every reported value comes from a simulated circuit;
* every reported rate carries a confidence interval and its shot count;
* every result row records the environment it was produced in, so a number can
  never be silently compared across machines;
* results are deterministic given ``--seed``.

Statistics
----------
The logical error rate is a binomial proportion (a shot either fails or not),
so the 95% interval is the Wilson score interval rather than a bootstrap
percentile: it is closed-form, behaves correctly at 0 or 1 observed errors, and
does not depend on a resampling seed.

``ler_per_round`` converts a total memory-experiment failure probability over
``n_rounds`` rounds into a per-round rate,

    p_round = 1 - (1 - p_total) ** (1 / n_rounds),

which is the convention used in the color-code literature (and by NVIDIA's own
``benchmarks/bench_color_baseline.py``). A naive ``p_total / n_rounds`` is also
reported (``ler_total_over_rounds``) because NVIDIA's
``evaluation/reference_color_baseline.py`` uses that form for its published
oracle comparison; both are kept so nobody has to guess which is which.
"""

from __future__ import annotations

import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def wilson_ci(errors: int, shots: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion.

    Chosen over a normal approximation because at low LER (the interesting
    regime) the number of observed failures is small and the normal interval
    can go negative.
    """
    if shots <= 0:
        return (float("nan"), float("nan"))
    p = errors / shots
    denom = 1.0 + z * z / shots
    centre = (p + z * z / (2.0 * shots)) / denom
    half = (z * math.sqrt(p * (1.0 - p) / shots + z * z / (4.0 * shots * shots))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def ler_per_round(p_total: float, n_rounds: int) -> float:
    """Convert a total failure probability over ``n_rounds`` into a per-round rate."""
    if n_rounds <= 0 or not (0.0 <= p_total <= 1.0):
        return float("nan")
    if p_total >= 1.0:
        return 1.0
    return 1.0 - (1.0 - p_total) ** (1.0 / n_rounds)


def summarize_counts(
    num_errors: int, *, shots: int, n_rounds: int, extra: dict | None = None
) -> dict:
    """Turn ``num_errors`` failures out of ``shots`` into a metrics row with CIs."""
    num_errors = int(num_errors)
    p_total = num_errors / shots if shots else float("nan")
    ci_lo, ci_hi = wilson_ci(num_errors, shots)
    row = {
        "shots": int(shots),
        "num_errors": num_errors,
        "ler_total": p_total,
        "ler_total_ci95": [ci_lo, ci_hi],
        "n_rounds": int(n_rounds),
        "ler_per_round": ler_per_round(p_total, n_rounds),
        "ler_per_round_ci95": [
            ler_per_round(ci_lo, n_rounds),
            ler_per_round(ci_hi, n_rounds),
        ],
        "ler_total_over_rounds": p_total / n_rounds if n_rounds else float("nan"),
        "std_error": (
            math.sqrt(p_total * (1.0 - p_total) / shots) if shots else float("nan")
        ),
    }
    if extra:
        row.update(extra)
    return row


def summarize_errors(
    errors: np.ndarray, *, shots: int, n_rounds: int, extra: dict | None = None
) -> dict:
    """Convenience wrapper: ``errors`` is the per-shot logical failure vector."""
    return summarize_counts(
        int(np.asarray(errors).sum()), shots=shots, n_rounds=n_rounds, extra=extra
    )


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


def _module_version(name: str) -> str | None:
    try:
        mod = __import__(name)
    except Exception:
        return None
    return getattr(mod, "__version__", "unknown")


def environment_fingerprint() -> dict:
    """Record what produced a number, so rows are never compared across contexts blindly."""
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "stim": _module_version("stim"),
        "pymatching": _module_version("pymatching"),
        "chromobius": _module_version("chromobius"),
        "numpy": np.__version__,
        "torch": _module_version("torch"),
        "cuda_available": _torch_cuda_available(),
        "device": "cpu",
    }


def _torch_cuda_available() -> bool | None:
    try:
        import torch
    except Exception:
        return None
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return None


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def reset_file(path: Path) -> None:
    """Start a sweep from scratch so a re-run cannot silently mix with old rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")
