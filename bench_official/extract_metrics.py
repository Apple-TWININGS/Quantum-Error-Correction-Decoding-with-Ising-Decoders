#!/usr/bin/env python3
"""从 NVIDIA/Ising-Decoding 官方运行产物中抽取真实指标。

设计原则（重要）：
  * 只抽取日志里**真实出现**的数字，抽不到就明确记为 null 并说明原因；
    绝不推断、绝不补齐、绝不引用官方论文数字冒充本仓库实测值。
  * 输出把两类数据严格分开：
      measured          —— 本次实跑产出
      official_reference —— 官方论文/模型卡数字，仅作对照，不是本项目结果

用法:
    python extract_metrics.py --nv-dir ~/ising-bench/ising-decoding \
                              --out-dir ./results
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# 官方参考值（**不是**本仓库实测值，仅用于结果对照表）
# 来源：https://github.com/NVIDIA/ising-decoding  README「Results」一节
# ---------------------------------------------------------------------------
OFFICIAL_REFERENCE = {
    "color_code_model_B_improvement": {
        "note": "官方 GB300 实测；color-code Model B + Chromobius 相对 standalone "
                "Chromobius 的 LER 改善倍数（不是 pyMatching）",
        "values": {"d=5": 1.79, "d=9": 2.88, "d=13": 5.56, "d=17": 13.16,
                   "d=21": 31.21, "d=31": 347.74},
        "source": "NVIDIA/ising-decoding README §Results",
    },
    "model_params": {
        "surface_fast_R9": 0.91e6,
        "surface_accurate_R13": 1.79e6,
        "color_fast_R13": 2.94e6,
        "source": "NVIDIA/Ising README §Models",
    },
}

# 日志里可能出现的关键指标名 → 统一字段名
METRIC_PATTERNS = {
    "ler": [
        r"Logical\s*Error\s*Rate\s*[:=]\s*([0-9.eE+-]+)",
        r"\bLER\b\s*[:=]\s*([0-9.eE+-]+)",
        r"ler\s*[:=]\s*([0-9.eE+-]+)",
    ],
    "ler_reduction_factor": [
        r"LER[_ ]?Reduction[_ ]?Factor\s*[:=]\s*([0-9.eE+-]+)",
        r"improvement\s*(?:factor)?\s*[:=]\s*([0-9.eE+-]+)",
        r"reduction\s*factor\s*[:=]\s*([0-9.eE+-]+)",
    ],
    "pymatching_speedup": [
        r"PyMatching[_ ]?Speedup\s*[:=]\s*([0-9.eE+-]+)",
        r"speedup\s*[:=]\s*([0-9.eE+-]+)",
    ],
    "syndrome_density_reduction": [
        r"SDR\s*[:=]\s*([0-9.eE+-]+)",
        r"[Ss]yndrome\s*[Dd]ensity\s*[Rr]eduction\s*[:=]\s*([0-9.eE+-]+)",
    ],
}

BASELINE_PATTERNS = [
    r"baseline\s*(?:LER)?\s*[:=]\s*([0-9.eE+-]+)",
    r"standalone\s*(?:chromobius|pymatching)\s*(?:LER)?\s*[:=]\s*([0-9.eE+-]+)",
]


def find_logs(nv_dir: Path) -> list[Path]:
    roots = [nv_dir / "outputs", nv_dir / "logs"]
    found: list[Path] = []
    for r in roots:
        if r.is_dir():
            found.extend(sorted(r.rglob("*.log")))
    return found


def grab(patterns: list[str], text: str) -> float | None:
    for p in patterns:
        m = re.search(p, text, flags=re.IGNORECASE)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                continue
    return None


def parse_run_log(path: Path) -> dict:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        return {"log": str(path), "error": f"读取失败: {e}"}

    rec: dict = {"log": str(path)}
    for field, pats in METRIC_PATTERNS.items():
        rec[field] = grab(pats, text)
    rec["ler_baseline"] = grab(BASELINE_PATTERNS, text)

    # 记录实验名与 checkpoint，便于溯源
    m = re.search(r"EXPERIMENT_NAME[=:\s]+([\w.-]+)", text)
    if m:
        rec["experiment"] = m.group(1)
    m = re.search(r"([\w./-]*ising_decoder_[\w.-]*\.safetensors)", text)
    if m:
        rec["checkpoint"] = m.group(1)

    # 是否真的跑出了结论：三个核心指标至少命中一个才算有效
    rec["has_result"] = any(
        rec.get(k) is not None
        for k in ("ler", "ler_reduction_factor", "pymatching_speedup",
                  "syndrome_density_reduction")
    )
    return rec


def try_tensorboard(nv_dir: Path) -> dict | None:
    """可选：若装了 tensorboard/tbparse，从 event 文件补抽标量。"""
    try:
        from tensorboard.backend.event_processing import event_accumulator  # type: ignore
    except Exception:
        return None

    scalars: dict[str, float] = {}
    for ev in sorted(nv_dir.rglob("events.out.tfevents*")):
        try:
            ea = event_accumulator.EventAccumulator(
                str(ev), size_guidance={event_accumulator.SCALARS: 0})
            ea.Reload()
            for tag in ea.Tags().get("scalars", []):
                vals = ea.Scalars(tag)
                if vals:
                    scalars[tag] = vals[-1].value
        except Exception:
            continue
    return scalars or None


def env_snapshot() -> dict:
    snap = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
    }
    try:
        import torch  # type: ignore
        snap["torch"] = torch.__version__
        snap["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            snap["gpu"] = torch.cuda.get_device_name(0)
            snap["cuda_version"] = torch.version.cuda
    except Exception as e:
        snap["torch_error"] = str(e)

    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version",
                              "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=15)
        if out.returncode == 0:
            snap["nvidia_smi"] = out.stdout.strip()
    except Exception:
        pass
    return snap


def main() -> int:
    ap = argparse.ArgumentParser(description="抽取官方 Ising 运行指标")
    ap.add_argument("--nv-dir", required=True, help="NVIDIA/ising-decoding 路径")
    ap.add_argument("--out-dir", required=True, help="输出目录（本仓库 results/）")
    args = ap.parse_args()

    nv_dir = Path(os.path.expanduser(args.nv_dir)).resolve()
    out_dir = Path(os.path.expanduser(args.out_dir)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not nv_dir.is_dir():
        print(f"[错误] 官方仓不存在: {nv_dir}", file=sys.stderr)
        return 1

    logs = find_logs(nv_dir)
    print(f"[扫描] 找到 {len(logs)} 个日志文件")
    runs = [parse_run_log(p) for p in logs]
    valid = [r for r in runs if r.get("has_result")]

    if not valid:
        print("\n[警告] 没有任何日志包含可识别的指标。可能原因：")
        print("  1) inference 尚未运行成功（检查 outputs/<exp>/run.log）")
        print("  2) 日志格式与预期不同 —— 请贴一段 run.log，我按真实格式改正则")
        print("  3) 结果为 0（模型未生效）—— 这本身也是需要记录的结论")
        print("\n所有日志的原始扫描结果已写入，供排查：")

    tb = try_tensorboard(nv_dir)
    if tb:
        print(f"[tensorboard] 抽到 {len(tb)} 个标量")

    report = {
        "schema": "ising_benchmark_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "environment": env_snapshot(),
        "nvidia_repo": str(nv_dir),
        "measured": {
            "runs": runs,
            "runs_with_result": len(valid),
            "tensorboard_scalars": tb,
        },
        "official_reference": OFFICIAL_REFERENCE,
        "honesty_note": (
            "measured 段为本次实跑抽取；official_reference 段来自官方 README，"
            "仅作对照，不得作为本项目实测结果引用。"
            "缺失的指标一律为 null，未做任何推断或补齐。"
        ),
    }

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"benchmark_{stamp}.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                        encoding="utf-8")

    # 同时在固定路径留一份 latest，便于 README 引用
    latest = out_dir / "benchmark_latest.json"
    latest.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                      encoding="utf-8")

    print(f"\n[写出] {out_path}")
    print(f"[写出] {latest}")

    if valid:
        print("\n=== 本次实测 ===")
        hdr = f"{'experiment':<34}{'LER':>12}{'reduction':>12}{'speedup':>10}"
        print(hdr)
        print("-" * len(hdr))
        for r in valid:
            def fmt(v, nd=6):
                return "—" if v is None else f"{v:.{nd}g}"
            print(f"{str(r.get('experiment') or Path(r['log']).parent.name):<34}"
                  f"{fmt(r.get('ler')):>12}"
                  f"{fmt(r.get('ler_reduction_factor'), 4):>12}"
                  f"{fmt(r.get('pymatching_speedup'), 4):>10}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
