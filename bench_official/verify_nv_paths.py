"""核对 bench_official/run_bench.sh 对 NVIDIA/ising-decoding 仓库结构的假设。

任何一条不成立，都会导致用户租了 GPU 之后才失败——所以必须提前验证。
"""
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

NV = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"C:\Users\wangx37\AppData\Local\Temp\nv_ising_check")

# run_bench.sh 中依赖的路径与内容
CHECKS = [
    ("目录存在", "code", "dir"),
    ("目录存在", "conf", "dir"),
    ("inference 依赖清单", "code/requirements_public_inference.txt", "file"),
    ("训练依赖清单(cu12)", "code/requirements_public_train-cu12.txt", "file"),
    ("一键脚本", "code/scripts/local_run.sh", "file"),
    ("公开配置", "conf/config_public.yaml", "file"),
    ("DEM 预计算脚本", "code/qec/precompute_dem.py", "file"),
    ("推理工作流入口", "code/workflows/run.py", "file"),
    ("模型注册表", "code/model/registry.py", "file"),
]

print(f"仓库根: {NV}")
print(f"存在: {NV.is_dir()}\n")

fails = []
for desc, rel, kind in CHECKS:
    p = NV / rel
    ok = p.is_dir() if kind == "dir" else p.is_file()
    print(f"  [{'OK ' if ok else 'FAIL'}] {desc:24} {rel}")
    if not ok:
        fails.append(rel)

# --- 检查 config_public.yaml 里的 code 字段，用于校验 run_bench.sh 的 sed
print("\n--- conf/config_public.yaml 的 code 字段 ---")
cfg = NV / "conf" / "config_public.yaml"
if cfg.is_file():
    text = cfg.read_text(encoding="utf-8", errors="replace")
    for i, ln in enumerate(text.splitlines(), 1):
        if re.match(r"\s*code\s*:", ln) or "surface" in ln.lower() or "color" in ln.lower():
            if len(ln.strip()) < 80:
                print(f"  L{i}: {ln.rstrip()}")
else:
    fails.append("conf/config_public.yaml")

# --- 检查 local_run.sh 支持的 WORKFLOW 取值
print("\n--- local_run.sh 中的 WORKFLOW / 环境变量 ---")
lr = NV / "code" / "scripts" / "local_run.sh"
if lr.is_file():
    t = lr.read_text(encoding="utf-8", errors="replace")
    for var in ["WORKFLOW", "EXPERIMENT_NAME", "EXTRA_PARAMS",
                "PREDECODER_SAFETENSORS_CHECKPOINT", "CONFIG_NAME"]:
        n = len(re.findall(rf"\b{var}\b", t))
        print(f"  {var:36} 出现 {n} 次 {'✓' if n else '✗ 脚本里没有！'}")
        if not n:
            fails.append(f"local_run.sh 未引用 {var}")
    for m in sorted(set(re.findall(r"WORKFLOW[=\s]+([a-z_]+)", t))):
        print(f"      WORKFLOW 取值样例: {m}")
else:
    fails.append("code/scripts/local_run.sh")

print("\n" + "=" * 60)
if fails:
    print("以下假设不成立，需修正 run_bench.sh：")
    for f in fails:
        print(f"  - {f}")
else:
    print("所有路径与变量假设均成立 ✓")
