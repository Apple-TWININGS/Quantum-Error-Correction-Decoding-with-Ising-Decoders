"""
download_models.py — 下载官方 Ising 预训练解码器

官方实际发布的预训练解码器**只有 3 个**（2026-09 核对）：

    SurfaceCode-1-Fast       0.91M 参数, 感受野 R=9   (全局解码器 PyMatching)
    SurfaceCode-1-Accurate   1.79M 参数, 感受野 R=13  (全局解码器 PyMatching)
    ColorCode-1-Fast         2.94M 参数, 感受野 R=13  (全局解码器 Chromobius)

修复记录：
  * 旧版把 `fast`/`accurate` 都指向 **color code**，并把 0.9M/1.8M 写成 color code
    的参数量——实际那是 **surface code** 的。ColorCode-1-Fast 是 2.94M。
  * 旧版引用的 `nvidia/Ising-Decoder-ColorCode-1-Accurate` **不存在**（HF 404），
    导致 `--size accurate` 必然失败，已移除。
  * 三个模型都是 **gated**：需先在模型页接受条款，并设置 HF_TOKEN，否则返回 401。

用法：
    python scripts/download_models.py                    # 下载全部 3 个
    python scripts/download_models.py --size color_fast  # 只下 color code
    python scripts/download_models.py --size surface_fast
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

HF_REPOS = {
    "surface_fast": "nvidia/Ising-Decoder-SurfaceCode-1-Fast",
    "surface_accurate": "nvidia/Ising-Decoder-SurfaceCode-1-Accurate",
    "color_fast": "nvidia/Ising-Decoder-ColorCode-1-Fast",
}

# 旧调用名的兼容映射。旧版 fast/accurate 指的是 color code，属误标；
# 这里映射到 surface code（正确的那两个），并在使用时给出提示。
LEGACY_ALIASES = {
    "fast": "surface_fast",
    "accurate": "surface_accurate",
}


def download(key: str) -> bool:
    repo = HF_REPOS[key]
    dest = MODELS / key
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[download] {key}: {repo}")
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("  [错误] 需要 huggingface_hub：pip install huggingface_hub")
        return False

    token = os.environ.get("HF_TOKEN") or None
    try:
        snapshot_download(repo_id=repo, local_dir=str(dest), token=token)
        print(f"  [ok] 已下载到 {dest}")
        return True
    except Exception as e:
        name = type(e).__name__
        print(f"  [失败] {name}: {str(e)[:200]}")
        if "Gated" in name or "401" in str(e) or "403" in str(e):
            print(f"  该仓库是 gated（访问受限）。请：")
            print(f"    1) 登录 https://huggingface.co 并在模型页接受条款")
            print(f"       https://huggingface.co/{repo}")
            print(f"    2) 建 Read token：https://huggingface.co/settings/tokens")
            print(f"    3) export HF_TOKEN=hf_xxxxxxxx  后重跑")
        else:
            print(f"  可手动下载: https://huggingface.co/{repo}")
        return False


def main() -> int:
    p = argparse.ArgumentParser(description="下载官方 Ising 预训练解码器")
    p.add_argument("--size", default="all",
                   choices=sorted(set(HF_REPOS) | set(LEGACY_ALIASES) | {"all"}),
                   help="默认 all（下载全部 3 个）")
    args = p.parse_args()

    if args.size == "all":
        keys = list(HF_REPOS)
    elif args.size in LEGACY_ALIASES:
        keys = [LEGACY_ALIASES[args.size]]
        print(f"[提示] --size {args.size} 是旧版命名（原指 color code，属误标），"
              f"已映射为 {keys[0]}。")
    else:
        keys = [args.size]

    ok = sum(download(k) for k in keys)
    print(f"\n完成：{ok}/{len(keys)} 个下载成功")
    return 0 if ok == len(keys) else 1


if __name__ == "__main__":
    raise SystemExit(main())
