#!/usr/bin/env bash
# =============================================================================
# Ising 官方仓库基准 —— 一键运行脚本（AutoDL / Linux）
#
# 用法:
#   export HF_TOKEN=hf_xxxxxxxx
#   bash run_bench.sh all
#
# 分阶段:
#   bash run_bench.sh setup | download | surface | color | extract
#
# 本脚本不重写任何 Ising 算子，只驱动 NVIDIA/Ising-Decoding 官方仓库。
# 详见同目录 README_RUN.md。
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
WORK="${ISING_WORK:-$HOME/ising-bench}"
NV_DIR="$WORK/ising-decoding"
RESULTS_DIR="$REPO_ROOT/results"

# 先跑通再放大：首轮少量 shots，确认管线无误。
SHOTS="${SHOTS:-65536}"

log()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[警告] %s\033[0m\n' "$*" >&2; }
die()  { printf '\033[1;31m[错误] %s\033[0m\n' "$*" >&2; exit 1; }

require_hf_token() {
  if [ -z "${HF_TOKEN:-}" ]; then
    cat >&2 <<'EOF'
[错误] 未设置 HF_TOKEN。

三个 Ising 解码器模型都是 access-controlled（gated），必须：
  1) 登录 https://huggingface.co
  2) 依次打开并接受条款：
       https://huggingface.co/nvidia/Ising-Decoder-SurfaceCode-1-Fast
       https://huggingface.co/nvidia/Ising-Decoder-SurfaceCode-1-Accurate
       https://huggingface.co/nvidia/Ising-Decoder-ColorCode-1-Fast
  3) 在 https://huggingface.co/settings/tokens 建 Read token
  4) export HF_TOKEN=hf_xxxxxxxx
EOF
    exit 1
  fi
}

stage_setup() {
  log "准备环境"
  command -v python >/dev/null || die "找不到 python"
  command -v git    >/dev/null || die "找不到 git"

  mkdir -p "$WORK"
  if [ ! -d "$NV_DIR/.git" ]; then
    log "克隆 NVIDIA/ising-decoding 到 $NV_DIR"
    git clone --depth 1 https://github.com/NVIDIA/ising-decoding.git "$NV_DIR"
  else
    log "官方仓已存在，跳过克隆"
  fi

  cd "$NV_DIR"
  if [ ! -d .venv ]; then
    python -m venv .venv
  fi
  # shellcheck disable=SC1091
  source .venv/bin/activate
  python -m pip install --upgrade pip -q

  # cu130 是官方推荐；浅显起见允许覆盖。
  export TORCH_CUDA="${TORCH_CUDA:-cu130}"
  log "安装 inference 依赖（Stim + PyTorch + chromobius），TORCH_CUDA=$TORCH_CUDA"
  pip install -r code/requirements_public_inference.txt -q

  pip install -U "huggingface_hub[cli]" -q

  # 容器内 DataLoader 共享内存常见崩溃，官方 README 明列。
  export PREDECODER_INFERENCE_NUM_WORKERS="${PREDECODER_INFERENCE_NUM_WORKERS:-0}"

  python - <<'PY'
import torch, sys
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
else:
    print("WARNING: 未检测到 CUDA GPU，推理会非常慢", file=sys.stderr)
PY
  log "setup 完成"
}

stage_download() {
  require_hf_token
  log "下载 gated 模型"
  cd "$NV_DIR"
  # shellcheck disable=SC1091
  source .venv/bin/activate

  mkdir -p models
  # 注意：只有这 3 个解码器模型存在。
  # Ising-Decoder-ColorCode-1-Accurate 不存在（HF 404），不要下载。
  export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"

  hf auth login --token "$HF_TOKEN" >/dev/null 2>&1 || warn "hf auth login 失败，继续尝试匿名下载"

  local models=(
    "nvidia/Ising-Decoder-SurfaceCode-1-Fast"
    "nvidia/Ising-Decoder-SurfaceCode-1-Accurate"
    "nvidia/Ising-Decoder-ColorCode-1-Fast"
  )
  local failed=0
  for m in "${models[@]}"; do
    log "下载 $m"
    if ! hf download "$m" --local-dir models/; then
      warn "$m 下载失败 —— 请确认已在该模型页面点过「接受条款」"
      failed=1
    fi
  done
  [ "$failed" -eq 0 ] || die "有模型下载失败；接受条款后重跑本阶段"

  log "models/ 内容："
  ls -la models/
}

# 按模式解析 checkpoint 文件。官方文件名带版本号（如 ..._v1.0.77_fp16.safetensors），
# 硬编码会在 NVIDIA 发新版时失效，故用 glob 匹配 + 明确报错。
resolve_ckpt() {
  local dir="$1" pattern="$2"
  local hit
  hit=$(find "$dir" -maxdepth 2 -name "$pattern" 2>/dev/null | head -n 1)
  if [ -z "$hit" ]; then
    warn "在 $dir 下找不到匹配 '$pattern' 的 checkpoint"
    warn "已下载的文件："
    find "$dir" -maxdepth 2 -name '*.safetensors' 2>/dev/null | sed 's/^/    /' >&2 || true
    return 1
  fi
  printf '%s' "$hit"
}

# 运行一次 inference 并保留日志
run_inference() {
  local ckpt="$1" exp="$2"; shift 2
  cd "$NV_DIR"
  # shellcheck disable=SC1091
  source .venv/bin/activate
  export PREDECODER_INFERENCE_NUM_WORKERS="${PREDECODER_INFERENCE_NUM_WORKERS:-0}"
  export TORCH_COMPILE="${TORCH_COMPILE:-0}"

  [ -f "$ckpt" ] || die "checkpoint 不存在: $ckpt"

  log "推理: $exp  (shots/basis=$SHOTS)"
  log "checkpoint: $(basename "$ckpt")"
  PREDECODER_SAFETENSORS_CHECKPOINT="$ckpt" \
    WORKFLOW=inference \
    EXPERIMENT_NAME="$exp" \
    EXTRA_PARAMS="test.num_samples=$SHOTS" \
    bash code/scripts/local_run.sh
}

stage_surface() {
  log "surface code 基准（全局解码器 = PyMatching）"
  local m="$NV_DIR/models"
  local ck

  ck=$(resolve_ckpt "$m" '*surface*fast*.safetensors') \
    || die "缺少 SurfaceCode-Fast checkpoint，先跑 download 阶段"
  run_inference "$ck" "predecoder_surface_fast"

  ck=$(resolve_ckpt "$m" '*surface*accurate*.safetensors') \
    || die "缺少 SurfaceCode-Accurate checkpoint，先跑 download 阶段"
  run_inference "$ck" "predecoder_surface_accurate"

  log "surface 完成"
}

stage_color() {
  log "color code 基准（全局解码器 = Chromobius）"
  cd "$NV_DIR"
  # shellcheck disable=SC1091
  source .venv/bin/activate
  export PYTHONPATH=code

  # color code 必须先预计算 augmented DEM bundle，否则拿不到结果。
  log "预计算 augmented DEM bundle (d=9, r=9, X/Z)"
  python code/qec/precompute_dem.py --code color --distance 9 --n_rounds 9 \
      --basis X --dem_output_dir frames_data
  python code/qec/precompute_dem.py --code color --distance 9 --n_rounds 9 \
      --basis Z --dem_output_dir frames_data

  # 公开 config 需要置 code: color
  if grep -qE '^\s*code:\s*surface' conf/config_public.yaml; then
    log "把 conf/config_public.yaml 的 code 改为 color（备份为 .bak）"
    cp -n conf/config_public.yaml conf/config_public.yaml.bak
    sed -i 's/^\(\s*code:\s*\)surface/\1color/' conf/config_public.yaml
  fi

  local ckpt
  ckpt=$(resolve_ckpt "$NV_DIR/models" '*color*fast*.safetensors') \
    || die "缺少 ColorCode-Fast checkpoint，先跑 download 阶段"

  log "color code 推理"
  log "checkpoint: $(basename "$ckpt")"
  PREDECODER_SAFETENSORS_CHECKPOINT="$ckpt" \
    WORKFLOW=inference \
    EXPERIMENT_NAME="predecoder_color_fast" \
    EXTRA_PARAMS="test.num_samples=$SHOTS" \
    bash code/scripts/local_run.sh

  log "color 完成（若要还原 config: mv conf/config_public.yaml.bak conf/config_public.yaml）"
}

stage_extract() {
  log "解析结果 → $RESULTS_DIR"
  cd "$HERE"
  python extract_metrics.py --nv-dir "$NV_DIR" --out-dir "$RESULTS_DIR"
}

case "${1:-all}" in
  setup)    stage_setup ;;
  download) stage_download ;;
  surface)  stage_surface ;;
  color)    stage_color ;;
  extract)  stage_extract ;;
  all)
    stage_setup
    stage_download
    stage_surface
    stage_color
    stage_extract
    ;;
  *) die "未知阶段: $1（可用: setup|download|surface|color|extract|all）" ;;
esac

log "完成"
