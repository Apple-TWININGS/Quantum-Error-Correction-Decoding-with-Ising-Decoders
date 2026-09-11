# Ising 官方仓库基准 —— AutoDL 运行手册

> 目标：用 **NVIDIA 官方 Ising-Decoding 仓库**跑出真实、可复现的
> 逻辑错误率（LER）与解码延迟数字，回填到本仓库的 `results/`。
>
> 本目录**不重写**任何 Ising 算子。官方管线是 Hydra 配置 + 预计算增强 DEM +
> in-memory Chromobius 解码，自己复刻预处理极易与官方结果不一致，因此直接跑官方仓。

---

## 0. 为什么不能沿用 `scripts/quantum_bench.py` 的插件设计

`quantum_bench.py` 假设可以把 Ising 解码器简化成两个插件函数
（`_ising_preprocess` → `(B,T,D,D,C)` 张量，`_ising_postprocess` → 观测翻转）。
官方实现并非如此：

- 数据由 `code/data/` 下的 datapipe 在**内存中**生成（不是喂张量）；
- color code 需要先用 `qec/precompute_dem.py --code color` 预计算 **augmented DEM bundle**；
- 全局解码器是 **Chromobius**（color code）/ **PyMatching**（surface code），
  在 pre-decoder 之后接一个完整解码流程。

所以在 `quantum_bench.py` 里"接两个函数"无法得到官方口径的数字。

---

## 1. 官方模型清单（**只有 3 个**）

| 模型 | 参数量 | 感受野 R | 全局解码器 |
|---|---|---|---|
| `nvidia/Ising-Decoder-SurfaceCode-1-Fast` | 0.91M | 9 | PyMatching |
| `nvidia/Ising-Decoder-SurfaceCode-1-Accurate` | 1.79M | 13 | PyMatching |
| `nvidia/Ising-Decoder-ColorCode-1-Fast` | **2.94M** | 13 | Chromobius |

> ⚠️ **`Ising-Decoder-ColorCode-1-Accurate` 不存在**（HF 404）。
> 旧版 `scripts/download_models.py` 引用了它，已在本手册中修正。
>
> ⚠️ 旧 README 把 `0.9M / 1.8M` 写成 color code 的 fast/accurate，
> 实际那是 **SurfaceCode** 的两个模型；ColorCode-1-Fast 是 **2.94M**。
>
> ⚠️ 官方 347× 是 **color-code Model B** 在 **d=31, p=0.3%** 下
> 相对 **Chromobius**（非 PyMatching）的提升，且在 GB300 上测得。
> 那是官方结果，不是本项目结果，**不要引用为自己的数字**。

---

## 2. 前置：接受 gated 模型条款（**只能人工做**）

三个模型都是 access-controlled。在浏览器里完成：

1. 注册/登录 <https://huggingface.co>
2. 打开并接受条款（每个都要点一次）：
   - <https://huggingface.co/nvidia/Ising-Decoder-SurfaceCode-1-Fast>
   - <https://huggingface.co/nvidia/Ising-Decoder-SurfaceCode-1-Accurate>
   - <https://huggingface.co/nvidia/Ising-Decoder-ColorCode-1-Fast>
3. 建 token：<https://huggingface.co/settings/tokens>（**Read** 权限即可）
4. 在 AutoDL 上：`export HF_TOKEN=hf_xxxxxxxx`

未接受条款时 `hf download` 会返回 401/403。

---

## 3. 在 AutoDL 上运行

### 3.1 建实例

- 镜像：PyTorch 2.x + CUDA 12.x（官方推荐 cu130，cu124 亦可）
- 显存：≥ 24GB 足够（推理用；模型仅 0.9M–2.9M 参数）
- 建议开学术加速，HF 下载会快很多

### 3.2 一键跑

```bash
# 把本目录整个上传，或做成 tar 传上去
cd bench_official
export HF_TOKEN=hf_xxxxxxxx        # 必填
bash run_bench.sh all
```

分阶段跑：

```bash
bash run_bench.sh setup      # 装依赖 + 克隆官方仓
bash run_bench.sh download   # 下载 3 个 gated 模型
bash run_bench.sh surface    # surface code 基准（fast + accurate）
bash run_bench.sh color      # color code 基准（含 DEM 预计算）
bash run_bench.sh extract    # 解析日志 → results/benchmark.json
```

### 3.3 手工等价命令（便于排错）

```bash
git clone https://github.com/NVIDIA/ising-decoding.git
cd ising-decoding

python -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
export TORCH_CUDA=cu130
pip install -r code/requirements_public_inference.txt

pip install -U "huggingface_hub[cli]"
hf auth login --token "$HF_TOKEN"
hf download nvidia/Ising-Decoder-SurfaceCode-1-Fast --local-dir models/
hf download nvidia/Ising-Decoder-SurfaceCode-1-Accurate --local-dir models/
hf download nvidia/Ising-Decoder-ColorCode-1-Fast --local-dir models/

# surface code 推理（R=9）
PREDECODER_SAFETENSORS_CHECKPOINT=models/ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors \
  WORKFLOW=inference EXPERIMENT_NAME=predecoder_surface_fast \
  bash code/scripts/local_run.sh
```

---

## 4. 已知坑（官方 README 明列）

| 现象 | 处理 |
|---|---|
| 容器内 DataLoader 共享内存崩溃 | `export PREDECODER_INFERENCE_NUM_WORKERS=0` |
| `torch.compile` 启动段错误 | `export TORCH_COMPILE=0` |
| 默认评测很重（每基 262144 shots） | 用 `EXTRA_PARAMS="test.num_samples=65536"` 先跑通 |
| 找不到预训练模型 | 把 `.safetensors` 放进 `models/`，或直接给 `PREDECODER_SAFETENSORS_CHECKPOINT` 绝对路径 |
| 多卡 NCCL SIGSEGV（cu128 栈） | 用 cu130，或 `pip install --no-deps --upgrade "nvidia-nccl-cu12>=2.29"` |

**color code 额外注意**：必须先预计算 augmented DEM bundle，否则拿不到结果：

```bash
PYTHONPATH=code python code/qec/precompute_dem.py \
    --code color --distance 9 --n_rounds 9 --basis X --dem_output_dir frames_data
PYTHONPATH=code python code/qec/precompute_dem.py \
    --code color --distance 9 --n_rounds 9 --basis Z --dem_output_dir frames_data
```

并在 `conf/config_public.yaml` 里设 `code: color`。

---

## 5. 产出与回填

### 5.0 先做路径核对（可选，但建议）

```bash
python bench_official/verify_nv_paths.py /path/to/ising-decoding
```

它会核对本目录脚本依赖的 9 条路径与 5 个环境变量是否仍然成立。

**已验证（2026-09，对官方 main 分支浅克隆）**：全部 9 条路径存在；
`conf/config_public.yaml` 第 31 行为 `code: surface  # surface or color`，
第 5.2 节的 `sed` 能正确匹配；`local_run.sh` 引用了 `WORKFLOW` / `EXPERIMENT_NAME` /
`EXTRA_PARAMS` / `PREDECODER_SAFETENSORS_CHECKPOINT` / `CONFIG_NAME`。
官方若改结构，重跑本脚本即可发现。

### 5.1 checkpoint 解析

官方 checkpoint 文件名带版本号（如 `..._v1.0.77_fp16.safetensors`）。
`run_bench.sh` **不硬编码文件名**，而是按
`*surface*fast*` / `*surface*accurate*` / `*color*fast*` 模式解析——
NVIDIA 改版本号不会导致失败。找不到时会打印 `models/` 下实际有哪些文件再退出。

### 5.2 产出

`extract_metrics.py` 会扫描 `outputs/<exp>/run.log` 与 tensorboard 标量，抽出：

- `ler_baseline` / `ler_predecoded`
- `ler_reduction_factor`（>1 表示改善）
- `pymatching_speedup` / `syndrome_density_reduction`
- 运行环境（GPU 型号、torch/CUDA 版本、模型文件、shot 数）

写入本仓库 `results/benchmark_<timestamp>.json`，并打印一张对照表。

> **诚实标注要求**：结果 JSON 里必须区分
> `measured`（本次实跑）/ `official_reference`（官方论文数字，仅供参考）。
> 不要把官方 347× 写成本仓库的实测值。
