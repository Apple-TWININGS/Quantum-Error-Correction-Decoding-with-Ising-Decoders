# 实测结果（results/）

> 本文件只记录**实际跑出来**的数字，并明确标注哪些还没跑通。
> 不引用官方论文数字冒充本项目结果。

---

## 1. pyMatching 基线（surface code）— ✅ 已实测

命令：

```bash
python scripts/quantum_bench.py --decoder pymatching --code surface_code \
    --distance <d> --shots 20000 --noise 0.003 --seed 42 --save
```

环境：Windows / CPU（`stim 1.16.0` + `pymatching 2.4.0`，无 GPU）；seed=42。

| 码距 d | 逻辑错误率 LER | 95% CI | 解码吞吐 (decodes/s) | 探测器数 | 产物 |
|---|---|---|---|---|---|
| 3 | **0.00555** | [0.00455, 0.00665] | 2,141,924 | 24 | `bench_surface_code_d3.json` |
| 5 | **0.00320** | [0.00245, 0.00400] | 341,633 | 120 | `bench_surface_code_d5.json` |
| 7 | **0.00105** | [0.00065, 0.00155] | 115,084 | 336 | `bench_surface_code_d7.json` |

**观察**：LER 随码距单调下降（阈值以下的标准行为），吞吐随码距上升而下降
（解码图变大）。数值可用 `--seed` 完全复现。

> 吞吐是**单核 CPU** 数字，不是 GPU 数字。不同机器不可直接比较绝对值，
> 只能比较同一台机器上的相对变化。

---

## 2. Ising 3D-CNN 解码器 — ⚠️ 尚未跑通（预处理/后处理未接通）

`--decoder ising` 目前**不会产出任何 LER**，这是有意的设计
（宁可不给数字，也不给假数字）。当前状态：

1. **模型可下载但受访问控制**。三个官方解码器在 HuggingFace 上均为 gated：
   - `nvidia/Ising-Decoder-SurfaceCode-1-Fast`（0.91M，R=9）
   - `nvidia/Ising-Decoder-SurfaceCode-1-Accurate`（1.79M，R=13）
   - `nvidia/Ising-Decoder-ColorCode-1-Fast`（2.94M，R=13）

   需先接受条款并 `export HF_TOKEN=...`。未授权时脚本现在会给出明确指引，
   而不是抛裸堆栈。

2. **预处理/后处理插件仍未实现**。`scripts/quantum_bench.py` 里
   `_ising_preprocess` / `_ising_postprocess` 是设计好的接入点，但
   **官方管线并非"喂一个张量"那么简单**：数据由官方仓库的 datapipe 在内存中生成，
   color code 还需先用 `qec/precompute_dem.py --code color` 预计算
   augmented DEM bundle，全局解码器是 **Chromobius**（color）/ **PyMatching**（surface）。

   → 结论：**不建议在本脚本里手工复刻这套预处理**，正确做法是直接驱动
   `NVIDIA/Ising-Decoding` 官方仓库跑基准。见 `bench_official/README_RUN.md`。

### 关于 347× 的说明

官方 README 的 347× 是 **color-code Model B** 在 **d=31, p=0.3%** 下
相对 **standalone Chromobius**（**不是** pyMatching）的提升，在 GB300 上测得。
**那是官方结果，不是本仓库的结果**，不得作为本项目指标引用。

---

## 2b. 色彩码 + Chromobius —— 无法在本仓库独立运行（已查清原因）

色彩码的行业标准全局解码器是 **Chromobius**（PyMatching 面向 surface code 的
匹配图，色彩码的图不是匹配图，配对是错的）。

本仓库已接入 `--decoder chromobius`（`decode_chromobius()`），但**电路必须来自
NVIDIA 的生成器**，无法用 stim 原生电路替代。原因已实测确认：

| 检查项 | 实测结果 |
|---|---|
| Chromobius 对探测器的要求 | 每个探测器需第 4 个坐标标识基底与颜色（RedX=0, GreenX=1, BlueX=2, RedZ=3, GreenZ=4, BlueZ=5）|
| stim 原生 `color_code:memory_xyz` 给出的坐标 | 只有 3 个 (x, y, t) |
| d=3 / 3 轮时的探测器数 | 9 个，且只有 3 个不同 (x,y) 位置 |
| 能否从 (x,y) 推出颜色 | **不能**：`(x+y)%3 → {1:6, 2:3}`；`(x-y)%3 → 只剩 2 类`；没有任何表达式给出干净的 3 色划分 |

**结论**：颜色无法安全推导，臆测坐标会产出"看起来合理但实际错误"的 LER。
因此保留对 NVIDIA 电路生成器的硬依赖，并给出明确的错误指引，
而不是悄悄回退到一个语义不同的电路。

> 这是一次**被否决的实现尝试**的记录。曾向 `build_color_code_circuit` 加入
> stim 原生回退，实测不兼容后已撤回——保留记录以免后续重复踩坑。

---

## 3. 本轮修复的仓库缺陷

| 缺陷 | 影响 | 状态 |
|---|---|---|
| `measure()` 把 `circuit.num_measurements` 当作 `distance` 返回 | d=3/5/7 被报成 33/145/385，结果 JSON 不可用 | ✅ 已修（改为由调用方传入真实码距，测量次数单独记为 `num_measurements`）|
| `_load_ising_model` 指向 `Ising-Decoder-ColorCode-1-Accurate` | 该仓库**不存在**（HF 404），该路径永远不可能成功 | ✅ 已修 |
| 模型选择与 `--code` 无关 | surface code 运行也会去下 color code 模型 | ✅ 已修（按 code family 选）|
| gated 仓库未授权时抛裸 `GatedRepoError` 堆栈 | 使用者无法判断该做什么 | ✅ 已修（给出接受条款 + 设 token 的三步指引）|
| 死代码 `_circuit_distance()` 注释与实现不符 | 注释说"报 CLI 的 distance"，实现却返回测量次数 | ✅ 已移除 |

---

## 4. 复现

```bash
pip install stim pymatching
python scripts/quantum_bench.py --decoder pymatching --code surface_code \
    --distance 7 --shots 20000 --noise 0.003 --seed 42 --save
```

Ising 基准请在 GPU 机器上按 `bench_official/README_RUN.md` 执行。
