# 实测结果（results/）

> 本文件只记录**实际跑出来**的数字，并明确标注哪些还没跑通。
> 不引用官方论文数字冒充本项目结果。
>
> - 完整网格（自动生成、勿手改）：[`measured_tables.md`](measured_tables.md)
> - 机器可读原始行：`sweep_*.jsonl`（每行含 `seed`、`shots`、环境指纹）、`latency_*.json`
> - 论文（英文，13 页）：[`../paper/main.pdf`](../paper/main.pdf)

---

## 0. 一句话汇总

| 项目 | 结果 | 状态 |
|---|---|---|
| Surface code 阈值（uniform circuit-level depolarizing，rounds = d） | **1.2% – 1.5%**（d=3 与 d=9 曲线在该区间交叉） | ✅ 实测 |
| Surface code LER/round @ p=0.3% | **1.85e-3 / 6.41e-4 / 1.50e-4 / 7.78e-5**（d=3/5/7/9） | ✅ 实测 |
| Surface code 抑制因子 Λ（每两个码距） | **3.0** @ p=0.3%（5.5 @ p=0.2%） | ✅ 实测 |
| 三角色彩码 + Chromobius（NVIDIA superdense Si1000 电路） | 趋势复现；绝对值系统性**低于**官方曲线（比值 0.80 @0.1% → 0.49 @0.4%） | ✅ 实测（差异已解释） |
| 单次解码延迟（CPU 单核，batch=1） | PyMatching **17.85→42.10 µs**（d=3→9）；Chromobius **180.55→3540.90 µs**（d=5→11） | ✅ 实测 |
| 种子稳定性（seeds 1/2/3） | d=5 p=0.3%：surface ±1.8%，colour ±1.0% | ✅ 实测 |
| Ising 3D-CNN 预解码器 LER / 加速比 | **无**（checkpoint gated，未取权重） | ⛔ 未实测 |
| GPU 延迟 / 346× 级提升 | **无**（本仓库全 CPU） | ⛔ 不适用 |

硬件：Windows / 12th Gen Intel i7-1260P（16 逻辑核）、无 GPU；`stim 1.16.0`、`pymatching 2.4.0`、`chromobius 1.1.1`、`numpy 2.4.4`。

---

## 1. Surface code：阈值以上的完整扫描

命令（32 格 + 阈值以上的 20 格）：

```bash
python scripts/sweep_bench.py --code surface_code --decoder pymatching \
    --distances 3 5 7 9 --p-list 1e-3,2e-3,3e-3,4e-3,5e-3,6e-3,8e-3,1e-2
python scripts/sweep_bench.py --code surface_code --decoder pymatching \
    --distances 3 5 7 9 --p-list 1.2e-2,1.5e-2,2e-2,2.5e-2,3e-2 \
    --out results/sweep_surface_code_pymatching_highp.jsonl
```

- 电路：`stim.Circuit.generated("surface_code:rotated_memory_z")`，`rounds = d`，
  **四个噪声参数都设为同一个 p**（Clifford 去极化、轮间数据去极化、测量翻转、复位翻转）。
  这是「均匀电路级去极化」口径，阈值与口径强相关，不要拿它和别的口径的阈值直接比。
- 解码器：PyMatching（稀疏 Blossom MWPM），DEM 用 `decompose_errors=True`。
- 每格 20 000 shots、seed 42；95% 区间用 **Wilson score**，不是 bootstrap。
- 全表见 [`measured_tables.md`](measured_tables.md#surface-code-pymatching-memory-z-rounds--d-20-000-shots-seed-42)。

**观察**

1. p=0.3% 时 LER/round = 1.85e-3 → 6.41e-4 → 1.50e-4 → 7.78e-5（d=3/5/7/9），
   每两个码距约 3×，与 log-LER 对 d 的线性拟合一致（R²=0.982）。
2. **阈值交叉**：p=1.2% 时 d=3 与 d=9 已无法区分（2.71e-2 vs 2.61e-2，区间重叠），
   p=1.5% 时顺序反转（3.92e-2 vs 4.51e-2）。所以本口径阈值在 **1.2%–1.5%**。
   这说明测量装置能"输"也能"赢"，比"某个 p 上 LER 随 d 下降"强得多。
3. **饱和陷阱（重要）**：p ≥ 2% 时总失败概率达到 0.4–0.6，
   `p_round = 1-(1-p_total)^(1/r)` 的换算开始失真，d=9 会**看起来更好**（见全表 2.5%/3% 行）。
   这是换算伪影，不是物理。脚本遇到 `ler_total > 0.25` 会打印警告，
   图表与论文一律排除这些点，但**原始行保留**在 JSONL 里以便复查。

---

## 2. 三角色彩码 + Chromobius：复现形状，量化偏差

```bash
python scripts/sweep_bench.py --code color_code --decoder chromobius \
    --nvidia-code-dir /path/to/ising-decoding/code \
    --distances 5 7 9 11 --p-list 1e-3,2e-3,3e-3,4e-3 --compare-oracle
```

- 电路来自 **NVIDIA 自己的生成器**（`qec/color_code/reference_superdense_noise.py`），
  Si1000 噪声族、`current` 指令语义、nearest-neighbor superdense 调度、X 记忆、`rounds = 4d`。
- 全局解码器 **Chromobius**（DEM 不分解，保留超边）。
- 对照对象是官方仓库里自带的 `PAPER_SUPERDENSE_SI1000_ORACLE`（**从论文 PGF 图里提取的**数值，
  已归档在 `scripts/nvidia_oracle.py`，并注明来源与"不可当成本仓库结果"）。

| p | 本仓库/官方（跨 d 平均） | 说明 |
|---|---|---|
| 0.1% | **0.80** | d=7 时几乎重合（0.95） |
| 0.2% | **0.81** | |
| 0.3% | **0.69** | |
| 0.4% | **0.49** | 偏差最大（d=11 时 0.35） |

**为什么会系统性偏低（而不是等于官方）**

偏差随 p 增大，这排除了"单位/口径写错"（那会是常数因子），指向**少了一个噪声通道**。
原因写在官方生成器自己的注释里：它**故意省略了 post-`MR` 的 reset 翻转**，
因为该额外 2p 制备故障会在该探测器布局上产生 Chromobius 无法表示的同基超边。
我们驱动同一个生成器，因此继承了这一省略 —— 电路比论文口径"更安静"，且 p 越大差越多。
**结论**：趋势与斜率复现，绝对值不可直接与官方曲线互比；
这是一条可被任何人用同一命令复算/否证的**建模差异**，比强行凑出一个"复现成功"更有用。

**同时观测到**：p=0.3%（正是 checkpoint 的训练 p）时色彩码离自身阈值很近 ——
d=5 的 1.34e-2 与 d=11 的 9.24e-3 只差 1.5×，而 p=0.1% 时同一跨度差约 30×。
这正是"预解码器在此区间价值最大"的原因，也意味着只在 p=0.1% 评估会显得远不如宣传。

**基对照**：Z 记忆（d=5/7，p=0.2%/0.3%）比 X 记忆 LER 高约 20%
（如 d=5 p=0.3%：1.60e-2 vs 1.34e-2）。官方曲线只给 X 记忆，我们的比较只用 X，Z 仅作对照。

---

## 3. 解码延迟：预解码器真正要打败的东西

```bash
python scripts/bench_latency.py --distances 3 5 7 9
python scripts/bench_latency.py --code color_code --distances 5 7 9 11
```

单次调用（batch = 1，单核 CPU，p=0.3%）：

| 解码器 | d | 中位延迟 | p99 | 批量摊薄（µs/shot） |
|---|---|---|---|---|
| PyMatching | 3 | 17.85 µs | 38.01 µs | 0.62 |
| PyMatching | 9 | 42.10 µs | 87.42 µs | 22.76 |
| Chromobius | 5 | 180.55 µs | 460.60 µs | 171.07 |
| Chromobius | 11 | 3540.90 µs | 6822.94 µs | 3707.58 |

**两个必须分开说的事实**

1. **PyMatching 的单次数字被解释器开销支配**：d=3 时批量摊薄只有 0.62 µs/shot，
   但一次 Python 调用要 17.85 µs（**29×**）。所以这一列测的是"Python 级控制环"的成本，
   不是匹配算法本身。
2. **Chromobius 的两个数字几乎重合**（d=5 时 1.1×），说明它测的就是解码器本身：
   d=11 单次 3.54 ms，比 ~1 µs 的超导纠错周期高 **2–3 个数量级**。

**含义**：色彩码（本项目目标码族）在有用码距下，单靠 CPU 全局解码器根本无法进入实时预算；
预解码器不是"锦上添花的优化"，而是唯一出路 —— 也因此它自己的前向必须硬件加速，
这与官方"CPU 推理不代表解码器性能"的说明一致。

**口径提醒**：以上全是 CPU 数字，与官方 GB300 的 GPU 数字**不可并列比较**。

---

## 4. 可复现性：换种子

同一格用 seeds 1/2/3 各跑 20 000 shots：

| 码族 | d | LER/round 均值 ± sd | 离散度 | 错误数合计 |
|---|---|---|---|---|
| surface | 5 | 6.44e-4 ± 1.16e-5 | 1.8% | 193 |
| surface | 7 | 2.03e-4 ± 5.07e-5 | 25.1% | 85 |
| colour | 5 | 1.36e-2 ± 1.29e-4 | 1.0% | 14341 |
| colour | 7 | 1.13e-2 ± 3.79e-5 | 0.3% | 16383 |

离散度与二项期望 `1/√errors` 同量级（surface d=7 只有 85 个错误，25% 属正常），
没有哪个种子系统偏高/偏低。另已单独验证：不同 seed 产生的探测器流**确实不同**
（sha256 四个种子四份不同哈希），所以"一致"不是参数被忽略的结果。

---

## 5. ⛔ 还没实测：Ising 3D-CNN 预解码器

`--decoder ising` **不会产出任何 LER**，这是有意设计（宁可不给数字，也不给假数字）。
三个公开 checkpoint 都是 gated，且官方管线不接受裸张量：

1. **权重受访问控制**：`nvidia/Ising-Decoder-{SurfaceCode-1-Fast,SurfaceCode-1-Accurate,ColorCode-1-Fast}`
   需要先在模型页接受条款，再 `export HF_TOKEN=...`；未授权时 HF 返回 401/403。
2. **管线不可"喂张量"**：数据由官方 datapipe 在内存生成，色彩码还需
   `qec/precompute_dem.py --code color` 预计算 augmented DEM bundle，
   最后接 Chromobius/PyMatching。手工复刻几乎必然与官方数字不一致
   → 正确做法是驱动官方仓库，见 [`../bench_official/README_RUN.md`](../bench_official/README_RUN.md)。
3. **GPU 延迟**：即使拿到权重，CPU 时序也不能与官方 GB300 数字比较（模型卡明确说明）。

补上这一步是机械工作（接条款 → 设 token → 在 Linux GPU 机器跑 `run_bench.sh all`），
不需要新科学。**在那之前，所有 AI 侧数字（包括" >300×"）都只能说成"官方的"，不是本项目的结果。**

### 关于 347× / 356×

官方材料并不只有"347×"一个数字，引用时必须说清出处：

- 官方 blog / 媒体报道：**>300×**（常被转述为 347×）；
- 色彩码 **模型卡**：至少 **2×**，最高 **~356×**，条件是 **d=31、p=0.2%、X 基**；
- 同一份模型卡同时写明训练分布是 p ≈ 4×10⁻³ 的 superdense Si1000，且 347/356× **不是**本仓库数字。

---

## 5b. 为什么色彩码不能改用 stim 原生电路（已实测确认）

|| 检查项 | 实测结果 |
|---|---|---|
| Chromobius 对探测器的要求 | 每个探测器需第 4 个坐标标识基底与颜色（RedX=0, GreenX=1, BlueX=2, RedZ=3, GreenZ=4, BlueZ=5）|
| stim 原生 `color_code:memory_xyz` 给出的坐标 | 只有 3 个 (x, y, t) |
| d=3 / 3 轮时的探测器数 | 9 个，且只有 3 个不同 (x,y) 位置 |
| 能否从 (x,y) 推出颜色 | **不能**：`(x+y)%3 → {1:6, 2:3}`；`(x-y)%3 → 只剩 2 类`；没有任何表达式给出干净的 3 色划分 |

**结论**：颜色无法安全推导，臆测坐标会产出"看起来合理但实际错误"的 LER。
因此保留对 NVIDIA 电路生成器的硬依赖，并给出明确错误指引，而不是悄悄回退到语义不同的电路。

---

## 6. 本轮修掉的仓库缺陷

| 缺陷 | 影响 | 状态 |
|---|---|---|
| 旧 `measure()` 把 `num_measurements` 当码距返回 | d 被报成 33/145/385 | ✅ 已修（历史） |
| 旧 `_load_ising_model` 指向不存在的 `ColorCode-1-Accurate` | 该路径永远失败（HF 404） | ✅ 已修（历史） |
| 把官方 347× 当本仓库指标 | 学术不端风险 | ✅ 已修，并补上 model card 的 ~356× 条件 |
| 结果行没有环境/种子记录 | 跨机器比较不可控 | ✅ 每行 JSONL 带 `seed`/`shots`/环境指纹 |
| CI 口径不统一（旧脚本 bootstrap，新脚本 Wilson） | 同一仓库存两套区间 | ✅ 统一 Wilson（`scripts/qec_metrics.py`）|
| 色彩码噪声族不一致（旧 CLI 用 `legacy`） | 与官方 baseline 口径不同 | ✅ 统一 `si1000` + `current` |
| 高 p 下 per-round 换算饱和会产生"码距越大越好"假象 | 可能误导结论 | ✅ 脚本告警 + 图表排除 + 表格标注 + 论文 §4.1 明写 |
| 电路/解码/统计逻辑分散在多个脚本里 | 易漂移 | ✅ 收敛到 `sweep_bench.run_cell` + `qec_metrics`，`quantum_bench.py` 变成薄封装 |

---

## 7. 复现全部结果

```bash
pip install stim pymatching chromobius numpy matplotlib

# 1) surface code（两段，阈值以下 + 阈值以上）
python scripts/sweep_bench.py --code surface_code --decoder pymatching \
    --distances 3 5 7 9 --p-list 1e-3,2e-3,3e-3,4e-3,5e-3,6e-3,8e-3,1e-2
python scripts/sweep_bench.py --code surface_code --decoder pymatching \
    --distances 3 5 7 9 --p-list 1.2e-2,1.5e-2,2e-2,2.5e-2,3e-2 \
    --out results/sweep_surface_code_pymatching_highp.jsonl

# 2) 色彩码（需先 git clone https://github.com/NVIDIA/ising-decoding）
python scripts/sweep_bench.py --code color_code --decoder chromobius \
    --nvidia-code-dir <repo>/code --distances 5 7 9 11 \
    --p-list 1e-3,2e-3,3e-3,4e-3 --compare-oracle

# 3) 延迟 / 基对照 / 种子
python scripts/bench_latency.py --distances 3 5 7 9
python scripts/bench_latency.py --code color_code --nvidia-code-dir <repo>/code --distances 5 7 9 11
python scripts/sweep_bench.py --code surface_code --decoder pymatching --basis X \
    --distances 3 5 7 --p-list 1e-3,3e-3,5e-3,8e-3 --out results/sweep_surface_code_pymatching_x.jsonl
python scripts/sweep_bench.py --code color_code --decoder chromobius --basis Z \
    --nvidia-code-dir <repo>/code --distances 5 7 --p-list 2e-3,3e-3 \
    --out results/sweep_color_code_chromobius_z.jsonl

# 4) 出图 / 出表 / 出报告（论文里的数字全部来自这里）
python scripts/make_figures.py     # -> paper/figures/*.pdf|png, results/derived_analysis.json
python scripts/make_tables.py      # -> paper/generated/*.tex（论文正文的宏与表）
python scripts/make_report.py      # -> results/measured_tables.md, results/headline.txt
```

全部为确定性：同一 `--seed` 复现同一探测器流；中断后重跑会跳过已完成的格。

---

## 8. 产物清单

| 文件 | 内容 |
|---|---|
| `sweep_surface_code_pymatching.jsonl` | 32 格（d=3/5/7/9 × p=0.1%–1.0%） |
| `sweep_surface_code_pymatching_highp.jsonl` | 20 格（p=1.2%–3%，阈值以上） |
| `sweep_surface_code_pymatching_x.jsonl` | X 记忆对照（d=3/5/7） |
| `sweep_color_code_chromobius.jsonl` | 16 格（d=5/7/9/11 × p=0.1%–0.4%） |
| `sweep_color_code_chromobius_z.jsonl` | Z 记忆对照（d=5/7） |
| `seedcheck_surface.jsonl` / `seedcheck_color.jsonl` | seeds 1/2/3 复现性 |
| `latency_surface_code.json` / `latency_color_code.json` | 单次调用延迟分位 |
| `derived_analysis.json` | Λ 拟合、阈值交叉区间、与官方曲线比值 |
| `measured_tables.md` / `headline.txt` | 自动生成的表格与结论行 |
| `bench_surface_code_d{3,5,7}.json` | **历史产物**（旧脚本、bootstrap 区间、total LER 口径）：保留作为原始记录，当前口径以 `sweep_*.jsonl` 为准 |
