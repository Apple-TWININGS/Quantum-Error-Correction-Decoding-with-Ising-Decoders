# 量子纠错解码（Ising Decoding）

> 用 NVIDIA 的 **Ising Decoding**（AI 量子纠错预解码器）做**实时量子纠错**，目标：激活因缺乏快速解码器而被"雪藏"的**三角形颜色代码（Triangular Color Code）**。
>
> 从复现官方基准（对比全局解码器）到硬件集成（延迟预算权衡），再到探索性微调，逐步推进实时量子纠错的工程化。
>
> **English version:** see [README.en.md](README.en.md).
> **论文（英文，20 页，含全部实测图）**：[`paper/main.pdf`](paper/main.pdf) ｜ 源码 [`paper/main.tex`](paper/main.tex)
>
> **口径（先定死，后面不再重复）**：本仓库的 **LER 一律指 per round**（每轮出现一次逻辑失败的概率），
> 每格 **20 000 shots**，全部给 **95% Wilson 区间**；表中凡写 "LER" 而未特别说明者皆为 per round。
>
> **本仓库实测（CPU，可复现）**：
> - **Surface code 阈值 1.27%**（95% 区间 **1.23%–1.32%**，由曲线拟合求交 + bootstrap 给出；
>   边界处两比例检验：1.2% 时 p=1.6e-1 不显著、1.5% 时 p=7.6e-9 显著反转）；
>   p=0.3% 下每轮 LER = **1.85e-3 / 6.41e-4 / 1.50e-4 / 7.78e-5**（d=3/5/7/9），
>   **Λ ≈ 3.0（2.9–3.5，留一码距重拟合）**；
> - **三角色彩码 + Chromobius**（驱动 NVIDIA 自己的 superdense Si1000 电路）：趋势复现官方曲线，
>   绝对值偏低（比值 **0.80→0.49**，等价 p 偏移 **k=1.10–1.18**）；归因**做过实验检验**：
>   补回官方省略的 post-`MR` 2p 故障后 **DEM 权重 ×1.11**、探测密度 ×1.06–1.08、**Chromobius 拒绝**该模型；
> - **单次解码延迟**（单核 CPU，多次重复 + 固定/边际成本拆分）：PyMatching **4.60→16.90 µs**（d=3→9）、
>   Chromobius **157.70→3548.05 µs**（d=5→11）—— 比 ~1 µs 纠错周期高 2–3 个数量级；
> - **预解码器全链路**（公开 stand-in）：oracle 单元测试 **LER 精确为 0**，部分 oracle 单调插值；
>   弱 MLP stand-in **比 MWPM 更差**（负结果），但证明测量装置能分辨预解码器质量。
>
> 数字与命令见 [`results/RESULTS.md`](results/RESULTS.md)。**AI 侧已经用官方权重 + 官方管线在 A800 上实测**
> （[`results/nv_ai_side.md`](results/nv_ai_side.md)）：权重公开、开放许可、auto-gated（1.8–5.9 MB），已下载并跑通。
> 两族的结论**分开写**，不合并成一个 headline：
> - **colour 稳过且随 d 增长**：d=9 为 2.36×（z=70）、d=13 为 **4.62×**（z=49），均明显超过官方"至少 2×"；
> - **surface 靠大码距才过**：d=13 为 1.58×（p=0.003）；p=0.006 下 d=13/17 为 1.69×/1.86×（**低于 2×**）；
>   **d=21 为 2.10–2.25×（三次独立抽样 2.25 / 2.25 / 2.10，最低值仍在 2× 之上；主引用 2.10×，z=29.5，p=2.4e-191），
>   余量只有 5–12%**。
> 论文对应状态词：colour = `measured and met`；surface d≤17 = `below the stated claim`、d=21 = `met`。

---

## 论文

| 文件 | 说明 |
|---|---|
| [`paper/main.pdf`](paper/main.pdf) | 可直接阅读的 PDF（20 页，英文） |
| [`paper/main.tex`](paper/main.tex) | LaTeX 源码；**正文数字全部来自 `paper/generated/macros.tex` 的宏，没有手抄数字** |
| [`paper/generated/`](paper/generated/) | 由 `scripts/make_tables.py` 从 `results/*.jsonl` 自动生成的宏与表格（勿手改） |
| [`paper/figures/`](paper/figures/) | 由 `scripts/make_figures.py` 从实测行生成的矢量图（PDF + PNG） |
| [`paper/refs.bib`](paper/refs.bib) | 参考文献（arXiv/期刊信息已核对） |

重建：

```bash
python scripts/make_figures.py && python scripts/make_tables.py
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

论文的立场是"测到的照实写，没测到的也照实写"：它报的是**基线**（MWPM / Chromobius）、**阈值**、
**方差与置信区间**、**单次延迟**，以及**明确的越界清单**（surface 在 d≤17 低于声称、no GB300 对比、d=31 未及）。

---

## 我做了什么、测到了什么

我实现了确定性、可复现的测量装置，并**自己把基线跑了一遍**，而不是引用官方数字：

1. **测量装置**：`scripts/sweep_bench.py`（p×d 扫描）、`scripts/bench_latency.py`（单次延迟，多次重复）、
   `scripts/qec_metrics.py`（Wilson 区间、per-round 换算、环境指纹）。每一行结果都带
   `seed`、`shots`、版本与机器描述，中断可续跑。
2. **Surface code 基线 + 阈值（带统计检验）**：52 格；用 per-round 两比例检验（delta 法、Holm 校正）
   确认 1.2% 处不显著（p=1.6e-1）、1.5% 处显著反转（p=7.6e-9），再由曲线拟合求交 + bootstrap 得
   **阈值 1.27%（1.23–1.32%）**；**Λ ≈ 3.0（2.9–3.5）**，留一码距重拟合。
   同时发现并单独写出一处**能推翻别人结论的方法学陷阱**：p ≥ 2% 时 per-round 换算会误排距离
   （见下节"饱和陷阱"，附实测反例表）。
3. **色彩码基线 + 归因实验**：用 NVIDIA 自己的生成器得 16 格 Chromobius 结果，与官方 PGF 曲线逐格对照；
   **不止"看起来一致"**：补回官方省略的 post-`MR` 2p 故障后 DEM 权重 ×1.11、密度 ×1.06–1.08，
   且 Chromobius **拒绝**该模型（报同基超边）—— 厂商理由被复现；再从 LER 比较独立反推 **k=1.10–1.18**，
   与故障注入同量级。无法解码故障版模型这一点，论文中明确写成"未闭合"。
4. **延迟**：多次独立重复 + 实测端点（单次 `t(1)` vs 大批摊薄），**不用**会被大 N 点主导的线性拟合；
   报告重复间范围，并说明 Chromobius 批量反而更慢、PyMatching 在 d=3 时单次成本被解释器支配。
5. **预解码器全链路（负结果）**：用公开 stand-in 跑通 pre-decoder → residual → MWPM，
   oracle 单元测试 LER **精确为 0**、部分 oracle 单调插值（两者任一记账错误都会失败）；
   弱 MLP 比 MWPM 更差 —— 证明测量装置能分辨预解码器质量，缺的从来不是方法。
6. **官方权重 + 官方管线（A800 GPU 实测）**：下载三个 checkpoint（1.8–5.9 MB，开放许可、auto-gated），
   用 NVIDIA 自己的代码跑：
   - **colour + Colour B（R=13）**：d=9 为 5.08e-2 → 2.15e-2 = **2.36×**（20322→8600 失败 / 400k shots，z=70）；
     d=13 为 4.67e-2 → 1.01e-2 = **4.62×**（4673→1012 / 100k shots，z=49）——**达到并超过**官方"至少 2×"，
     且增益随码距上升；同批运行 syndrome 密度降 88–90%、解码加速 4.3–4.8×；
   - **surface + Accurate（R=13）**：d=13（p=0.003）**1.58×**（175→111 / 800k shots）；
     p=0.006 下 d=13 **1.69×**、d=17 **1.86×**、**d=21 2.10–2.25×**（三次抽样：4659→2222 / 400k shots
     为主要一次，p=2.4e-191）——增益随码距上升，**在 d=21 跨过 2×**（余量不大），而 d≤17 仍低于；
   - **surface d=9 + Fast（R=9）**：**无可分辨变化**（0.95×，p=0.29）；
   - **吞吐**复现：管线自报加速 **1.4–3.2×**（surface，d=13/17/21）、**4.3–4.8×**（colour，d=9/13）。
   见 [`results/nv_ai_side.md`](results/nv_ai_side.md) 与 `results/gpu/`。

**边界条件（写清而不是藏起来）**：噪声用公开 config 的 25 参数模型（p=0.003；d=17/21 那组按 p=0.006 精确重建，
并验证在 p=0.003 时与官方逐位一致）；surface 测到 d=21、colour 测到 d=13（厂商称增益随 d 升到 d=31）；
单种子（d=21 有三次独立抽样），且 stim 的 seed 流**不可跨机器复现**。因此"d≤17 低于 2×"只针对我们的条件，
**不构成对 d≥25 的反驳**。

---

## 一个能推翻别人结论的陷阱：饱和陷阱

这段单独拎出来讲，因为它比阈值复现更有方法论价值。

**问题**：把 per-shot 失败率换算成 per-round 率用的是 `1-(1-p)^(1/rounds)`。这个换算术没错，
但**一旦 per-shot 率很大（接近阈值以上），不同 `rounds`（= 不同 `d`）的非线性程度不同**，
换完之后**距离的大小关系会被排反**。

**实测反例**（`scripts/saturation_demo.py` 扫描 64 行原始数据自动找出，表在
[`results/saturation_trap.md`](results/saturation_trap.md)，论文里是 `tab:saturation`）：

| p | d → d+2 | 原始 per-shot LER | per-round LER | per-shot 说谁好 | per-round 说谁好 |
|---|---|---|---|---|---|
| 3.0% | 5 → 7 | 4.43e-1 → 4.94e-1 | 1.10e-1 → 9.26e-2 | d=5 | **d=7** |
| 3.0% | 7 → 9 | 4.94e-1 → 5.02e-1 | 9.26e-2 → 7.45e-2 | d=7 | **d=9** |

读法：p=3% 高于阈值，增大码距**本来就该更差**（原始 per-shot 率单调上升），
但 per-round 列从 d=5 起一路下降，会让人误以为"越大越好"。如果只画 per-round 曲线，
这个 artefact 恰好会把结论**朝"支持我们"的方向推翻**——所以它最危险。

**本仓库怎么处理**：p ≥ 2% 的行打 `†`、脚本告警、**排除在阈值与 Λ 拟合之外**，
原始行保留可复查。论文 §4.1 有对应小节与反例表。

---

## 背景与动机

**量子比特极其脆弱**，纠错是迈向实用化必须攻克的难关。但传统解码算法（如匹配算法）速度跟不上实时需求。

**Ising Decoding** 是 NVIDIA 开源的一系列基于 **3D 卷积神经网络**的**预解码器**，专门用来加速这一过程。官方数据显示：在特定颜色代码和噪声模型下，可将逻辑错误率降低超过 **300 倍**。

> 引用这些数字必须带上出处与适用条件，否则就是误引：
> - 官方 blog / 媒体报道：**>300×**（常被转述为 **347×**）；
> - 色彩码**模型卡**：至少 **2×**，最高 **~356×**，条件是 **d=31、p=0.2%、X 基**，在 GB300 上测得；
> - 两者都是相对 **Chromobius**（**不是** pyMatching）的提升，且都是**官方**结果 —— **不是本仓库的数字**，
>   不得当作本项目指标引用。本仓库自己测到的 AI 侧结论是**分裂的**：colour 稳过（d=9 2.36×、d=13 4.62×）；
>   surface 只在 d=21 才过（2.10–2.25×），d≤17 低于 2×（d=13 1.58×、d=17 1.86×）。见 AI 侧实测一节。

**本项目切入点**：针对**三角形颜色代码**训练一个轻量级 AI 预解码器——这是一种公认高效、但因缺乏快速解码器而被"雪藏"的纠错方案。目标是重新激活它，并量化相对传统解码器的性能提升。

---

## 相关资源（真实开源项目）

| 资源 | 说明 |
|------|------|
| [NVIDIA/ising-decoding](https://github.com/NVIDIA/ising-decoding) | 训练 recipes 仓库 |
| [NVIDIA/Ising](https://github.com/NVIDIA/Ising) | Ising 模型家族仓库 |
| [Ising-Decoder-ColorCode-1-Fast](https://huggingface.co/nvidia/Ising-Decoder-ColorCode-1-Fast) | 官方预训练颜色代码解码器（速度优化版） |
| [NVIDIA Ising 官方页](https://developer.nvidia.com/ising) | 官方产品介绍 |
| [Quantum Computing Report: 347×](https://quantumcomputingreport.com/nvidia-launches-open-ising-decoder-architecture-to-suppress-quantum-color-code-error-rates-by-347x/) | 官方 347× 错误率抑制报告 |

---

## 目录结构

```
量子纠错解码（Ising Decoding）/
├── README.md              # 本文件（研究计划 + 路线图 + 实测摘要）
├── README.en.md           # 英文版（与本文件互为对应）
├── pyproject.toml         # 打包与依赖声明
├── paper/                 # 论文（英文）：main.tex + main.pdf + refs.bib
│   ├── figures/           #   实测生成的矢量图（PDF/PNG，勿手改）
│   └── generated/         #   实测生成的 LaTeX 宏与表格（勿手改）
├── docs/                  # 技术笔记、调研（含 docs/installation.md）
├── data/                  # 训练数据、噪声模型配置
├── models/                # 下载/训练的预解码器权重（已 gitignore）
├── scripts/               # 训练 / 推理 / 测量脚本
│   ├── qec_metrics.py     #   Wilson 区间、per-round 换算、环境指纹（共用）
│   ├── sweep_bench.py     #   (p, d) 扫描：surface+MWPM / colour+Chromobius
│   ├── bench_latency.py   #   单次调用延迟（多次重复 + 固定/边际成本端点）
│   ├── nv_make_samples.py #   按官方格式生成样本（官方电路 + 25 参数噪声，按 p 精确重建）
│   ├── nv_run_inference.py#   驱动官方 surface inference 管线（CPU/GPU 均可）
│   ├── nv_run_color.py    #   驱动官方 colour 管线（Chromobius + augmented-DEM bundle）
│   ├── nv_parse_log.py    #   官方 surface 管线日志 → results/nv_ai_side.json
│   ├── nv_parse_color.py  #   官方 colour 结果 JSON → results/nv_color_ai.json
│   ├── nv_check_baseline.py#  同机连通性检验：官方 baseline vs 本仓库 PyMatching 的失败计数
│   ├── tag_nv_runs.py     #   给 AI 侧运行分配无数字的 LaTeX 宏键
│   ├── threshold_stats.py #   per-round 两比例检验、交叉点 bootstrap、Λ 留一稳健性
│   ├── color_fault_test.py#   故障注入 + 有效 p 偏移（色彩码偏差归因实验）
│   ├── toy_precoder.py    #   预解码器全链路（公开 stand-in + oracle 单测）
│   ├── quantum_bench.py   #   单格 CLI（薄封装；--decoder ising 明确拒绝给假数字）
│   ├── nvidia_oracle.py   #   官方公开数字（仅用于对照，标注为"非本仓库结果"）
│   ├── make_figures.py    #   results/*.jsonl → paper/figures/*.pdf
│   ├── make_tables.py     #   results/*.jsonl → paper/generated/*.tex + 论文宏
│   ├── make_report.py     #   results/*.jsonl → results/measured_tables.md
│   └── download_models.py #   下载官方 Ising 预解码器（HF，auto-gated）
├── bench_official/        # 驱动官方仓库的 benchmark（见 bench_official/README_RUN.md）
└── results/               # 实测结果：JSONL 原始行 + RESULTS.md + 自动生成的表格
```

> 与本项目无关的内容（例如 `.gitignore` 里提到的 `octree_qubo_keyframe.zip`）不属于上面的结构说明，
> 只是碰巧放在同一台机器上，不代表本仓库的组织方式。

---

## 三阶段研究路线图

### 第一阶段：复现与基准测试

**目标**：在标准噪声模型下，复现 Ising 对颜色代码的解码，对比行业标准全局解码器。

> **码族与解码器配对（已更正）**：全局解码器随码族不同，这个区分很重要：
>
> - **Surface code** → **PyMatching**
> - **Color code** → **Chromobius**
>
> 本路线图早期版本把**颜色代码**与 **pyMatching** 对比，那不是 NVIDIA 官方管线使用的配对。

- [x] 实现测量装置 `scripts/sweep_bench.py` + `scripts/qec_metrics.py`（确定性、可复现、每行带
      seed/shots/环境指纹、中断可续跑）；
- [x] 实测 **surface code + PyMatching**：d = 3/5/7/9 × p = 0.1%–3%，共 52 格、每格 20 000 shots；
      定位**阈值交叉在 1.2%–1.5%**，拟合 **Λ ≈ 3.0（2.9–3.5）**（p=0.3%）；
      p=0.3% 下 LER/round = **1.85e-3 / 6.41e-4 / 1.50e-4 / 7.78e-5**；
      产物见 [`results/RESULTS.md`](results/RESULTS.md) 与 `results/sweep_surface_code_pymatching*.jsonl`；
- [x] 实测**三角色彩码 + Chromobius**（驱动 NVIDIA 自己的 superdense Si1000 电路），
      d = 5/7/9/11 × p = 0.1%–0.4% 共 16 格，并与官方 PGF 提取曲线**逐格对照**：
      趋势复现、绝对值偏低（0.80→0.49），**偏差归因已查清**（省略的 post-`MR` reset fault）；
- [x] 实测**单次解码延迟分位**（batch=1，单核 CPU）：PyMatching 17.85→42.10 µs、
      Chromobius 180.55→3540.90 µs，并拆开"解释器开销 vs 解码器本身"；
- [x] 驱动 **Ising 预解码器**并量化提升（**已实测，结论分裂**）：
  colour checkpoint **达标**（d=9 2.36×、d=13 4.62×）；surface 在 d≤17 **未达标**
  （d=13 1.58×、d=17 1.86×、d=9 无可分辨变化）。详见 [`results/nv_ai_side.md`](results/nv_ai_side.md)。

  三个公开 checkpoint 在 HuggingFace 上都是 **auto-gated** 的：在模型页同意条款后**自动批准**
  （无人工审核、不存在被拒绝），随后 `HF_TOKEN` 即可下载。权重本身公开、开放许可
  （NVIDIA Open Model License / OpenMDW-1.1），文件仅 1.83 / 3.60 / 5.90 MB；
  GitHub release 里**没有**权重资产（3 个 release、0 个 asset）。本仓库已下载权重，
  并用官方 `run_inference`（surface）与 `run_color`（colour）跑通，日志在 `results/gpu/`。

  **不要**在 `quantum_bench.py` 里手工复刻预处理/后处理。官方管线用自家 datapipe 在内存中生成
  syndrome，color code 还需要 augmented-DEM 预计算步骤，最后接 Chromobius / PyMatching。
  自己重写既工作量大，也很可能与官方数字不一致。**正确做法是驱动官方仓库**
  （**Do not** hand-roll the pre/post-processing inside `quantum_bench.py` … Drive the official
  repo instead），见 `bench_official/README_RUN.md`。`--decoder ising` 现在会直接打印这套流程并
  以退出码 2 结束，**不会**给出任何编造数字。

- [x] 目标对照（**每个目标都写清相对谁、什么码距/噪声**）：
  - **吞吐**（预解码器+全局解码 相对 只做全局解码，管线自报，A800）：
    - surface：**1.4–3.2×**，d=13/17/21，p=0.006 → ✅ 达标（目标 ≥2.5× 在 d=21 的 3.1× 上成立）；
    - colour：**4.3–4.8×**，d=9/13，p=0.003 → ✅ 达标；
  - **精度**（LER 相对同一管线的 baseline：surface→PyMatching、colour→Chromobius）：
    - colour：d=9 **2.36×**、d=13 **4.62×**（p=0.003）→ ✅ 达标；
    - surface：d=13 **1.58×**（p=0.003）、p=0.006 下 d=13/17 **1.69×/1.86×** → ❌ 低于 2×；
      d=21 **2.10–2.25×**（p=0.006）→ ✅ 达标（余量 5–12%）。

**预训练模型规格（已更正）**

| 模型 | 参数量 | 感受野 | 全局解码器 |
|---|---|---|---|
| `Ising-Decoder-SurfaceCode-1-Fast` | 0.91M | R=9 | PyMatching |
| `Ising-Decoder-SurfaceCode-1-Accurate` | 1.79M | R=13 | PyMatching |
| `Ising-Decoder-ColorCode-1-Fast` | **2.94M** | R=13 | Chromobius |

> `Ising-Decoder-ColorCode-1-Accurate` **不存在**（HF 返回 404）。
> 本文早前的版本把 "0.9M / 1.8M" 写成颜色代码的 fast/accurate 一对——那两个是 **surface code** 的模型。

**方法**：测量装置采用通用的"确定性、可复现、结果落盘"做法，统计口径统一为
Wilson 95% 区间 + per-round 换算（`scripts/qec_metrics.py`），并强制记录环境指纹。
论文中的每个数字都由 `scripts/make_tables.py` 从 `results/*.jsonl` 生成宏后引用，
**不存在手工抄写的测量值**。

### 第二阶段：硬核系统集成

**目标**：将预解码器嵌入一个模拟的**量子控制环路**，研究**延迟预算**下的权衡。

- [ ] 新建 `quantum_control/` 目录，写一个模拟解码服务（可用 C++/Go 或 Python 异步 I/O 实现）；
- [ ] 对比 **速度优化版（0.91M 参数、R=9）**和**精度优化版（1.79M 参数、R=13）**
      在不同延迟要求（如 <1ms, <10ms）下的表现；

      > 更正前的写法是"速度优化版（0.9M 参数）vs 精度优化版（1.8M 参数）"——那对模型是
      > **surface code** 的（0.91M / R=9 与 1.79M / R=13），不是颜色代码的；颜色代码的 public
      > checkpoint 是 **2.94M / R=13**，没有可配对的 "accurate" 模型。这一版保留旧写法作为历史记录。
      > 注意：这个配对**只适用于 surface code**。颜色代码只有一个公开 checkpoint
      > （`ColorCode-1-Fast`，2.94M，R=13），没有可对比的 color-code "accurate" 模型。
      > 且 `Ising-Decoder-ColorCode-1-Accurate` **不存在**（HF 返回 404）——已更正如下表。

      | 模型 | 参数量 | 感受野 | 全局解码器 |
      |---|---|---|---|
      | `Ising-Decoder-SurfaceCode-1-Fast` | 0.91M | R=9 | PyMatching |
      | `Ising-Decoder-SurfaceCode-1-Accurate` | 1.79M | R=13 | PyMatching |
      | `Ising-Decoder-ColorCode-1-Fast` | **2.94M** | R=13 | Chromobius |

- [ ] **批量推理与并发解码请求的调度**。这是本路线图里最有新意、也最没被认真做过的部分，值得展开：

      真实解码服务和 LLM 推理服务在结构上是同构的——请求按**轮**持续到达（每个 syndrome round
      一次），每个请求有**硬截止时间**（~1 µs），而计算单元（GPU 上的预解码器、CPU 上的
      Chromobius/PyMatching）吞吐有限。于是问题不是"如何解码一个 syndrome"，而是：

      - **可调度单元是什么**：一次 `d` 轮的 shot？单轮？还是把多个 qubit 的同一轮拼成一个 batch？
      - **continuous batching 能不能用**：预解码器是定长卷积、GPU 友好，天然适合拼 batch；
        但 Chromobius 在 CPU 上、且内部已多线程（我们实测批量反而更慢，见延迟一节），
        所以"预解码器异步流水 + 全局解码串行"可能才是可行形态；
      - **截止时间优先还是吞吐优先**：超时丢弃一个 syndrome 等价于一次逻辑错误，
        这跟 LLM 里"超时降级"不一样，不能简单套用；
      - **背压与尾部延迟**：我们已测出固定/边际成本拆分的端点（`t(1)` vs amortised），
        这正是容量规划需要的输入。

      换言之，把"量子解码服务"当成一个 **deadline-driven continuous batching** 问题
      （而不是"跑得快一点"）来建模，比再复现一遍阈值更有新意。这一项还没有测量数据，
      只作为第二阶段的方向记录在这里。

**延迟预算**：系统容许的解码最大耗时。在预算约束下，权衡速度与精度。

### 第三阶段：探索性研究（可选）

**目标**：针对特定硬件架构或操作进行微调。

- [ ] 修改 Ising 的数据生成器，加入**超导噪声模型**的特性（如 T1/T2 退相干）；
- [ ] 针对特定硬件（超导 / 离子阱）微调 Ising Calibration；
- [ ] 探索预解码器与 **CUDA-Q** 平台的混合量子-经典实时控制框架；
- [ ] 探索颜色代码在**晶格手术（Lattice Surgery）**等更复杂逻辑操作中的应用。

---

## 关键概念

- **颜色代码（Color Code）**：一种量子纠错码，高效但历史上缺乏快速解码器；
- **三角形颜色代码（Triangular Color Code）**：本项目重点目标；
- **Ising Decoding**：基于 3D CNN 的预解码器，加速量子纠错；
- **PyMatching**：surface code 的行业标准匹配解码器（对比基线）；
- **Chromobius**：colour code 的行业标准解码器（也能吃超边）；**色彩码拿 PyMatching 当基线是错配对**；
- **逻辑错误率（Logical Error Rate）**：衡量纠错效果的核心指标；本仓库一律报 **per-round** 值并附 95% 区间；
- **Λ**：每两个码距的逻辑错误抑制因子（Λ=3 表示 d 每 +2，**每轮** LER 约降 3 倍）；
  本仓库报 **Λ ≈ 3.0（2.9–3.5）**——这个区间有约 22% 跨度，引用时请带上，不要只写 "Λ=3"。

---

## 环境与依赖

> 具体安装步骤需参考 [NVIDIA/ising-decoding](https://github.com/NVIDIA/ising-decoding) 官方 README（依赖 CUDA/PyTorch、stim、pyMatching 等）。**详见 `docs/installation.md`（完整安装清单，含 CUDA 版 torch）**。

```bash
pip install -e .          # 安装项目依赖（见 pyproject.toml）

# 关键依赖
# - CUDA + PyTorch（GPU 机器先装 CUDA 匹配版：
#   pip install torch --index-url https://download.pytorch.org/whl/cu121）
# - stim（量子电路模拟）
# - pymatching（surface code 基线）
# - chromobius（colour code 基线，本仓库的色彩码实测需要）
# - matplotlib（出图）
pip install stim pymatching chromobius matplotlib

# 色彩码电路必须来自官方生成器（stim 原生色彩码电路缺 Chromobius 需要的颜色坐标）
git clone https://github.com/NVIDIA/ising-decoding.git
export NV_ISING_CODECODE_DIR="$(pwd)/ising-decoding/code"   # 或运行时传 --nvidia-code-dir <repo>/code
```

---

## Roadmap

- [x] 第一阶段 a：确定性测量装置（`sweep_bench.py`/`qec_metrics.py`）+ **surface code 基线**：
      d=3/5/7/9 × p=0.1%–3%，**阈值 1.27%（1.23–1.32%）**（`threshold_stats.py` 的检验与 bootstrap），
      **Λ ≈ 3.0（2.9–3.5）** @ p=0.3%—— 见 `results/RESULTS.md`
- [x] 第一阶段 a′：**色彩码 + Chromobius** 实测 16 格，并与官方 PGF 曲线逐格对照
      （比值 0.80→0.49 ⇔ p 偏移 k=1.10–1.18）；**归因做了实验**（`color_fault_test.py`）：
      补回 post-`MR` 故障 → DEM ×1.11、Chromobius 拒绝
- [x] 第一阶段 a″：**延迟**（多次重复 + 固定/边际端点）：PyMatching 4.60→16.90 µs、
      Chromobius 157.70→3548.05 µs，并报告重复间范围
- [x] 第一阶段 a‴：**预解码器全链路**（`toy_precoder.py`，公开 stand-in）：
      oracle 单测 LER 精确 0、部分 oracle 单调、弱 MLP 比 MWPM 更差（负结果）
- [x] 论文：`paper/main.pdf`（英文 20 页；数字全部由实测数据生成；含"below the stated claim / not attempted"清单）
- [x] 第一阶段 b：**已取得官方权重并在 A800 上用官方管线实测**（colour d=9 **2.36×**、d=13 **4.62×**；
      surface d=13 **1.58×**、d=17 **1.86×**、**d=21 2.10–2.25×**、d=9 无可分辨变化；吞吐 1.4–3.2× 复现）
      ——见 `results/nv_ai_side.md`
- [ ] 第一阶段 b（续）：d=31（surface 与 colour 356× 的条件；colour 侧卡在官方稠密预计算需 224 GiB）
- [ ] 第二阶段：解码服务 + 延迟预算权衡（0.91M vs 1.79M，**surface code** checkpoint；
      旧写法为 "0.9M vs 1.8M 参数"，那对模型属于 surface code，不是颜色代码）
- [ ] 第三阶段：硬件微调 / CUDA-Q 集成 / 晶格手术（探索性）
- [ ] 全程：以 `docs/` 与 `results/` 沉淀可复现的实验记录

---

> 这个项目的意义：不只是做一个项目，而是踏进量子计算最核心的工程前线——用 AI 基础设施能力，复活"颜色代码"。
