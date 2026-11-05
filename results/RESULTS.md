# 实测结果（results/）

> 本文件只记录**实际跑出来**的数字，并明确标注哪些还没跑通。
> 不引用官方论文数字冒充本项目结果。
>
> - 完整网格（自动生成、勿手改）：[`measured_tables.md`](measured_tables.md)
> - 结论行（自动生成）：[`headline.txt`](headline.txt)
> - 原始行：`sweep_*.jsonl`（每行含 `seed`/`shots`/环境指纹）、`latency_*.json`、
>   `threshold_stats.json`、`color_fault_test.json`、`toy_precoder_d*.json`
> - 论文（英文，20 页）：[`../paper/main.pdf`](../paper/main.pdf)

---

## 0. 一句话汇总

| 项目 | 结果 | 状态 |
|---|---|---|
| Surface code 阈值（uniform circuit-level depolarizing，rounds = d） | **1.27%**，95% bootstrap 区间 **1.23%–1.32%**；边界处两比例检验：1.2% 时 p=1.6e-1（不显著）、1.5% 时 p=7.6e-9（显著反转） | ✅ 实测 |
| Surface code LER/round @ p=0.3% | **1.85e-3 / 6.41e-4 / 1.50e-4 / 7.78e-5**（d=3/5/7/9） | ✅ 实测 |
| Surface code 抑制因子 Λ | **3.0** @ p=0.3%（LOO 2.87–3.51，对数残差 0.072 dex） | ✅ 实测 |
| 三角色彩码 + Chromobius | 趋势复现；绝对值系统性偏低（比值 0.80→0.49），等价于 **p 偏小 k=1.10–1.18** | ✅ 实测 |
| 偏差归因（故障注入） | 补回官方省略的 post-`MR` 2p 故障 → **DEM 权重 ×1.11**、探测密度 ×1.06–1.08、**Chromobius 拒绝**（同基超边），与 k=1.10–1.18 同量级 | ✅ 实测 |
| 单次解码延迟（CPU 单核，5/3 次重复） | PyMatching **4.60→16.90 µs**（d=3→9）；Chromobius **157.70→3548.05 µs**（d=5→11） | ✅ 实测 |
| 预解码器全链路（公开 stand-in） | oracle 单元测试 **LER=0**（精确）；MLP stand-in 比 MWPM **更差**（d=3：3.39e-3 vs 2.29e-3） | ✅ 实测（负结果） |
| 种子稳定性（seeds 1/2/3） | d=5 p=0.3%：surface ±1.8%，colour ±1.0% | ✅ 实测 |
| Ising 预解码器（surface，A800 GPU） | d=13：**1.58×**（p=0.003）；p=0.006 下 d=13/17 = **1.69×/1.86×**，d=21 = **2.10–2.25×**（三次抽样 2.25/2.25/2.10）；d=9：无可分辨变化 | ✅ 实测：d≤17 低于、**d=21 达标（余量 5–12%）** |
| Ising 预解码器（colour，A800 GPU） | d=9：**2.36×**；d=13：**4.62×**；syndrome 密度 −88~90%，解码 4.3–4.8× | ✅ 实测，**达到并超过**官方"至少 2×" |
| GPU 延迟 / 356× 级提升 | 未做（无 GB300 对比；colour d=31 未跑） | ⛔ 未尝试 |

> 措辞纪律：状态词只有 **measured / reproduced in trend / below the stated claim /
> not attempted**。`surface 在 d≤17 低于声称` 是**我们的条件下的测量结果**，不构成对 d≥21 的反证；
> `not attempted` 是算力与硬件所限，不是"厂商错了"。

硬件（两组）：
- 基线/阈值/延迟/色彩码归因：Windows / 12th Gen Intel i7-1260P（16 逻辑核）、无 GPU；
  `stim 1.16.0`、`pymatching 2.4.0`、`chromobius 1.1.1`、`numpy 2.4.4`。
- AI 侧（§5）：AutoDL 实例 / **NVIDIA A800 80GB**、112 核、`torch 2.8.0+cu128`、Python 3.12；
  权重 fp16、官方管线同版本代码。日志在 [`gpu/`](gpu/)。

---

## 1. Surface code：阈值与抑制

```bash
python scripts/sweep_bench.py --code surface_code --decoder pymatching \
    --distances 3 5 7 9 --p-list 1e-3,2e-3,3e-3,4e-3,5e-3,6e-3,8e-3,1e-2
python scripts/sweep_bench.py --code surface_code --decoder pymatching \
    --distances 3 5 7 9 --p-list 1.2e-2,1.5e-2,2e-2,2.5e-2,3e-2 \
    --out results/sweep_surface_code_pymatching_highp.jsonl
python scripts/threshold_stats.py        # 检验 + 交叉点 bootstrap
```

- 电路：`stim.Circuit.generated("surface_code:rotated_memory_z")`，`rounds = d`，
  **四个噪声参数都设为同一个 p**。阈值与口径强相关，不要跨口径比较。
- 解码器：PyMatching（稀疏 Blossom MWPM），`decompose_errors=True`。
- 每格 20 000 shots、seed 42；95% 区间用 **Wilson score**。
- 全表见 [`measured_tables.md`](measured_tables.md)（第一张表）。

**阈值不是"看起来交叉"**。跨不同码距比较 **每 shot 总数**是错的（rounds = d 不同，大码天然累积更多轮），
所以检验在 **per-round** 尺度上做，标准误用 delta 方法：

| p | d3 vs d9（Holm 校正 p 值） | d5 vs d9 |
|---|---|---|
| 1.2% | **1.60e-1**（不显著，两曲线兼容） | 1.81e-1 |
| 1.5% | **7.64e-9**（顺序显著反转） | 1.60e-3 |

对每条曲线在 `log p` 上做二次拟合求交点，并按二项分布重采样 bootstrap 400 次：
**d3×d9 交叉点 = 1.27%（1.23–1.32%）**；其余配对（3×7：1.25%，5×7：1.26%，5×9：1.31%）落在同一窗口内，
这正是"共同阈值"应有的样子。

**Λ 稳健性**：p=0.3% 时 Λ=2.99（R²=0.982），对数残差 0.072 dex，留一码距重拟合范围 **2.87–3.51**（跨度 22%）。
p=0.5% 时跨度只有 6%（Λ=1.92），而 p=0.2% 时跨度 37%（d=5 只有 3 个错误，属正常）。

**饱和陷阱（附实测反例）**：p ≥ 2% 时总失败概率达 0.4–0.6，`1-(1-p)^(1/r)` 换算失真，
**会把距离大小关系排反**——脚本告警、表格 `†` 标注、图表与论文一律排除，但原始行保留。
反例由 [`saturation_demo.py`](../scripts/saturation_demo.py) 自动扫描原始行得到
（产物：[`saturation_trap.md`](saturation_trap.md) / `.json`）：

| p | d → d+2 | 原始 per-shot LER | per-round LER | per-shot 说谁好 | per-round 说谁好 |
|---|---|---|---|---|---|
| 3.0% | 5 → 7 | 4.43e-1 → 4.94e-1 | 1.10e-1 → 9.26e-2 | d=5 | **d=7** |
| 3.0% | 7 → 9 | 4.94e-1 → 5.02e-1 | 9.26e-2 → 7.45e-2 | d=7 | **d=9** |

即：p=3% 时原始 per-shot 率随 d **单调变差**（0.283 → 0.443 → 0.494 → 0.502，d=3/5/7/9），
per-round 列却从 d=5 起**一路下降**，会把最大、最差的码排成"最好"。
这类 artefact 恰好会把结论朝"支持我们"的方向推翻，所以必须显式排除。

---

## 2. 三角色彩码 + Chromobius：复现形状，并用实验检验归因

```bash
python scripts/sweep_bench.py --code color_code --decoder chromobius \
    --nvidia-code-dir <repo>/code --distances 5 7 9 11 \
    --p-list 1e-3,2e-3,3e-3,4e-3 --compare-oracle
python scripts/color_fault_test.py --nvidia-code-dir <repo>/code \
    --distances 5 7 11 --p-list 1e-3,2e-3,3e-3,4e-3
```

**复现结果**：趋势复现（LER 随 d 下降、随 p 上升、斜率相近），绝对值系统性偏低：

| p | 本仓库/官方（跨 d 平均） |
|---|---|
| 0.1% | **0.80** |
| 0.2% | **0.81** |
| 0.3% | **0.69** |
| 0.4% | **0.49** |

**归因不再只是"看起来一致"**，而是做了两个独立检验：

1. **补回缺失通道**。官方生成器的注释写明它省略了 post-`MR` 的 2p 制备故障（否则会产生
   Chromobius 无法表示的同基超边）。我们按 X（`MR` 后）/ Z（`MRX` 后）把它加回去：
   - **DEM 总错误权重 ×1.11**（所有 d、p 一致）；
   - **探测密度 ×1.06–1.08**；
   - **Chromobius 拒绝该 DEM**，报 "Failed to decompose a complex error instruction …
     undecomposed X detectors" —— 厂商给出的理由被**复现**，而不是被相信。
2. **从 LER 比较独立反推 p 偏移**。解出使本仓库曲线与官方曲线相等的倍率
   **k = 1.10–1.18**（d=5/7/11 的插值均值），与故障注入的 ×1.11 同量级。
   注意：LER 对 p 很陡，所以"比值 0.49"听起来惊人，其实只对应 10–18% 的 p 偏移。

**仍未闭合的地方**：Chromobius 拒绝故障版 DEM，因此无法端到端解码它，环路没有闭合；
厂商 Si1000 语义的其它细节差异也未排除。所以论文的措辞是"有量化佐证的已记录差异"，
**不是"已证明的根因"**。

**同时观测到**：p=0.3%（checkpoint 训练 p）时色彩码离自身阈值很近 —— d=5 的 1.34e-2 与
d=11 的 9.24e-3 只差 1.5×，而 p=0.1% 时同一跨度差约 30×。这正是"预解码器在此区间价值最大"的原因。
**基对照**：Z 记忆比 X 记忆 LER 高约 20%，官方曲线只给 X 记忆，比较只用 X。

---

## 3. 解码延迟：先拆开"重复""固定""边际"

```bash
python scripts/bench_latency.py --distances 3 5 7 9 --shots 1000 --reps 5
python scripts/bench_latency.py --code color_code --nvidia-code-dir <repo>/code \
    --distances 5 7 9 11 --shots 500 --reps 3
```

**为什么必须重复测量**：同一命令隔一段时间再跑，中位数可以差几倍（电源/负载/频率状态）。
因此每行是 **多次独立重复的中位数**，括号内是重复间范围（p99 的重复间跨度最高 44%）。
**因此只引用比值与数量级，不引用绝对微秒数。**

| 解码器 | d | 中位（重复间范围） | p99 | t(1) | 摊薄/ shot |
|---|---|---|---|---|---|
| PyMatching | 3 | 4.60 µs（4.60–4.70） | 7.30 | 3.94 | 0.33 |
| PyMatching | 9 | 16.90 µs（16.80–17.60） | 41.71 | 12.75 | 11.77 |
| Chromobius | 5 | 157.70 µs（145.5–161.0） | 346.64 | 102.45 | 223.25 |
| Chromobius | 11 | 3548.05 µs（3356–3578） | 6228.92 | 4083.53 | 4079.55 |

**固定 vs 边际成本（测量端点，不做不可靠的线性拟合）**：
- PyMatching d=3：单次 4.60 µs vs 摊薄 0.33 µs → **13.8×**，单次数字主要由 Python/NumPy 调用开销决定；
- PyMatching d=9：比值仅 1.4× → 匹配工作主导；
- Chromobius d=5：比值 **0.7**（摊薄反而更慢）→ 批量在这套 API 上不是收益，数字就是解码器本身。

**含义**：色彩码在有用码距下，CPU 全局解码器比 ~1 µs 纠错周期高 2–3 个数量级；
预解码器不是锦上添花，而是唯一出路，其自身前向也必须硬件加速
（stand-in MLP 摊薄后仍要 6 µs/shot，见下节）。

---

## 4. 预解码器全链路（公开 stand-in，负结果）

```bash
python scripts/toy_precoder.py --distance 5 --train-shots 300000 --epochs 10 --shots 20000
```

**链路是精确的，不是近似**：预解码器输出"测量翻转帧 P"，stim 的 measurement→detector
转换是 GF(2) 线性映射，因此 P 诱导出探测器图样 `d_P` 与逻辑翻转 `o_P`；
用 MWPM 解残差 `d_true ⊕ d_P` 得 `o_res`，最终答案 `o_P ⊕ o_res`。
取 `P=0` 就**精确退化为** MWPM，所以比较是同等口径。

**两个可证伪的健壮性检查**：
- **oracle 单元测试**：给真实帧时 LER 必须为 0 —— 实测在 d=3/5/7 **精确为 0**；
- **部分 oracle 插值**：以概率 q 用真实帧、否则留空，LER 必须从 MWPM（q=0）单调降到 0（q=1）——
  实测单调（d=3：2.29e-3 → 1.13e-3 @q=0.5 → 0 @q=1）。
  任何可观测量记账错误都会破坏这两个检查之一。

**stand-in 本身（MLP，288k 参数，30 万样本）是弱的，如实报告**：

| d | MWPM | stand-in + MWPM | 残差密度（原→新） |
|---|---|---|---|
| 3 | 2.29e-3 | **3.39e-3**（更差） | 0.036 → 0.028（1.3× 更稀疏） |
| 5 | 5.61e-4 | **3.79e-3**（更差） | 0.043 → 0.038 |
| 7 | 1.86e-4 | **7.97e-3**（更差） | 0.046 → 0.049（更密） |

负结果本身有信息量：**"把 syndrome 变稀疏"并不等于"更好"**，错误预测会引入高权重错误，
反而加重全局解码器负担 —— 这正是厂商要用残差目标训练 3D CNN 的原因。
同时它证明**测量装置能分辨预解码器质量**：比 MWPM 更差、与 MWPM 无差别、精确零错误，
在我们的测量里是三个可区分的结论；如果真权重可用，≥2× 的提升能被看见。
缺的是 auto-gated 权重，不是测量能力。

---

## 5. AI 侧：权重已取得，并在 **A800 GPU** 上用官方管线实测

**先纠正此前的说法**：权重不是"拿不到"。三个 checkpoint 公开、开放许可（NVIDIA Open Model
License / OpenMDW-1.1）、文件仅 1.83 / 3.60 / 5.90 MB（正好 2 bytes/参数，即 fp16），在 HuggingFace
上是 **auto-gated**：登录 + 一次性同意条款后**自动批准**。GitHub release 里没有权重资产。

已下载权重，并在 **A800 80GB** 上用**官方推理代码**跑完（日志在 [`gpu/`](gpu/)，
汇总见 [`nv_ai_side.md`](nv_ai_side.md)）。比值 = baseline ÷ 加预解码器，**>1 表示有改善**；
显著性用 X+Z 合并计数的两比例检验：

| 运行 | d | 模型 | shots/基 | baseline | 加预解码器 | 比值 | p 值 | 结论 |
|---|---|---|---|---|---|---|---|---|
| `d13-accurate-400k` | 13 | Accurate（R=13，原生码距） | 400 000 | 2.19e-4 | 1.39e-4 | **1.58** | 1.5e-4 | 显著，但**低于官方"≥2×"** |
| `d13-accurate-200k` | 13 | Accurate（R=13） | 200 000 | 2.20e-4 | 1.50e-4 | 1.47 | 0.021 | 同方向 |
| `d9-fast-400k` | 9 | Fast（R=9，原生码距） | 400 000 | 1.19e-3 | 1.25e-3 | 0.95 | 0.29 | 无可分辨变化 |
| `d9-fast-100k` | 9 | Fast（R=9） | 100 000 | 1.24e-3 | 1.08e-3 | 1.15 | 0.13 | 无可分辨变化 |
| `d13-fast-400k` | 13 | Fast（R=9，超出感受野） | 400 000 | 2.19e-4 | 2.46e-4 | 0.89 | 0.25 | 无增益 |
| `d13-fast-200k` | 13 | Fast（R=9，超出感受野） | 200 000 | 2.20e-4 | 2.58e-4 | 0.85 | 0.28 | 无增益 |
| `d13-acc-p6`（p=0.006） | 13 | Accurate（R=13） | 400 000 | 2.23e-2 | 1.32e-2 | **1.69** | z=44 |
| `d17-acc-p6`（p=0.006） | 17 | Accurate（R=13） | 400 000 | 1.63e-2 | 8.78e-3 | **1.86** | z=43 |
| `d17-fast-p6`（p=0.006） | 17 | Fast（R=9，远离感受野） | 400 000 | 1.63e-2 | 1.36e-2 | 1.20 | z=14 |

头条行的计数：d=13、Accurate，**175 → 111** 个逻辑失败 / 800 000 shots。d=9 两次抽样符号相反
（这正是 <2σ 效应的样子），所以只引用最大的一次。

**复现了什么**：**吞吐**。管线自己打印的 PyMatching 加速比在我们各次运行中为 **1.4–3.2×**（surface）/ **4.3–4.8×**（colour）
（头条行 2.06×）。

**在这些码距上没复现什么**：官方"至少 2×"的**逻辑错误率**下降。我们测得 d=13 为 **1.58×**、
d=9 无可分辨变化。

**色彩码是另一回事——它达标了。** 用厂商自己的 colour 路径（Chromobius 解残差，`qec/precompute_dem.py
--code color` 预计算 augmented DEM，`scripts/nv_run_color.py` 驱动）：

| 运行 | d | 模型 | shots/基 | Chromobius | 加预解码器 | 比值 | 检验 |
|---|---|---|---|---|---|---|---|
| `color-d9-200k` | 9 | Colour B（R=13） | 200 000 | 5.08e-2 | 2.15e-2 | **2.36** | 20322 → 8600 错误 / 400k shots，z=70，p<1e-300 |
| `color-d13-50k` | 13 | Colour B（R=13） | 50 000 | 4.67e-2 | 1.01e-2 | **4.62** | 4673 → 1012 错误 / 100k shots，z=49 |

分基：X 4.956% → 1.985%（**2.50×**）、Z 5.205% → 2.315%（**2.25×**）；同一批运行里 syndrome 密度
降 **88.3%**、解码时间加速 **4.3×**（18.8 → 4.4 µs/round）。这**高于** colour 模型卡的"至少 2×"。
分基（d=13）：X 4.552% → 0.956%（**4.76×**）、Z 4.794% → 1.068%（**4.49×**）；密度降 89.8%、解码加速 4.3–4.8×。
即 colour 的增益**随码距上升**（2.36× → 4.62×），与厂商“增益随 d 增长、最大在 d=31”的描述一致。

方法上这一点很重要：同一套装置、同一份协议，colour 的声称复现了、surface 的没复现，
说明差异在 checkpoint 而非我们的设置。

**两个必须先成立的检查**（否则数字没有意义）：
1. **baseline 列复现同一批样本上的失败计数**（本地跑：X 25/20 000、Z 17/20 000；GPU 机：X 30、Z 17，
   两边逐位相同；`scripts/nv_check_baseline.py` 不一致即非零退出）。这是**管线连通性**检验：
   两边解同一批样本，噪声模型相互抵消；两边都用厂商 **25 参数**模型，**不是** §1 的 uniform 四旋钮口径，
   故本节数字不与扫描表比较。
2. checkpoint 按其 safetensors metadata 加载（`model_id=1`/R=9/912 772；`model_id=4`/R=13/1 797 764），不是猜的。

**边界条件（写清而不是藏起来）**：噪声用公开 config 默认的 25 参数模型（p=0.003；d=17/21 按 p=0.006 精确重建）；
surface 测到 **d=21**、colour 测到 d=13（厂商称增益随 d 升到 d=31）；单种子（d=21 有三次独立抽样）；
且我们**观测到 stim 的 seed 流不可跨机器复现**（同 seed 同 shots，Windows 25 个 X 失败 vs GPU 机 30 个），
所以连通性检验是**同机**比较。

固定 p=0.006 时的阶梯：**1.69×（d=13）→ 1.86×（d=17）→ 2.10–2.25×（d=21，三次抽样 2.25/2.25/2.10）**。
前两档显著但未到 2×；d=21 达标，余量 5–12%（主引用 2.10×，z=29.5）。该 p 下的 25 参数模型由公开 p=0.003
默认值精确重建（我们验证了在 p=0.003 时与官方 `config_public.yaml` 逐位一致）。

**剩下没做的**：d≥21 的大码距、
GPU-vs-GB300 延迟对比。这些都不再是访问门槛，只差算力。

### 关于 347× / 356×

- 官方 blog / 媒体：**>300×**（常被转述为 347×）；
- 色彩码**模型卡**：至少 **2×**，最高 **~356×**，条件是 **d=31、p=0.2%、X 基**；
- 两者都相对 **Chromobius**（不是 pyMatching），且都是官方结果。

---

## 5b. 为什么色彩码不能改用 stim 原生电路（已实测确认）

| 检查项 | 实测结果 |
|---|---|
| Chromobius 对探测器的要求 | 每个探测器需第 4 个坐标标识基底与颜色（RedX=0 … BlueZ=5）|
| stim 原生 `color_code:memory_xyz` 给出的坐标 | 只有 3 个 (x, y, t) |
| d=3 / 3 轮时的探测器数 | 9 个，且只有 3 个不同 (x,y) 位置 |
| 能否从 (x,y) 推出颜色 | **不能**：`(x+y)%3 → {1:6, 2:3}`；`(x-y)%3 → 只剩 2 类` |

臆测坐标会产出"看起来合理但实际错误"的 LER，因此保留对 NVIDIA 生成器的硬依赖。

---

## 6. 本轮修掉的缺陷

| 缺陷 | 影响 | 状态 |
|---|---|---|
| 旧 `measure()` 把 `num_measurements` 当码距返回 | d 被报成 33/145/385 | ✅ 已修（历史） |
| 旧 `_load_ising_model` 指向不存在的 `ColorCode-1-Accurate` | 该路径永远失败（HF 404） | ✅ 已修（历史） |
| 把官方 347× 当本仓库指标 | 学术不端风险 | ✅ 已修，并补上 model card 的 ~356× 条件 |
| 结果行没有环境/种子记录 | 跨机器比较不可控 | ✅ 每行 JSONL 带 `seed`/`shots`/指纹 |
| CI 口径不统一 | 同仓两套区间 | ✅ 统一 Wilson |
| 色彩码噪声族不一致 | 与官方 baseline 口径不同 | ✅ 统一 `si1000` + `current` |
| 高 p 下 per-round 换算饱和 | 会产生"码距越大越好"假象 | ✅ 告警 + `†` 标注 + 图表/论文排除 |
| **阈值只用"区间重叠"口头判断** | 区间重叠不是等价性检验 | ✅ 改为 per-round 两比例检验（delta 法、Holm）+ 交叉点 bootstrap |
| **延迟只跑一次、且把固定/边际成本混为一谈** | 数字不可复现、`interpreter-bound` 只是断言 | ✅ 多次重复 + 测量端点（t(1) vs 摊薄）+ 重复间范围 |
| **色彩码偏差归因只是"趋势一致"** | 与所批评的厂商数字方法论同级 | ✅ 故障注入（DEM ×1.11、Chromobius 拒绝）+ 独立 k 反推 |
| **"未复现"与"不可复现"混用** | 措辞过强，易被反驳 | ✅ 统一为 measured / reproduced in trend / below the stated claim / not attempted |
| **AI 侧完全没有可运行链路** | 无法证明 harness 能测 AI | ✅ 新增 toy pre-decoder（精确链式 + oracle 单测 + 负结果） |
| 电路/解码/统计分散 | 易漂移 | ✅ 收敛到 `sweep_bench.run_cell` + `qec_metrics` |

---

## 7. 复现全部结果

```bash
pip install stim pymatching chromobius numpy matplotlib torch

# 1) surface code（阈值以下 + 阈值以上）+ 统计检验
python scripts/sweep_bench.py --code surface_code --decoder pymatching \
    --distances 3 5 7 9 --p-list 1e-3,2e-3,3e-3,4e-3,5e-3,6e-3,8e-3,1e-2
python scripts/sweep_bench.py --code surface_code --decoder pymatching \
    --distances 3 5 7 9 --p-list 1.2e-2,1.5e-2,2e-2,2.5e-2,3e-2 \
    --out results/sweep_surface_code_pymatching_highp.jsonl
python scripts/threshold_stats.py

# 2) 色彩码 + 归因检验（需 git clone https://github.com/NVIDIA/ising-decoding）
python scripts/sweep_bench.py --code color_code --decoder chromobius \
    --nvidia-code-dir <repo>/code --distances 5 7 9 11 \
    --p-list 1e-3,2e-3,3e-3,4e-3 --compare-oracle
python scripts/color_fault_test.py --nvidia-code-dir <repo>/code \
    --distances 5 7 11 --p-list 1e-3,2e-3,3e-3,4e-3

# 3) 延迟（重复测量）/ 基对照 / 种子
python scripts/bench_latency.py --distances 3 5 7 9 --shots 1000 --reps 5
python scripts/bench_latency.py --code color_code --nvidia-code-dir <repo>/code \
    --distances 5 7 9 11 --shots 500 --reps 3
python scripts/sweep_bench.py --code surface_code --decoder pymatching --basis X \
    --distances 3 5 7 --p-list 1e-3,3e-3,5e-3,8e-3 --out results/sweep_surface_code_pymatching_x.jsonl
python scripts/sweep_bench.py --code color_code --decoder chromobius --basis Z \
    --nvidia-code-dir <repo>/code --distances 5 7 --p-list 2e-3,3e-3 \
    --out results/sweep_color_code_chromobius_z.jsonl

# 4) 预解码器全链路（公开 stand-in）
python scripts/toy_precoder.py --distance 3 --train-shots 300000 --epochs 10 --shots 20000
python scripts/toy_precoder.py --distance 5 --train-shots 300000 --epochs 10 --shots 20000
python scripts/toy_precoder.py --distance 7 --train-shots 300000 --epochs 10 --shots 20000

# 5) 出图 / 出表 / 出报告（论文数字全部来自这里）
python scripts/make_figures.py
python scripts/make_tables.py
python scripts/make_report.py
```

全部确定性：同一 `--seed` 复现同一探测器流；中断后重跑跳过已完成的格。
延迟测量例外——绝对数字随机器状态变化，故报告重复间范围并只用比值。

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
| `latency_surface_code.json` / `latency_color_code.json` | 单次调用延迟（多次重复 + 端点分解） |
| `threshold_stats.json` | 两比例检验、交叉点 bootstrap、Λ 留一稳健性 |
| `color_fault_test.json` | 故障注入与有效 p 偏移 |
| `toy_precoder_d{3,5,7}.json` | 全链路结果、oracle 单测、部分 oracle、延迟 |
| `derived_analysis.json` | Λ 拟合、与官方曲线比值、延迟摘要 |
| `measured_tables.md` / `headline.txt` | 自动生成的表格与结论行 |
| `bench_surface_code_d{3,5,7}.json` | **历史产物**（旧脚本、bootstrap 区间、total LER 口径）：保留作原始记录 |
