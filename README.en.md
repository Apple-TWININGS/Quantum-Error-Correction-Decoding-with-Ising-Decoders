# Quantum Error-Correction Decoding with Ising Decoders (Triangular Color Code)

> Using NVIDIA's **Ising Decoding** (AI quantum error-correction predecoders) for
> **real-time quantum error correction**, with the goal of re-activating the
> **triangular color code**, which has been "shelved" for lack of a fast decoder.
>
> From reproducing the official baseline (vs. `pyMatching`) to hardware
> integration (latency-budget trade-offs) and exploratory fine-tuning, this
> project pushes real-time quantum error correction toward engineering practice.
>
> **Chinese version:** see [README.md](README.md).
>
> **Paper (English, 19 pages, all figures generated from measurements):**
> [`paper/main.pdf`](paper/main.pdf) &nbsp;|&nbsp; source [`paper/main.tex`](paper/main.tex)
>
> **Measured in this repository (CPU, reproducible):**
> - **Surface-code threshold 1.27%** (95% CI **1.23%–1.32%**), from fitted curve crossings with a
>   bootstrap interval and formal per-round tests at the margins (p = 1.6e-1 at 1.2%, p = 7.6e-9 at
>   1.5%); at p = 0.3% the LER per round is **1.85e-3 / 6.41e-4 / 1.50e-4 / 7.78e-5** (d = 3/5/7/9),
>   with **Λ = 3.0** per two units of distance;
> - **Triangular colour code + Chromobius** (driving NVIDIA's own superdense Si1000 circuit):
>   the published trend is reproduced while the absolute LER is lower (ratio **0.80 → 0.49**),
>   which corresponds to an effective **p shift of k = 1.10–1.18**. The attribution is *tested*:
>   re-inserting the omitted post-`MR` fault raises the DEM weight by **1.11×** and is **rejected by
>   Chromobius** for exactly the documented reason;
> - **Decode latency** (one CPU core, repeated timings + fixed/marginal decomposition):
>   PyMatching **4.60 → 16.90 µs** (d = 3 → 9), Chromobius **157.70 → 3548.05 µs** (d = 5 → 11);
> - **Full pre-decoder chain** exercised with a public stand-in: the oracle unit test gives exactly
>   zero error and a partial oracle interpolates monotonically, while the weak stand-in is *worse*
>   than MWPM (reported as a negative result).
>
> Numbers and commands: [`results/RESULTS.md`](results/RESULTS.md). The **vendor checkpoints are
> unverified by us** (auto-gated click-through) — which is an access step, not a refutation; see
> [What is not measured](#what-is-not-measured).

---

## Paper

| File | Purpose |
|---|---|
| [`paper/main.pdf`](paper/main.pdf) | The paper as a buildable PDF (19 pages, English) |
| [`paper/main.tex`](paper/main.tex) | LaTeX source; **every measured number is a macro from `paper/generated/macros.tex`, none is typed by hand** |
| [`paper/generated/`](paper/generated/) | Macros + tables generated from `results/*.jsonl` by `scripts/make_tables.py` |
| [`paper/figures/`](paper/figures/) | Vector figures generated from the measurement rows by `scripts/make_figures.py` |
| [`paper/refs.bib`](paper/refs.bib) | References (arXiv / journal details checked) |

Rebuild:

```bash
python scripts/make_figures.py && python scripts/make_tables.py
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

The paper's stance is "write down what was measured, and write down what was not": baselines
(MWPM / Chromobius), threshold, intervals and seed spread, single-shot latency — plus an explicit
list of what is **not** reproduced (auto-gated checkpoints, GPU latency, the ~356× headline).

---

## Motivation

Qubits are fragile; error correction is a necessary but hard step toward
practical quantum computing. Classical decoding algorithms (e.g., matching
algorithms) are often too slow to meet real-time decoding budgets.

**Ising Decoding** is a series of **3D convolutional neural network (CNN)
predecoders** open-sourced by NVIDIA to accelerate this process. On specific
color codes and noise models, the official results report a logical error rate
reduction of **>300×**.

> Quote these numbers with their provenance and conditions, or they are
> misquotations:
>
> - vendor blog / press coverage: **>300×** (widely repeated as **347×**);
> - the colour-code **model card**: at least **2×**, up to **~356×**, at
>   **d = 31, p = 0.2%, X basis**, measured on GB300;
> - both are relative to **Chromobius** (**not** pyMatching), and both are the
>   **vendor's** numbers — **not this repository's**. The only AI-side claim this
>   repository makes is: **not measured yet** (see below).

**This project's angle**: train / deploy a lightweight AI predecoder for the
**triangular color code** — a known-efficient scheme that has been set aside
because it lacked a fast decoder. We aim to re-activate it and quantify its
performance against traditional decoders.

---

## What I did, and what I measured

I built a deterministic measurement harness and drove the baselines myself instead of quoting the
vendor's numbers:

1. **Harness**: `scripts/sweep_bench.py` (p × d sweeps), `scripts/bench_latency.py` (latency with
   repeated timings), `scripts/qec_metrics.py` (Wilson intervals, per-round conversion, environment
   fingerprint). Every row carries its `seed`, `shots`, library versions and machine description, and
   an interrupted sweep resumes instead of mixing rows.
2. **Surface-code baseline + threshold, with statistics**: 52 cells. Per-round two-proportion tests
   (delta-method standard errors, Holm correction) show the d=3 and d=9 curves are compatible at
   p = 1.2% (p = 1.6e-1) and significantly reversed at p = 1.5% (p = 7.6e-9); fitting each curve and
   solving for the crossing with a bootstrap gives a threshold of **1.27% (1.23–1.32%)**. The
   suppression factor is **Λ = 3.0** at p = 0.3% (leave-one-distance-out range 2.87–3.51). The sweep
   also exposed a **saturation trap** (at p ≥ 2% the per-round conversion mis-ranks distances); the
   script warns, the tables flag those rows with a dagger, and the raw rows are kept.
3. **Colour-code baseline + an experimental test of the offset attribution**: 16 Chromobius cells
   driven through NVIDIA's own generator, compared cell-by-cell with the vendor's PGF-extracted
   curve. The ratio drifts 0.80 → 0.49, and rather than calling that "consistent with" the omitted
   fault we test it: re-inserting the documented post-`MR` 2p fault raises the DEM weight by
   **1.11×**, the syndrome density by 6–8%, and Chromobius **rejects** the resulting model for
   exactly the documented reason (same-basis hyperedges). Independently, solving the LER comparison
   for an effective p shift gives k = 1.10–1.18 — the same magnitude. Because the faulted model
   cannot be decoded, the loop is *not* closed, and the paper says so.
4. **Latency, measured twice over**: absolute latencies on a laptop moved by several factors between
   runs, so every row is the median over independent repetitions with the observed range, and the
   fixed cost is measured as the endpoint `t(1)` rather than extrapolated from a fit. PyMatching at
   d = 3 costs 4.60 µs per call but 0.33 µs/shot amortised (13.8×), while Chromobius' amortised cost
   is *not* lower than a single call — batching does not help there.
5. **The AI side, exercised end-to-end with a public stand-in**: pre-decoder → residual → MWPM, with
   an exact logical-error-rate accounting. An oracle pre-decoder given the true frame must give zero
   error (it does, at every distance) and a partial oracle interpolates monotonically between MWPM
   and zero. The weak stand-in is *worse* than MWPM — reported as a negative result — which also
   shows the apparatus can resolve pre-decoder quality, so the missing piece is the auto-gated weight,
   not the measurement.

<a id="what-is-not-measured"></a>
**What is not resolved (stated just as clearly):** the AI side's *gain*. The checkpoints are openly
licensed (NVIDIA Open Model License / OpenMDW-1.1), 1.8–5.9 MB, and **auto-gated** on Hugging Face
(one login and a one-time terms acceptance, granted automatically; the GitHub releases carry no
weight assets). They have been downloaded and run through NVIDIA's own inference code
([`results/nv_ai_side.md`](results/nv_ai_side.md)): the baseline column reproduces this
repository's independently computed PyMatching rates exactly, so the pipeline really reads our
samples, and at the shot count this CPU can afford the pre-decoder's gain is **not distinguishable**
from the baseline (95% intervals overlap). That is a compute limit, not a method limit — the full
pipeline costs 0.66 s/shot at d = 9 on CPU, and the colour checkpoint's forward pass alone costs
151 ms/shot. The status word is **"not resolved"**: neither a reproduction nor a refutation.

---

## Related Resources (real, open-source)

| Resource | Description |
|---|---|
| [NVIDIA/ising-decoding](https://github.com/NVIDIA/ising-decoding) | Training recipes repository |
| [NVIDIA/Ising](https://github.com/NVIDIA/Ising) | Ising model family repository |
| [Ising-Decoder-ColorCode-1-Fast](https://huggingface.co/nvidia/Ising-Decoder-ColorCode-1-Fast) | Official pretrained color-code decoder (speed-optimized) |
| [NVIDIA Ising page](https://developer.nvidia.com/ising) | Official product page |
| [Quantum Computing Report: 347×](https://quantumcomputingreport.com/nvidia-launches-open-ising-decoder-architecture-to-suppress-quantum-color-code-error-rates-by-347x/) | Official 347× error-rate suppression report |

---

## Repository Structure

```
Ising-Decoding/
├── README.md              # Chinese research plan + roadmap + measured summary
├── README.en.md           # English version (this file)
├── pyproject.toml         # Packaging + dependency metadata
├── paper/                 # Paper: main.tex + main.pdf + refs.bib
│   ├── figures/           #   generated vector figures (PDF/PNG; do not edit by hand)
│   └── generated/         #   generated LaTeX macros + tables (do not edit by hand)
├── scripts/               # Measurement / inference / reporting scripts
│   ├── qec_metrics.py     #  Wilson intervals, per-round conversion, fingerprints (shared)
│   ├── sweep_bench.py     #  (p, d) sweep: surface+MWPM / colour+Chromobius
│   ├── bench_latency.py   #  latency with repeated timings + fixed/marginal endpoints
│   ├── nv_make_samples.py #  samples in the official format (their circuit, 25-param noise)
│   ├── nv_run_inference.py#  drive NVIDIA's inference pipeline (CPU-capable; launcher is GPU-gated)
│   ├── nv_parse_log.py    #  official log -> results/nv_ai_side.json
│   ├── threshold_stats.py #  per-round z-tests, crossing bootstrap, Lambda leave-one-out
│   ├── color_fault_test.py#  fault injection + effective p shift (offset attribution)
│   ├── toy_precoder.py    #  full pre-decoder chain with a public stand-in + oracle unit test
│   ├── quantum_bench.py   #  single-cell CLI (thin wrapper; `--decoder ising` refuses to fake a number)
│   ├── nvidia_oracle.py   #  vendor's published values, for comparison only
│   ├── make_figures.py    #  results/*.jsonl -> paper/figures/*.pdf
│   ├── make_tables.py     #  results/*.jsonl -> paper/generated/*.tex + paper macros
│   ├── make_report.py     #  results/*.jsonl -> results/measured_tables.md
│   └── download_models.py #  download official Ising decoders (HF, auto-gated)
├── bench_official/        # Driving the official repo (see bench_official/README_RUN.md)
├── data/                  # Training data, noise-model configs
├── models/                # Downloaded / trained predecoder weights (gitignored)
├── results/               # Raw JSONL rows + RESULTS.md + generated tables
└── octree_qubo_keyframe/  # An **unrelated** sibling project (octree QUBO keyframes) that
                           #   happens to be stored inside this repo; it is not part of
                           #   the structure above
```

---

## Three-Phase Research Roadmap

### Phase 1 — Reproduce and Benchmark

**Goal**: reproduce AI pre-decoder decoding under a standard noise model and
compare against a classical global decoder.

> **Code family / decoder pairing (corrected).** The classical global decoder
> differs by code family, and the distinction matters:
>
> - **Surface code** → **PyMatching**
> - **Color code** → **Chromobius**
>
> An earlier version of this roadmap compared *color codes* against
> *pyMatching*, which is not the pairing NVIDIA's pipeline uses.

- [x] Implement the measurement harness (`scripts/sweep_bench.py` + `scripts/qec_metrics.py`:
      deterministic, resumable, every row carries seed/shots/environment fingerprint);
- [x] Measure **surface code + PyMatching**: d = 3/5/7/9 × p = 0.1%–3%, 52 cells, 20 000 shots each.
      Threshold **1.27% (95% CI 1.23–1.32)** from fitted crossings, with formal per-round tests at the
      margins; **Λ = 3.0** at p = 0.3%; LER per round at p = 0.3% is
      **1.85e-3 / 6.41e-4 / 1.50e-4 / 7.78e-5** for d = 3/5/7/9. See
      `results/RESULTS.md` and `results/sweep_surface_code_pymatching*.jsonl`.
- [x] Measure the **triangular colour code + Chromobius** (driving NVIDIA's superdense Si1000
      generator): d = 5/7/9/11 × p = 0.1%–0.4%, 16 cells, compared cell-by-cell with the vendor's
      plot-extracted curve. Trend reproduced; absolute LER lower (0.80 → 0.49 ⇒ effective p shift
      k = 1.10–1.18); the attribution is **tested** by re-inserting the omitted post-`MR` fault
      (DEM weight ×1.11, Chromobius rejects the faulted model for the documented reason).
- [x] Measure **decode latency** with repeated timings (one CPU core): PyMatching 4.60 → 16.90 µs,
      Chromobius 157.70 → 3548.05 µs, reporting the between-repetition range and measuring the
      fixed (`t(1)`) versus amortised cost instead of fitting an unreliable affine model.
- [x] Exercise the **pre-decoder chain** with a public stand-in (`scripts/toy_precoder.py`): the
      oracle unit test gives exactly zero error, a partial oracle interpolates monotonically, and the
      weak stand-in is worse than MWPM (a reported negative result).
- [x] Obtain the **vendor weights** and drive NVIDIA's own inference pipeline on an A800 GPU:
      **colour (model B): 2.36× at d=9 (20322→8600 in 400k shots, z=70) and 4.62× at d=13
      (4673→1012 in 100k shots, z=49), which meets and exceeds the vendor's "at least 2×" and
      grows with distance**; **surface d=13 + Accurate gives 1.58× (175→111 in 800k shots,
      p=1.5e-4)**, below that claim, while d=9 + Fast shows no resolvable change. Throughput
      reproduces (1.4–2.8× surface, 4.3–4.8× colour) — see `results/nv_ai_side.md`.
- [ ] d ≥ 17 (and the colour checkpoint's d = 31 headline):

  The three public checkpoints are **auto-gated** on Hugging Face: accepting the terms on each
  model page is granted automatically, after which `HF_TOKEN` authorises the download (this
  machine had no token, so its cache contains only the model-card READMEs, not the weights).

  **Do not** hand-roll the pre/post-processing inside `quantum_bench.py`.
  The official pipeline generates syndromes in-memory via its own datapipes,
  needs an augmented-DEM precompute step for color codes, and finishes with
  Chromobius / PyMatching. Reimplementing that would be both large and likely
  inconsistent with the official numbers. Drive the official repo instead:
  see `bench_official/README_RUN.md`. `--decoder ising` now prints exactly that
  procedure and exits with status 2 — it never emits a fabricated number.

- [ ] Targets (not yet measured): **throughput** ≥ 2.5×;
      **accuracy** ≥ 3× (logical error-rate reduction).

**Pretrained model sizes (corrected).**

| Model | Params | Receptive field | Global decoder |
|---|---|---|---|
| `Ising-Decoder-SurfaceCode-1-Fast` | 0.91M | R=9 | PyMatching |
| `Ising-Decoder-SurfaceCode-1-Accurate` | 1.79M | R=13 | PyMatching |
| `Ising-Decoder-ColorCode-1-Fast` | **2.94M** | R=13 | Chromobius |

> `Ising-Decoder-ColorCode-1-Accurate` **does not exist** (HF returns 404).
> Earlier text here listed "0.9M / 1.8M" as the color-code fast/accurate pair —
> those are the **surface-code** models.

### Phase 2 — System Integration

**Goal**: embed the predecoder into a simulated **quantum control loop** and
study **latency-budget** trade-offs.

- [ ] Create a `quantum_control/` directory with a simulated decoder service
      (implemented in C++/Go or Python async I/O);
- [ ] Compare the **SurfaceCode-1-Fast (0.91M, R=9)** and
      **SurfaceCode-1-Accurate (1.79M, R=13)** decoders under different latency
      requirements (e.g., <1 ms, <10 ms);

      > Note: this pairing is available for **surface codes only**. For color
      > codes there is a single public checkpoint (`ColorCode-1-Fast`, 2.94M,
      > R=13) — there is no color-code "accurate" model to compare against.
- [ ] Batch inference and concurrent decoding request scheduling, following a
      generic continuous-batch server approach (e.g., vLLM-style continuous
      batching).

**Latency budget**: the maximum allowed decoding latency; under this budget,
trade throughput against accuracy.

### Phase 3 — Exploratory / Hardware Fine-Tuning

- [ ] Modify the Ising data generator to include **superconducting noise-model**
      features (e.g., T1/T2 decoherence);
- [ ] Fine-tune Ising calibration for specific hardware (superconducting /
      trapped ion);
- [ ] Explore mixed quantum–classical real-time control frameworks integrating
      the predecoder with **CUDA-Q**;
- [ ] Explore color codes in more complex logical operations, e.g., **lattice
      surgery**.

---

## Key Concepts

- **Color Code**: a quantum error-correction code that is efficient but has
  historically lacked a fast decoder;
- **Triangular Color Code**: the specific target of this project;
- **Ising Decoding**: 3D-CNN-based predecoders that accelerate quantum error
  correction;
- **PyMatching**: the industry-standard matching decoder for *surface* codes (baseline);
- **Chromobius**: the industry-standard decoder for *colour* codes; comparing a
  colour code against PyMatching is the wrong pairing;
- **Logical Error Rate (LER)**: the core metric for error-correction efficacy;
  this repository always reports a **per-round** rate with a 95% interval;
- **Λ**: logical-error suppression factor per two units of distance (Λ = 3 means
  LER drops ~3× for every +2 in d).

---

## Environment & Dependencies

Install with:
```bash
pip install -e .          # installs project dependencies (see pyproject.toml)
```
On a GPU machine, install a CUDA-compatible PyTorch wheel first, e.g.:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```
The NVIDIA training recipes are cloned separately and are not a PyPI install:
```bash
git clone https://github.com/NVIDIA/ising-decoding.git
export NV_ISING_CODECODE_DIR="$(pwd)/ising-decoding/code"   # or pass --nvidia-code-dir <repo>/code
```
The triangular color-code memory circuit is generated by NVIDIA's tested
`build_color_memory_circuit` (from that repo), so `--code color_code` needs the
NVIDIA repo cloned and its `code/` dir importable. See
[`docs/installation.md`](docs/installation.md) for the full setup checklist.

Key dependencies: CUDA + PyTorch, `stim` (circuit simulation), `pymatching`
(surface-code baseline), `chromobius` (colour-code baseline), `matplotlib`
(figures), `huggingface_hub` (model download), and the NVIDIA `ising-decoding`
recipes. See `pyproject.toml` for the pinned list.

Install the measurement stack in one line:

```bash
pip install stim pymatching chromobius matplotlib
```

---

## Roadmap Checklist

- [x] Phase 1a: deterministic measurement harness + **surface-code baseline**
      (d = 3/5/7/9 × p = 0.1%–3%; threshold **1.27% [1.23–1.32]** from fitted crossings with formal
      per-round tests; **Λ = 3.0** at p = 0.3%) — see `results/RESULTS.md`
- [x] Phase 1a′: **colour code + Chromobius** (16 cells) compared cell-by-cell with the vendor's
      PGF-extracted curve (ratio 0.80 → 0.49, i.e. an effective p shift k = 1.10–1.18), with the
      attribution *tested* by fault injection (DEM weight ×1.11, Chromobius rejects the faulted model)
- [x] Phase 1a″: **decode latency** with repeated timings and a measured fixed/marginal split:
      PyMatching 4.60 → 16.90 µs, Chromobius 157.70 → 3548.05 µs
- [x] Phase 1a‴: **full pre-decoder chain** with a public stand-in (`scripts/toy_precoder.py`):
      oracle unit test exact, partial oracle monotone, weak stand-in worse than MWPM (negative result)
- [x] Paper: `paper/main.pdf` (19 pages; every number generated from measurements, with an explicit
      "unverified by us" section)
- [x] Phase 1b: vendor weights obtained, vendor pipeline run on GPU (d=13: **1.58×**, d=9: none)
- [ ] Phase 1b (rest): colour checkpoint and d ≥ 17 (scripts ready; see the
      official repo, see `bench_official/README_RUN.md`) and quantify
      throughput / LER improvement
- [ ] Phase 2: decoder service + latency-budget trade-off (0.91M vs 1.79M
      surface-code checkpoints)
- [ ] Phase 3: hardware fine-tuning / CUDA-Q integration / lattice surgery (exploratory)
- [ ] Throughout: keep reproducible experiment records under `docs/` and `results/`

---

> Why this project matters: not just another project, but an attempt to step
> into the core engineering frontier of quantum computing — using AI
> infrastructure capability to bring the "color code" back to life.
