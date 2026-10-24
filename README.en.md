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
> **Paper (English, 13 pages, all figures generated from measurements):**
> [`paper/main.pdf`](paper/main.pdf) &nbsp;|&nbsp; source [`paper/main.tex`](paper/main.tex)
>
> **Measured in this repository (CPU, reproducible):**
> - **Surface-code threshold 1.2%–1.5%** (uniform circuit-level depolarising, rounds = d);
>   at p = 0.3% the LER per round is **1.85e-3 / 6.41e-4 / 1.50e-4 / 7.78e-5** (d = 3/5/7/9),
>   with a suppression factor **Λ = 3.0** per two units of distance;
> - **Triangular colour code + Chromobius** (driving NVIDIA's own superdense Si1000 circuit):
>   the published trend is reproduced, the absolute LER is systematically lower
>   (ratio **0.80 → 0.49** from p = 0.1% to 0.4%), and **the offset is traced and quantified**
>   (the public generator omits the post-`MR` reset fault);
> - **Single-shot decode latency** (one CPU core, batch = 1): PyMatching **17.85 → 42.10 µs**
>   (d = 3 → 9), Chromobius **180.55 → 3540.90 µs** (d = 5 → 11) — one to three orders of
>   magnitude above a ~1 µs syndrome cycle.
>
> Numbers and commands: [`results/RESULTS.md`](results/RESULTS.md). The **AI pre-decoder side is
> still not measured** (gated checkpoints); see [What is not measured](#what-is-not-measured).

---

## Paper

| File | Purpose |
|---|---|
| [`paper/main.pdf`](paper/main.pdf) | The paper as a buildable PDF (13 pages, English) |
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
list of what is **not** reproduced (gated checkpoints, GPU latency, the ~356× headline).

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

1. **Harness**: `scripts/sweep_bench.py` (p × d sweeps), `scripts/bench_latency.py`
   (single-shot latency percentiles), `scripts/qec_metrics.py` (Wilson intervals, per-round
   conversion, environment fingerprint). Every row carries its `seed`, `shots`, library versions
   and machine description, and an interrupted sweep resumes instead of mixing rows.
2. **Surface-code baseline + threshold**: 32 cells below threshold plus 20 above it, crossing
   located between **1.2% and 1.5%**, with **Λ = 3.0** at p = 0.3%. The sweep also exposed a
   **saturation trap**: at p ≥ 2% the per-round conversion `1-(1-p)^(1/r)` mis-ranks distances and
   makes the largest distance look *better*; the script warns, the figures and the paper exclude
   those points, and the raw rows are kept for inspection.
3. **Colour-code baseline + cell-by-cell comparison with the published curve**: driven through
   NVIDIA's own generator (stim's native colour-code circuit is **not** usable — it lacks the
   fourth, colour-tagging detector coordinate Chromobius requires; measured and documented), 16
   Chromobius cells compared against the vendor's PGF-extracted `PAPER_SUPERDENSE_SI1000_ORACLE`.
   **No forced "reproduced!" claim**: the ratio drifts 0.80 → 0.49 as p grows, and the cause is the
   post-`MR` reset fault the public generator deliberately omits (its own comments explain why:
   Chromobius cannot represent those same-basis hyperedges). Our circuit is therefore quieter than
   the paper's model, increasingly so at larger p.
4. **Latency**: single-call percentiles plus amortised batch cost, separating two numbers that are
   usually conflated — PyMatching's single-shot time is **dominated by interpreter overhead**
   (0.62 µs/shot batched vs 17.85 µs per call at d = 3), whereas Chromobius' single-shot and
   batched numbers nearly coincide, so there the cost is the decoder itself.

<a id="what-is-not-measured"></a>
**What is not measured (stated just as clearly):** the AI pre-decoder side. All three official
checkpoints are gated on Hugging Face; the official pipeline generates syndromes in memory through
its own datapipe and needs an augmented-DEM precompute step for colour codes. Reimplementing that
would almost certainly diverge from the published protocol, so this repository drives the official
repo instead ([`bench_official/README_RUN.md`](bench_official/README_RUN.md)) and offers no
"look-alike" substitute.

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
│   ├── bench_latency.py   #  single-call latency percentiles (batch = 1)
│   ├── quantum_bench.py   #  single-cell CLI (thin wrapper; `--decoder ising` refuses to fake a number)
│   ├── nvidia_oracle.py   #  vendor's published values, for comparison only
│   ├── make_figures.py    #  results/*.jsonl -> paper/figures/*.pdf
│   ├── make_tables.py     #  results/*.jsonl -> paper/generated/*.tex + paper macros
│   ├── make_report.py     #  results/*.jsonl -> results/measured_tables.md
│   └── download_models.py #  download official Ising decoders (HF, gated)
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
      Threshold crossing located between **1.2% and 1.5%**; **Λ = 3.0** at p = 0.3%; LER per round
      at p = 0.3% is **1.85e-3 / 6.41e-4 / 1.50e-4 / 7.78e-5** for d = 3/5/7/9.
      See `results/RESULTS.md` and `results/sweep_surface_code_pymatching*.jsonl`.
- [x] Measure the **triangular colour code + Chromobius** (driving NVIDIA's superdense Si1000
      generator): d = 5/7/9/11 × p = 0.1%–0.4%, 16 cells, compared cell-by-cell with the vendor's
      plot-extracted curve. Trend reproduced; absolute LER lower (0.80 → 0.49); the offset is
      attributed to the omitted post-`MR` reset fault.
- [x] Measure **single-shot decode latency percentiles** (batch = 1, one CPU core):
      PyMatching 17.85 → 42.10 µs, Chromobius 180.55 → 3540.90 µs, separating interpreter overhead
      from the decoder's own cost.
- [ ] Drive the **Ising pre-decoder** and quantify the improvement (**not measured yet**):

  The three public checkpoints are **gated** on HuggingFace — you must accept
  the terms on each model page and authenticate with `HF_TOKEN` (this machine's
  cache contains only the model-card READMEs, not the weights).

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
      (d = 3/5/7/9 × p = 0.1%–3%; threshold **1.2%–1.5%**; **Λ = 3.0** at p = 0.3%) —
      see `results/RESULTS.md`
- [x] Phase 1a′: **colour code + Chromobius** (16 cells) compared cell-by-cell with the vendor's
      PGF-extracted curve (ratio 0.80 → 0.49; offset attributed to the omitted post-`MR` fault)
- [x] Phase 1a″: **single-shot latency percentiles** (batch = 1): PyMatching 17.85 → 42.10 µs,
      Chromobius 180.55 → 3540.90 µs
- [x] Paper draft: `paper/main.pdf` (13 pages; every number generated from measurements, with an
      explicit "not reproduced" section)
- [ ] Phase 1b: drive the **Ising pre-decoder** (gated checkpoints; drive the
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
