# Quantum Error-Correction Decoding with Ising Decoders (Triangular Color Code)

> Using NVIDIA's **Ising Decoding** (AI quantum error-correction predecoders) for
> **real-time quantum error correction**, with the goal of re-activating the
> **triangular color code**, which has been "shelved" for lack of a fast decoder.
>
> From reproducing the official baseline (vs. `pyMatching`) to hardware
> integration (latency-budget trade-offs) and exploratory fine-tuning, this
> project pushes real-time quantum error correction toward engineering practice.

---

## Motivation

Qubits are fragile; error correction is a necessary but hard step toward
practical quantum computing. Classical decoding algorithms (e.g., matching
algorithms) are often too slow to meet real-time decoding budgets.

**Ising Decoding** is a series of **3D convolutional neural network (CNN)
predecoders** open-sourced by NVIDIA to accelerate this process. On specific
color codes and noise models, the official results report a logical error rate
reduction of **>300×** (official measurement **347×**).

**This project's angle**: train / deploy a lightweight AI predecoder for the
**triangular color code** — a known-efficient scheme that has been set aside
because it lacked a fast decoder. We aim to re-activate it and quantify its
performance against traditional decoders.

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
├── README.md              # Chinese research plan + roadmap
├── README.en.md           # English version (this file)
├── pyproject.toml         # Packaging + dependency metadata
├── scripts/               # Training / inference / benchmark scripts
│   ├── download_models.py #  Download official Ising pretrained decoders (HF)
│   └── quantum_bench.py   #  AI pre-decoder vs. classical decoder (Phase 1)
├── data/                  # Training data, noise-model configs
├── models/                # Downloaded / trained predecoder weights
└── results/               # Outputs (json + figures + reports)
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

- [x] Implement `scripts/quantum_bench.py` (deterministic, reproducible,
      results written to disk);
- [x] Measure the **pyMatching baseline** for surface codes at d = 3 / 5 / 7
      (20 000 shots, p = 0.003, seed 42). Measured LER: **0.00555 / 0.00320 /
      0.00105**. See `results/RESULTS.md` and `results/bench_surface_code_d*.json`.
- [ ] Drive the **Ising pre-decoder** and quantify the improvement:

  The three public checkpoints are **gated** on HuggingFace — you must accept
  the terms on each model page and authenticate with `HF_TOKEN`.

  **Do not** hand-roll the pre/post-processing inside `quantum_bench.py`.
  The official pipeline generates syndromes in-memory via its own datapipes,
  needs an augmented-DEM precompute step for color codes, and finishes with
  Chromobius / PyMatching. Reimplementing that would be both large and likely
  inconsistent with the official numbers. Drive the official repo instead:
  see `bench_official/README_RUN.md`.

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
- **pyMatching**: the industry-standard matching decoder (baseline);
- **Logical Error Rate (LER)**: the core metric for error-correction efficacy.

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
(baseline decoder), `huggingface_hub` (model download), and the NVIDIA
`ising-decoding` recipes. See `pyproject.toml` for the pinned list.

---

## Roadmap Checklist

- [x] Phase 1a: implement the deterministic benchmark harness + measure the
      **pyMatching** baseline for surface codes (d=3/5/7 measured — see
      `results/RESULTS.md`)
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
