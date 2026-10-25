# AI side: vendor checkpoints, driven through the vendor pipeline

> Status: **measured on an A800 GPU** with the official weights and the official inference code.
> This file records exactly what was run, so the numbers can be reproduced or refuted.

## Access (correcting an earlier assumption in this repository)

| | |
|---|---|
| Where | Hugging Face, `nvidia/Ising-Decoder-{SurfaceCode-1-Fast,SurfaceCode-1-Accurate,ColorCode-1-Fast}` |
| Gating | `gated=auto`, `private=False` — a login plus a one-time terms acceptance, **granted automatically** |
| Licences | NVIDIA Open Model License (surface pair), OpenMDW-1.1 (colour) |
| Weights | 1.83 MB / 3.60 MB / 5.90 MB, `*_fp16.safetensors` (exactly 2 bytes per parameter) |
| GitHub | `NVIDIA/Ising-Decoding` has three releases and **zero assets** — the weights are not on GitHub |

Anonymous download returns `401 GatedRepoError`; a read token returns them. Everything below was
produced after `hf auth login` stored a token.

## What was run

| piece | what was used |
|---|---|
| circuits & syndromes | NVIDIA's `qec.surface_code.memory_circuit.MemoryCircuit` with the public **25-parameter noise model** from `conf/config_public.yaml` (`scripts/nv_make_samples.py`) |
| sample format | official `.dets` + `metadata_<basis>.json` (`write_stim_detector_samples`, `build_stim_sample_metadata`) |
| inference | NVIDIA's `evaluation.inference.run_inference` via `scripts/nv_run_inference.py` (the shell launcher hard-requires `nvidia-smi`; the Python path itself runs on either device) |
| baseline column | the same pipeline with `PREDECODER_DECODE_MODE=pymatching_only` |
| pre-decoder column | `PREDECODER_DECODE_MODE=ising_decoding_pymatching` with the checkpoint |
| device | one **A800 80 GB**; `torch.compile` disabled (no MSVC/inductor on the CPU box; unnecessary on GPU) |
| raw logs | `results/gpu/*.log` |

The baseline column reproduces, **count for count**, the PyMatching failures that
`scripts/nv_make_samples.py` computed on exactly the `.dets` it wrote (25 vs 25 and 17 vs 17 in the
local run; 30 vs 30 and 17 vs 17 on the GPU box). That is a *plumbing* check on identical samples —
the noise model cancels, so it says nothing about the noise model — and it is what proves the
pipeline is reading our files rather than regenerating its own.

## Results (A800 GPU, vendor pipeline, 25-parameter noise)

Ratios are baseline ÷ after-pre-decoder, so **> 1 means the pre-decoder helped**. Significance is a
two-proportion test on the pooled X+Z failure counts.

| run | d | model | shots/basis | baseline | after | ratio | p-value | verdict |
|---|---|---|---|---|---|---|---|---|
| `d13-accurate-400k-gpu` | 13 | Accurate (R=13, native) | 400 000 | 2.19e-4 | 1.39e-4 | **1.58** | 1.5e-4 | significant, **below the stated ≥2×** |
| `d13-accurate-200k-gpu` | 13 | Accurate (R=13) | 200 000 | 2.20e-4 | 1.50e-4 | 1.47 | 0.021 | same direction, smaller run |
| `d9-fast-400k-gpu` | 9 | Fast (R=9, native) | 400 000 | 1.19e-3 | 1.25e-3 | 0.95 | 0.29 | no measurable change |
| `d9-fast-100k-gpu` | 9 | Fast (R=9) | 100 000 | 1.24e-3 | 1.08e-3 | 1.15 | 0.13 | no measurable change |
| `d13-fast-400k-gpu` | 13 | Fast (R=9, above its RF) | 400 000 | 2.19e-4 | 2.46e-4 | 0.89 | 0.25 | no gain |
| `d13-fast-200k-gpu` | 13 | Fast (R=9, above its RF) | 200 000 | 2.20e-4 | 2.58e-4 | 0.85 | 0.28 | no gain |
| `d13-acc-p6` (p=0.006) | 13 | Accurate (R=13) | 400 000 | 2.23e-2 | 1.32e-2 | **1.69** | <1e-300 | grows with d |
| `d17-acc-p6` (p=0.006) | 17 | Accurate (R=13) | 400 000 | 1.63e-2 | 8.78e-3 | **1.86** | <1e-300 | grows with d |
| `d17-fast-p6` (p=0.006) | 17 | Fast (R=9, far above RF) | 400 000 | 1.63e-2 | 1.36e-2 | 1.20 | 2e-45 | weak but positive |
| `d21-acc-p6-200k` (p=0.006) | 21 | Accurate (R=13) | 200 000 | 1.16e-2 | 5.56e-3 | **2.10** | 2.4e-191 | crosses 2×, smallest margin |
| `d21-acc-p6-100k` (p=0.006) | 21 | Accurate (R=13) | 100 000 | 1.21e-2 | 5.38e-3 | **2.25** | 3.1e-115 | **crosses 2×** |
| `d21-acc-p6` (p=0.006, 50k draw) | 21 | Accurate (R=13) | 50 000 | 1.24e-2 | 5.51e-3 | 2.25 | 2.2e-60 | crosses 2× |

Headline row in counts: **175 → 111** logical failures in 800 000 shots (d=13, Accurate). The two
d=9 rows differ in sign — exactly what a sub-2σ effect looks like at these shot counts — so only the
largest run should be quoted.

**What reproduces:** the throughput claim --- the pipeline's own PyMatching-time ratio reads
1.4--3.2× across our runs (3.1× for the d=21 row).

**What does not reproduce at small distance:** the "at least 2×" reduction holds only above d=17.
We measure 1.58× at d=13, none at d=9, and 2.10--2.25× at d=21 (three independent draws).

The `p=0.006` rows rescale the public 25-parameter model from its shipped p=0.003 defaults; at
p=0.003 the rebuilt model reproduces `config_public.yaml` **exactly** (asserted by
`nv_make_samples.py`, so the rescaling cannot silently change the model shape). They show the
surface gain growing with distance and **crossing the stated claim**: 1.69× (d=13) → 1.86×
(d=17) → **2.10--2.25×** (d=21). Three draws at d=21 give 2.25× (50k), 2.25× (100k) and 2.10×
(200k; 4659 → 2222 failures, z = 29.5): all exceed 2×, but the largest draw sits closest to it, so
the fair summary is "meets the claim by 5--12%". 400k shots per basis is OOM-killed by the
container's memory limit. The colour d=31 attempt is blocked by the vendor's own dense precompute
(89342×2696071 = 224 GiB against a 2 GiB guard), recorded in
`results/gpu/color_d31_precompute_failure.log`.

**Caveats that bound the claim** (also in the paper):
- noise = the public 25-parameter model at p = 0.003, or rebuilt at p = 0.006 (identical to the
  shipped one at p = 0.003), fed by the vendor's generator;
- the surface ladder stops at d = 21 and the colour one at d = 13; the vendor's headline figures
  live at d = 31 and at p = 0.2 % for colour;
- single seed per draw (three draws at d = 21); stim's seeded stream is **not portable across
  machines** (25 vs 30 X-basis failures on the same seed and shot count), so the plumbing check is
  within-machine by construction;
- no correlated matching, and no comparison against the vendor's GB300 latency numbers.

## Colour code: a different path, and a claim that *is* met

The colour pipeline is not the surface one: it decodes the residual with **Chromobius** on an
in-memory torch datapipe fed by an **augmented-DEM bundle**, so it reads no `.dets` files. The
bundle is built once per `(distance, rounds, basis)` with the vendor's own script:

```bash
cd <repo>   # frames_data must live at the repo root; the public validator points there
PYTHONPATH=code python code/qec/precompute_dem.py --code color \
    --distance 9 --n_rounds 9 --basis X --dem_output_dir frames_data   # and --basis Z
python scripts/nv_run_color.py --nvidia-repo <repo> --code color ... # driver in this repo
```

Result (A800, model **B** cascade, R=13, p=0.003, `results/gpu/color_d9_200k.json`):

| basis | Chromobius | + pre-decoder | ratio |
|---|---|---|---|
| X | 4.956e-2 (9912/200000) | 1.985e-2 (3969/200000) | **2.50×** |
| Z | 5.205e-2 (10410/200000) | 2.315e-2 (4631/200000) | **2.25×** |
| pooled | 5.081e-2 (20322/400000) | 2.150e-2 (8600/400000) | **2.36×**, z = 70 |
| d=13 pooled (50k shots/basis) | 4.673e-2 (4673/100000) | 1.012e-2 (1012/100000) | **4.62×**, z = 49 |

Syndrome density falls by **88.3 %**, and the decode time by **4.3×** (18.8 → 4.4 µs per round) on the
same runs. So the colour model card's "at least 2×" **is met at d = 9**, while the surface model
stays below its own "at least 2×" at d ≤ 13 — under one protocol, one machine and one filing
convention. That asymmetry is the honest summary: the apparatus reproduces what holds and declines
to reproduce what does not.

## Cost (measured, CPU vs GPU)

| quantity | value |
|---|---|
| Surface Fast forward, d=9, CPU | 16.05 ms/shot |
| Full pipeline, d=9, **CPU** | **0.66 s/shot** (~41× the network) |
| Full pipeline, d=13, **A800** | ~2–4 s per 1 000 shots (400 k-shot runs finish in minutes) |
| Colour forward, d=13, **CPU** | 151 ms/shot (hence the GPU) |

The CPU path is why the first attempt could only afford 2 000 shots; on the GPU the same 400 000-shot
runs take minutes.

## Reproduce

```bash
# 1) once: log in and accept the terms on the three model pages
hf auth login

# 2) download (also works with HF_HUB_DISABLE_SYMLINKS=1 on Windows without Developer Mode)
python -c "from huggingface_hub import snapshot_download as d; [d(r, local_dir=f'models/{n}') for r,n in [('nvidia/Ising-Decoder-SurfaceCode-1-Fast','SurfaceCode-1-Fast'),('nvidia/Ising-Decoder-SurfaceCode-1-Accurate','SurfaceCode-1-Accurate'),('nvidia/Ising-Decoder-ColorCode-1-Fast','ColorCode-1-Fast')]]"

# 3) samples in the official format, with the official 25-parameter noise model
python scripts/nv_make_samples.py --nvidia-code-dir <repo>/code \
    --distance 13 --rounds 13 --basis X --shots 400000 --twenty-five-param --out test_data/d13_T13_400k
python scripts/nv_make_samples.py --nvidia-code-dir <repo>/code \
    --distance 13 --rounds 13 --basis Z --shots 400000 --twenty-five-param --out test_data/d13_T13_400k

# 4) baseline and pre-decoder, same samples, through the vendor's code
python scripts/nv_run_inference.py --nvidia-repo <repo> --distance 13 --rounds 13 \
    --samples-dir test_data/d13_T13_400k --decode-mode pymatching_only --num-samples 400000
python scripts/nv_run_inference.py --nvidia-repo <repo> --distance 13 --rounds 13 \
    --samples-dir test_data/d13_T13_400k --decode-mode ising_decoding_pymatching --num-samples 400000 \
    --checkpoint models/SurfaceCode-1-Accurate/*_fp16.safetensors | tee results/gpu/d13_acc_400k.log

# 5) parse into machine-readable rows with counts, CIs and a two-proportion test
python scripts/nv_parse_log.py --log results/gpu/d13_acc_400k.log \
    --out results/nv_ai_side.json --label d13-accurate-400k-gpu --shots 400000 --distance 13
```

## What this changes in the paper

The sentence "the vendor checkpoints are unverified by us" is gone: **both** models are measured
through the vendor's own code — the surface checkpoints at d = 9, 13 (p = 0.003) and 13, 17
(p = 0.006), the colour checkpoint at d = 9 and 13 on its own Chromobius path.

The outcome is split, and the paper reports it that way:

- **colour**: 2.36× (d = 9) and 4.62× (d = 13) — above the model card's "at least 2×", and growing
  with distance, as the vendor describes;
- **surface**: 1.58× (d = 13, p = 0.003), 1.69× (d = 13, p = 0.006) and 1.86× (d = 17, p = 0.006) —
  significant, growing with distance, but **below** the stated "at least 2×" at the distances we can
  afford, and indistinguishable from the baseline at d = 9.

Neither half is a refutation: the vendor's largest figures are at d = 31, which we did not run.
