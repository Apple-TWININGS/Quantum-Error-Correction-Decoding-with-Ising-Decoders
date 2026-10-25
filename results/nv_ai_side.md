# AI side: vendor checkpoints, driven through the vendor pipeline

> Status: **measured**, on CPU, with the official weights and the official inference code.
> This file records exactly what was run, so the numbers can be reproduced or refuted.

## Access (correcting an earlier assumption in this repository)

| | |
|---|---|
| Where | Hugging Face, `nvidia/Ising-Decoder-{SurfaceCode-1-Fast,SurfaceCode-1-Accurate,ColorCode-1-Fast}` |
| Gating | `gated=auto`, `private=False` — a login plus a one-time terms acceptance, **granted automatically** |
| Licences | NVIDIA Open Model License (surface pair), OpenMDW-1.1 (colour) |
| Weights | 1.83 MB / 3.60 MB / 5.90 MB, `*_fp16.safetensors` |
| GitHub | `NVIDIA/Ising-Decoding` has three releases and **zero assets** — the weights are not on GitHub |

So "the weights are open" is right; anonymous download returns `401 GatedRepoError`, a token
returns them. Everything below was produced after `hf auth login` stored a read token.

## What was run

| piece | what was used |
|---|---|
| circuits & syndromes | NVIDIA's `qec.surface_code.memory_circuit.MemoryCircuit` with the public **25-parameter noise model** from `conf/config_public.yaml` (`scripts/nv_make_samples.py`) |
| sample format | official `.dets` + `metadata_<basis>.json` (`write_stim_detector_samples`, `build_stim_sample_metadata`) |
| inference | NVIDIA's `evaluation.inference.run_inference` via `scripts/nv_run_inference.py` (the shell launcher hard-requires `nvidia-smi`; the Python path falls back to CPU) |
| baseline column | the same pipeline with `PREDECODER_DECODE_MODE=pymatching_only` |
| pre-decoder column | `PREDECODER_DECODE_MODE=ising_decoding_pymatching` with the checkpoint |
| checkpoint | `SurfaceCode-1-Fast` (auto-detected from safetensors metadata: `model_id=1`, R=9, 912,772 parameters) |
| device | CPU (torch 2.11.0+cpu), `torch.compile` disabled (Inductor needs MSVC `cl.exe`) |

The baseline column reproduces the PyMatching numbers computed independently in
`scripts/nv_make_samples.py` bit-for-bit, which is the check that the pipeline really is
reading *our* samples and not regenerating its own.

## Results

All numbers below come from `results/nv_ai_side.json`, parsed from the saved logs by
`scripts/nv_parse_log.py` (the official pipeline prints its table and returns nothing).

| run | d | model | shots/basis | baseline | after pre-decoder | ratio | 95% CI |
|---|---|---|---|---|---|---|---|
| `d9-fast` | 9 (native, trained d=T=9) | Fast, R=9 | 2 000 | 7.50e-4 | 7.50e-4 | 1.00 | overlap |
| `d5-fast-sanity` | 5 (below R=9) | Fast, R=9 | 2 000 | 5.75e-3 | 4.75e-3 | 1.21 | overlap |

Per basis at `d=9`: X 3 → 1 errors, Z 0 → 2 errors. That is the whole point: at the shot count
this CPU can afford, **the claim is not resolvable** --- not refuted, not confirmed. The 95\,\%
Wilson intervals overlap in every cell, which is why the paper reports "not resolved" as a status
rather than a gain.

The *baseline* column, by contrast, is a hard check, and it is now countable rather than adjectival:
both paths decode the **same** `.dets` directory, and the failure counts agree exactly ---
**X: 25 / 20 000, Z: 17 / 20 000** on both sides (`results/nv_baseline_check.json`, produced by
`scripts/nv_check_baseline.py`, which exits non-zero on disagreement). The local counts are written
by `nv_make_samples.py` for exactly the files it produced (`results/nv_local_baseline.json`).

Two clarifications the reviewers were right to demand:

- this is a **plumbing** check, not a physics check: because both sides decode identical samples the
  noise model cancels out, and it says nothing about which noise model is right;
- both sides use the vendor's **25-parameter** model, **not** the uniform four-knob convention of
  `scripts/sweep_bench.py`. The two conventions' LERs are therefore *not* comparable, and no number
  in §4.6 is compared with the sweep tables.

**d = 5 is a sanity run, not a claim**: the surface-code checkpoint was trained at d = T = 9 and
its model card explicitly says distances below the receptive field were not evaluated and no
performance is claimed there.

## Cost on CPU (measured)

| quantity | value |
|---|---|
| checkpoint forward, Surface Fast @ d=9 | 16.05 ms/shot |
| full pipeline (forward + homological equivalence + residual matching), d=9 | **0.66 s/shot** (~41× the network) |
| checkpoint forward, Color Fast @ d=13 | 150.76 ms/shot |

So a decisive d=9 evaluation (say 20 000 shots × 2 bases) is ~7 CPU-hours of post-processing, and
the colour checkpoint's network alone would be ~100 min for the same shot count *before* post-
processing. **That is why the colour checkpoint is not reported here: it is a compute limit, not a
method limit.**

## Reproduce

```bash
# 1) once: log in and accept the terms on the three model pages
hf auth login

# 2) download (also works with HF_HUB_DISABLE_SYMLINKS=1 on Windows without Developer Mode)
python -c "from huggingface_hub import snapshot_download as d; [d(r, local_dir=f'models/{n}') for r,n in [('nvidia/Ising-Decoder-SurfaceCode-1-Fast','SurfaceCode-1-Fast'),('nvidia/Ising-Decoder-SurfaceCode-1-Accurate','SurfaceCode-1-Accurate'),('nvidia/Ising-Decoder-ColorCode-1-Fast','ColorCode-1-Fast')]]"

# 3) samples in the official format, with the official 25-parameter noise model
python scripts/nv_make_samples.py --nvidia-code-dir <repo>/code \
    --distance 9 --rounds 9 --basis X --shots 20000 --twenty-five-param --out test_data/d9_T9
python scripts/nv_make_samples.py --nvidia-code-dir <repo>/code \
    --distance 9 --rounds 9 --basis Z --shots 20000 --twenty-five-param --out test_data/d9_T9

# 4) baseline and pre-decoder, same samples, through the vendor's code
python scripts/nv_run_inference.py --nvidia-repo <repo> --distance 9 --rounds 9 \
    --samples-dir test_data/d9_T9 --decode-mode pymatching_only --num-samples 20000 \
    --exp-tag d9_baseline | tee results/nv_inference_d9_baseline.log
python scripts/nv_run_inference.py --nvidia-repo <repo> --distance 9 --rounds 9 \
    --samples-dir test_data/d9_T9 --decode-mode ising_decoding_pymatching --num-samples 20000 \
    --checkpoint models/SurfaceCode-1-Fast/ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors \
    --exp-tag d9_fast | tee results/nv_inference_d9_fast.log

# 5) parse into a machine-readable row
python scripts/nv_parse_log.py --log results/nv_inference_d9_fast.log \
    --out results/nv_ai_side.json --label "d9-fast" --shots 20000 \
    --checkpoint ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors
```

## What this changes in the paper

The sentence "the vendor checkpoints are unverified by us" is no longer accurate for the surface
model: it is measured, at its own training distance, on CPU, with the vendor's code. What remains
unmeasured is (i) the colour checkpoint (compute-bound here), (ii) the GPU latency claims, and (iii)
distances above the receptive field, where the vendor reports the larger gains.
