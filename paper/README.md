# The paper (`paper/`)

**Reproducible Baselines for AI-Assisted Real-Time Quantum Error Correction:
Surface Codes and Triangular Colour Codes, Measured Rather than Quoted**

- Read: [`main.pdf`](main.pdf) (13 pages)
- Source: [`main.tex`](main.tex), references [`refs.bib`](refs.bib)
- Figures: [`figures/`](figures/) — generated, not drawn by hand
- Tables and macros: [`generated/`](generated/) — generated, **do not edit**

## The rule this paper follows

The manuscript contains **no hand-typed measurement**. Every number in the prose is a macro
emitted by `scripts/make_tables.py` from the raw rows in `results/*.jsonl`:

```
results/*.jsonl ──make_figures.py──► paper/figures/*.pdf
                └─make_tables.py───► paper/generated/macros.tex
                                     paper/generated/tab_*.tex
```

That is why a figure and the sentence next to it cannot disagree, and why re-running the sweep
updates the paper instead of creating a second, contradictory set of numbers.

## Rebuild

```bash
# 1. regenerate figures + tables from the measured rows
python scripts/make_figures.py
python scripts/make_tables.py

# 2. compile (pdflatex + bibtex; MiKTeX or TeX Live both work)
cd paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

The build is warning-clean apart from harmless MiKTeX "you have not checked for updates"
messages; there are no overfull boxes.

## What the paper does and does not claim

| Section | Claim |
|---|---|
| §4.1 | Surface-code LER ladder, measured threshold crossing (1.2%–1.5%), Λ fit, **and** the saturation artefact that forces us to stop using per-round rates at p ≥ 2% |
| §4.2 | Colour-code Chromobius baseline reproduced in *trend*, with the absolute offset quantified as a function of p and traced to a documented circuit-model difference |
| §4.3 | Single-shot latency percentiles, with interpreter overhead separated from decoder cost |
| §4.4 | Seed-to-seed spread, shown to be consistent with binomial noise |
| §6 | Explicit non-reproduction: gated checkpoints, the official in-memory pipeline, GPU-only latency claims, the ~356× headline |

Section 6 is not a disclaimer bolted on at the end; it is the point of the exercise. A baseline
paper that hides what it could not check is worse than no paper, because the missing check is
invisible to the reader.
