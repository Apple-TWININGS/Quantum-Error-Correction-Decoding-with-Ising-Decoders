# The paper (`paper/`)

**Reproducible Baselines for AI-Assisted Real-Time Quantum Error Correction:
Surface Codes and Triangular Colour Codes, Measured Rather than Quoted**

- Read: [`main.pdf`](main.pdf) (20 pages)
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
| §4.1 | Surface-code LER ladder; threshold located at 1.27% [1.23–1.32] by fitted crossings with formal per-round tests; Λ fit with leave-one-out robustness; **and** the saturation artefact that forces us to stop using per-round rates at p ≥ 2% |
| §4.2 | Colour-code Chromobius baseline reproduced in *trend*; the offset is **tested** by re-inserting the documented post-`MR` fault (DEM weight ×1.11, Chromobius rejects the faulted model) and cross-checked against an independently inferred effective p shift (k = 1.10–1.18) — with the parts that remain unclosed stated explicitly |
| §4.3 | Decode latency with repeated timings and the between-run range, fixed (`t(1)`) versus amortised cost measured rather than fitted, and bootstrap intervals on the tail |
| §4.4 | Seed-to-seed spread, shown to be consistent with binomial noise |
| §4.5 | The full pre-decoder → residual → global-decoder chain exercised with a public stand-in: oracle unit test exact, partial oracle monotone, weak stand-in worse than MWPM (negative result) |
| §4.6 | The vendor checkpoints run through the vendor's own pipelines on an A800: colour meets its stated "at least 2×" (2.36× at d=9, 4.62× at d=13); surface is below it at d ≤ 17 (1.58× at d=13, 1.86× at d=17 with p=0.006) and **reaches 2.25× at d=21**; throughput reproduces (1.4–3.2×) |
| §6 | What remains out of reach: distances beyond d=21, the colour card's d=31 headline, GPU-vs-GB300 latency — marked *not attempted*, not refuted; the status vocabulary is measured / reproduced in trend / below the stated claim / not attempted |

Section 6 is not a disclaimer bolted on at the end; it is the point of the exercise. A baseline
paper that hides what it could not check is worse than no paper, because the missing check is
invisible to the reader — but claiming a vendor number is *wrong* because we could not reproduce it
under different conditions would be a different mistake, and the paper avoids that one too.
