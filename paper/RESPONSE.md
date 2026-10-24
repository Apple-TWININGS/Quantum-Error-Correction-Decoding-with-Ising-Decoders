# Response to review

Point-by-point mapping from the review to what changed in this revision. Every "measured" claim below
is reproducible from the commands in `paper/main.tex` Appendix A and in `results/RESULTS.md`; the
numbers are quoted from generated macros, not typed by hand.

## Major

### M1 — selling point vs. content mismatch
**Accepted.** We kept the AI-assisted framing but removed the gap the reviewer identified: the
pre-decoder chain is now exercised end-to-end with a public stand-in (`scripts/toy_precoder.py`,
§4.5). The composition is exact, not a demo: a predicted measurement frame induces detector and
logical flips through stim's linear measurement-to-detector map, the residual goes to MWPM, and the
final answer is the XOR of both observable contributions. Two falsifiable checks are reported:

- **oracle unit test** — given the true frame, the logical error rate must be exactly 0 (it is, at
  d = 3/5/7); a wiring error anywhere in the observable bookkeeping would break it;
- **partial oracle** — knowing the frame on a random fraction q of shots must interpolate
  monotonically from plain MWPM (q = 0) to zero (q = 1); it does, at every distance.

The stand-in itself is deliberately weak (MLP, 288k parameters, 300k training samples) and is
**worse** than MWPM (d = 3: 3.39e-3 vs 2.29e-3), reported as a negative result. Contributions were
also re-ranked: the threshold result now carries formal tests, and the colour-code item is a
*tested* attribution rather than a "we reproduced it" claim.

### M2 — evidence for the colour-code offset attribution was indirect
**Accepted; the claim was strengthened by experiment, and its remaining gap is now stated.**
`scripts/color_fault_test.py` re-inserts the documented post-`MR` 2p preparation fault (X after
`MR`, Z after `MRX`) into the same circuits:

| quantity | result |
|---|---|
| detector-error-model weight | **×1.11**, constant across every (d, p) cell |
| syndrome density | ×1.06–1.08 |
| Chromobius on the faulted DEM | **rejected** — "Failed to decompose a complex error instruction … undecomposed X detectors" (same-basis hyperedge) |

The rejection reproduces the vendor's stated reason for omitting the channel, rather than taking it
on trust. Independently, solving the LER comparison for a multiplicative p shift gives **k =
1.10–1.18**, the same magnitude as the 1.11× error-budget increase.

The manuscript wording was also softened exactly where the reviewer asked: "we trace the offset to"
became "the magnitude is independently corroborated; the loop is **not** closed, because Chromobius
rejects the faulted model, and the vendor's exact Si1000 semantics may differ in other ways".

### M3 — statistical rigour of the threshold interval
**Accepted.** Two changes:

1. **Formal tests.** The per-round rates are compared with a two-proportion z-test using delta-method
   standard errors (per-shot counts are *not* comparable across distances, since rounds = d), with
   Holm correction. Result: p = 1.60e-1 (not significant) at 1.2 %, p = 7.64e-9 (significant
   reversal) at 1.5 %.
2. **Crossing with uncertainty.** Each distance's curve is fitted as a quadratic in log p; the
   pairwise crossings are solved analytically and bootstrapped (400 binomial resamples):
   **1.27 % [1.23 %, 1.32 %]** for d = 3 vs 9, and 1.25/1.26/1.31 % for the other pairs — one common
   window, as a genuine threshold requires.

Shot counts: 20 000 per cell, which is what makes the 0.04 pp resolution at the crossing possible;
the bootstrap interval captures the remaining statistical uncertainty.

### M4 — latency methodology
**Accepted; the analysis was rebuilt.**
- **Repetition.** Absolute latencies moved by 3–4× between identical runs on the same machine, so
  every row is now the median over independent repetitions with the observed range, and the paper
  uses ratios and orders of magnitude. The between-repetition spread of p99 reaches 44 %, which is
  reported.
- **Fixed vs marginal.** A linear fit to `t(N) = a + bN` was tried and rejected: one large-N point
  dominates it and produces a nonsensical intercept (we report this in the manuscript rather than
  hiding it). Instead the two endpoints are *measured*: `t(1)` (one batched call) and the amortised
  cost at the largest batch. For PyMatching at d = 3 that is 4.60 µs vs 0.33 µs/shot (13.8×); at
  d = 9 it is 1.4×. For Chromobius the amortised cost is not lower at all (0.7× at d = 5), i.e.
  batching does not help there — an honest correction of the earlier "interpreter-bound" framing.

### M5 — ">300×" handling
**Accepted.** The paper now distinguishes three statuses everywhere: *measured here*, *trend
reproduced*, and *unverified by us (gated)*. The claims table uses "unverified by us (gated)" and an
explicit sentence states that an access barrier is not evidence the vendor is wrong. The words "not
reproduced" no longer appear as a status, and Table 1 is captioned "as documented, not independently
verified".

## Minor

| Item | Action |
|---|---|
| **M6** (model-card numbers) | Table 1 caption now says "as documented, not independently verified"; the numbers are quoted from the model cards, which are cited. |
| **M7** (flag saturated cells) | Rows with p ≥ 2 % carry a `†` marker in the table *and* are explained in the caption. |
| **M8** (Λ fit robustness) | Leave-one-distance-out refits (range 2.87–3.51, 22 % spread) and the log-residual (0.072 dex) are reported; Λ is quoted at a fixed reference p instead of "the best fit". |
| **M9** (rounds = 4d vs d) | A sentence in §3 states that the asymmetry follows the vendor's reference sweep, affects per-shot totals, and not the per-round rates that are compared. |
| **M10** (oracle provenance) | Appendix B now names the upstream file, the PGF figure and the mirroring script, and states the values are never aggregated into a result of this repository. |
| **M11** (references) | The two 2026 entries are marked as preprints; web sources carry an access date (2026-10-25). |
| **M12** (language) | The abstract was cut to ~200 words; the "what we do not reproduce" paragraph moved to the introduction; "measured rather than quoted" now appears only in the title and once in the conclusion (rephrased). |

## What is still not done, and why

**Correction after the first revision:** an earlier draft described the checkpoints as "gated" in a
way that implied inaccessibility. They are not: the three weight files are publicly listed, openly
licensed (NVIDIA Open Model License for the surface-code pair, OpenMDW-1.1 for the colour-code
model) and only **auto-gated** on Hugging Face — one login plus a one-time terms acceptance, after
which the download is granted automatically, with no manual approval step. The weight files are 1.83,
3.60 and 5.90 MB. There are no weight assets in the GitHub releases (three releases, zero assets).
The manuscript now says this explicitly, because the honest sentence is "we have not run this yet",
not "this cannot be reproduced".

What actually blocks a same-day number is the *pipeline*, not the licence: the official inference
path consumes syndromes from its own in-memory datapipe and, for colour codes, requires a
precomputed augmented-DEM bundle, so the correct route is to drive the official repository rather
than to hand-roll a tensor interface. The commands are in `bench_official/README_RUN.md`, and the
harness in `scripts/toy_precoder.py` shows exactly how the residual chain is validated once a
checkpoint is available. Running the real checkpoint on CPU and reporting its LER (with CPU latency
explicitly labelled as not comparable to the vendor's GPU numbers) is the next step, and it is a
matter of credentials and compute, not of missing method.
