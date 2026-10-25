# Response to review

> Each round below describes the state of the manuscript *at that time*; later rounds supersede the
> status words quoted in earlier ones (the current vocabulary is measured / reproduced in trend /
> below the stated claim / not attempted, and the paper is 20 pages).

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

## Round 2 (N1–N10)

### N1 — the baseline claim now has a countable evidence chain
**Accepted, and made mechanical.** The claim was "the vendor pipeline reproduces our independent
PyMatching rates exactly", which left two things undefined. Both are fixed:

- **Failure counts, not adjectives.** Both paths decode the *same* `.dets` directory, and the
  comparison is now on integer counts: **X: 25 failures in 20 000 shots, Z: 17 in 20 000**, on both
  sides, with Wilson intervals. The check is automated in `scripts/nv_check_baseline.py`, which
  exits non-zero if the counts disagree, and it writes `results/nv_baseline_check.json`. The local
  counts come from `results/nv_local_baseline.json`, written by `nv_make_samples.py` for exactly the
  sample set it produced (same seed → same files).
- **What the noise models are.** The check is a *plumbing* check, not a physics check: because both
  sides decode identical samples, the noise model cancels. Both use the vendor's **25-parameter**
  model, *not* the uniform four-knob convention of §4.1, and §4.6 now says so explicitly, together
  with the consequence: no number in that subsection is compared with the sweep tables. So
  "exactly" was never a coincidence of two different conventions landing on the same value — it is
  the same input through two code paths.

### N2 — status words are now self-consistent
The colour row of the claims table said "not attempted", which contradicted §4.6 (the colour
network cost *was* measured). It now reads **"not resolved for the colour checkpoint (network cost
measured; full pipeline not run at d = 31)"**, and the three status words
(measured / reproduced in trend / not resolved) are used per row.

### N3–N10 (text and consistency)

| item | action |
|---|---|
| **N3** weights vs parameters | §4.6 now states the mapping: 0.91M → 1.83 MB, 1.79M → 3.60 MB, 2.94M → 5.90 MB, i.e. exactly **2 bytes per parameter** (the fp16 export the model cards describe). |
| **N4** stand-in is an MLP, vendor is a 3D CNN | §4.5 now says explicitly that the architecture difference means the stand-in tests *whether the harness resolves pre-decoder quality*, not whether an MLP can substitute a CNN. |
| **N5** "we tried the fit" lacked a number | §4.3 now quotes it: at d = 9 the affine fit returned a fixed cost of **473 µs**, against a measured cost of one call of **12.75 µs**. |
| **N6** fig:batch caption vs text | caption now says the amortised cost is **not lower** than a single call (ratio ≈ 1, if anything slightly above), matching the text. |
| **N7** fit form | §4.1 now states the **quadratic in log p** form, which is what the Threats section warns about. |
| **N8** references | arXiv identifiers are now visible in the bibliography for the four preprints (2312.08813, 2303.15933, 2604.12841, 2607.10058); the software/model-card entries carry **access dates (2026-10-25)**. |
| **N9** abstract length | cut to **187 words**; the former (v) is merged into (iv). |
| **N10** appendix oracle pointer | the `--compare-oracle` line now has a comment pointing at `scripts/nvidia_oracle.py` and the Data-availability section. |

The paper is 20 pages; the build is warning-clean apart from harmless MiKTeX update messages, and
re-running the generators leaves `git status` empty.

## Round 3 (after the GPU run) — the AI side is now measured, not promised

A GPU instance (A800 80 GB) became available, so the experiment the earlier revisions only described
was run. Nothing in the method changed; the status of one row did.

| configuration | shots/basis | baseline → after | ratio | test |
|---|---|---|---|---|
| d = 13, **Accurate** (R = 13, native) | 400 000 | 2.19e-4 → 1.39e-4 (175 → 111 failures in 800 000 shots) | **1.58×** | p = 1.5e-4, significant |
| d = 13, Accurate | 200 000 | 2.20e-4 → 1.50e-4 | 1.47× | p = 0.021 |
| d = 9, Fast (R = 9, native) | 400 000 | 1.19e-3 → 1.25e-3 | 0.95× | p = 0.29, n.s. |
| d = 9, Fast | 100 000 | 1.24e-3 → 1.08e-3 | 1.15× | p = 0.13, n.s. |
| d = 13, Fast (above its receptive field) | 400 000 | 2.19e-4 → 2.46e-4 | 0.89× | p = 0.25 |

Consequences:

1. **§4.6** reports these with counts, intervals and a two-proportion test, and states plainly that
   the measured reduction is **below** the model card's "at least 2×" at d ≤ 13, while the
   *throughput* claim (1.4–2.8× in the pipeline's own PyMatching-time ratio) does reproduce.
2. **Status words**: the AI row moves from *not resolved* to *measured*, with a new status
   *below the stated claim*; §6 renames the remaining gaps (colour checkpoint, d ≥ 17, GB300 latency)
   and notes that none is an access barrier any more.
3. **New threat to validity**: the same stim seed and shot count gave 25 (Windows) and 30 (GPU box)
   X-basis failures in our own runs, so seeded streams are not portable across machines; the
   plumbing check in §4.6 is therefore stated as a within-machine comparison by construction.
4. Abstract and conclusion now carry the 1.6× figure instead of a promise to measure it.

**And the colour checkpoint, run the same way, meets its claim.** The colour path is different code
(Chromobius on the residual, augmented-DEM bundle from the vendor's own `precompute_dem.py --code
color`, in-memory datapipe, no `.dets`), driven by the new `scripts/nv_run_color.py`. At d = 9 with
200 000 shots per basis: Chromobius alone 5.081e-2 (20322/400000), pre-decoded 2.150e-2
(8600/400000), **2.36×**, z = 70; per basis 2.50× (X) and 2.25× (Z); syndrome density −88.3 % and
decode time −4.3× on the same runs. At d = 13 (50 000 shots/basis) the same checkpoint gives
4.673e-2 → 1.012e-2, **4.62×** (4673 → 1012 in 100 000 shots, z = 49). Both distances are above
the colour model card's "at least 2×", and the growth from 2.36× to 4.62× is the trend the
vendor describes.

This asymmetry is the most useful outcome of the round: one protocol, one machine, one filing
convention reproduces the colour claim and fails to reach the surface claim at d ≤ 13. It rules out
"the benchmark is set up to make the vendor look bad" as an explanation, and it lets the paper say
which claim survives an independent check.

## Round 4 (consistency pass after the GPU run)

A reviewer read `main.tex` directly and caught six places where the prose had not caught up with the
measurements. All six are fixed in the source; none required new experiments.

| item | what was wrong | fix |
|---|---|---|
| 1 | The abstract still said the gain was "not resolved at CPU-affordable shot counts --- a statement about compute, not correctness", which is the pre-GPU text. | Rewritten to state the measured split: colour *2.36×* (d=9) / *4.62×* (d=13) versus surface *1.58×* (d=13) and nothing measurable at d=9. 189 words. |
| 2 | §4.6 opened with "the weights turned out to be obtainable", while §7 still listed the colour checkpoint as not run --- contradictory. | §4.6 now says in its first paragraph that the colour checkpoint needs its own route (Chromobius + precomputed augmented-DEM bundle) *and that we run it further down the section*; §7's colour gap is deleted. |
| 3 | `tab:claims` marked colour "measured and met" while the text never said whether that checkpoint was run. | It was run: d=9 (200k shots/basis, 2.36×) and d=13 (50k, 4.62×). The appendix now carries the full colour command block (`precompute_dem.py --code color`, `nv_run_color.py`, `nv_parse_color.py`), and the row cites both distances. |
| 4 | §3 said every cell uses seed 42; §4.5 re-runs cells with seeds 1--3, leaving the main-result seed ambiguous. | §3 now states that the main $(p,d)$ sweep is seeded 42 throughout and that the seed-robustness table deliberately uses seeds 1--3, with every row carrying its seed so the two sets cannot be confused. |
| 5 | The appendix example used `--num-samples 20000`, while the d=13 result quoted in the text is 400 000 per basis. | The appendix example is now the command actually run (d=13, 400 000 shots per basis, both decode modes), so the flags match the macros. |
| 6 | "A statement about compute, not correctness" no longer described the situation once the surface 1.6× had been measured. | Phrase removed. The closing paragraph reports both halves (colour met, surface below) with intervals rather than characterising the gap as a compute artefact. |

Two further consistency repairs in the same pass: the status vocabulary is now
*measured* / *reproduced in trend* / *below the stated claim* / *not attempted* everywhere (the
introduction and the claims-table caption still had the older "unverified by us"), and the Threats
section states that seeded stim streams do not reproduce across machines, which is why the AI-side
plumbing check is a within-machine comparison.

**Measurement added in the same pass**, from the box that came back online: at $p=0.006$ (the public
25-parameter model rescaled from its shipped $p=0.003$ defaults, verified bit-identical at
$p=0.003$) the surface gain grows with distance --- **1.69× at d=13** and **1.86× at d=17**, both
significant, neither reaching 2×. Logs are committed under `results/gpu/`.

## Round 5 (the distance ladder closes)

The reviewer's implicit question --- does the surface gain ever reach the stated "at least 2×"? ---
now has a measured answer.

| configuration | shots/basis | baseline → after | ratio | test |
|---|---|---|---|---|
| surface, Accurate, d=21, p=0.006 | 50 000 | 1.242e-2 → 5.51e-3 (1242 → 551 failures) | **2.25×** | z = 16.4, p = 2.2e-60 |

Together with d=13 (1.69×) and d=17 (1.86×) at the same noise, this makes the surface ladder
monotone in the right direction and shows the model card's "at least 2×" **is met, but only beyond
d=17**. The abstract, §4.6, the claims table and the conclusion were rewritten from "does not reach
it" to "reaches it at d=21", while keeping the honest half (below 2× at d ≤ 17).

Two engineering limits are now recorded as such rather than as vague gaps:

- surface d=21 at 400 000 shots/basis is **OOM-killed** by the container's memory limit; 50 000 fits
  and gives 1242 baseline failures, which resolves 2.25× versus 2.0×.
- colour d=31 dies inside the vendor's own precompute: it builds a *dense* augmented DEM and reports
  H shape 89342×2696071 = **224 GiB** against a 2 GiB guard (log committed as
  `results/gpu/color_d31_precompute_failure.log`). The claim at that distance is therefore
  *not attempted* for a concrete, reproducible reason.

## What changed between the first and second revision (context for N1)

**Correction made in the first revision:** an earlier draft described the checkpoints as "gated" in a
way that implied inaccessibility. They are not: the three weight files are publicly listed, openly
licensed (NVIDIA Open Model License for the surface-code pair, OpenMDW-1.1 for the colour-code
model) and only **auto-gated** on Hugging Face — one login plus a one-time terms acceptance, after
which the download is granted automatically, with no manual approval step. The weight files are 1.83,
3.60 and 5.90 MB. There are no weight assets in the GitHub releases (three releases, zero assets).

What blocks a same-day *gain* number is compute, not access: at d = 9 the vendor pipeline costs
0.66 s per shot on CPU (41× the network), and the colour checkpoint's network alone costs 151 ms per
shot. The weights have been downloaded and driven through the vendor's own code; the status word for
the gain is therefore **not resolved**, not "unverified" and not "refuted". Running to a decisive
shot count is a matter of a GPU node, not of missing method.
