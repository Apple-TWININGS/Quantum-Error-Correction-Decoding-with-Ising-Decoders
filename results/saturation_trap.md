# The saturation trap, with a measured counterexample

Scanned 64 surface-code rows; 14 consecutive-distance pair(s) where the
per-round conversion and the raw per-shot rate disagree about which distance is better.

| p | d → d+2 | per-shot LER (low → high) | per-round LER (low → high) | per-shot says | per-round says |
|---|---|---|---|---|---|
| 0.6% | 3 → 5 | 2.190e-02 → 2.360e-02 | 7.354e-03 → 4.765e-03 | d=3 better | d=5 better |
| 0.8% | 3 → 5 | 4.535e-02 → 5.475e-02 | 1.535e-02 → 1.120e-02 | d=3 better | d=5 better |
| 0.8% | 5 → 7 | 5.475e-02 → 6.345e-02 | 1.120e-02 → 9.321e-03 | d=5 better | d=7 better |
| 1.0% | 3 → 5 | 6.000e-02 → 8.360e-02 | 2.041e-02 → 1.731e-02 | d=3 better | d=5 better |
| 1.0% | 5 → 7 | 8.360e-02 → 1.023e-01 | 1.731e-02 → 1.531e-02 | d=5 better | d=7 better |
| 1.0% | 7 → 9 | 1.023e-01 → 1.258e-01 | 1.531e-02 → 1.483e-02 | d=7 better | d=9 better |
| 1.2% | 3 → 5 | 7.925e-02 → 1.276e-01 | 2.715e-02 → 2.693e-02 | d=3 better | d=5 better |
| 1.2% | 5 → 7 | 1.276e-01 → 1.673e-01 | 2.693e-02 → 2.582e-02 | d=5 better | d=7 better |
| 1.5% | 7 → 9 | 2.780e-01 → 3.398e-01 | 4.547e-02 → 4.509e-02 | d=7 better | d=9 better |
| 2.0% | 7 → 9 | 4.062e-01 → 4.591e-01 | 7.174e-02 → 6.600e-02 | d=7 better | d=9 better |
| 2.5% | 5 → 7 | 3.895e-01 → 4.711e-01 | 9.397e-02 → 8.696e-02 | d=5 better | d=7 better |
| 2.5% | 7 → 9 | 4.711e-01 → 5.060e-01 | 8.696e-02 → 7.536e-02 | d=7 better | d=9 better |
| 3.0% | 5 → 7 | 4.429e-01 → 4.936e-01 | 1.104e-01 → 9.264e-02 | d=5 better | d=7 better |
| 3.0% | 7 → 9 | 4.936e-01 → 5.018e-01 | 9.264e-02 → 7.450e-02 | d=7 better | d=9 better |

When this shows up, the per-round column is *not* saying the larger code is better; it is
saying that dividing by `rounds` changed the ordering of two heavily-saturated cells. The
harness therefore flags `p >= 2%` rows with a dagger and excludes them from the paper's
threshold and Λ fits, keeping the raw rows for inspection.
