"""nvidia_oracle.py — NVIDIA's *published* numbers, quoted for comparison only.

Provenance (verbatim from the upstream repository)
--------------------------------------------------
NVIDIA/Ising-Decoding, ``code/qec/color_code/reference_superdense_noise.py``
(lines 40-43):

    # Extracted from the local PGF figure:
    # literature/arXiv-2508.15743v1/paper_plots/superdensesi_vs_chromob.pgf
    # These are X-memory, logical-error-per-round marker values for the
    # superdense Si1000 comparison figure.

So these numbers are:

* **NVIDIA's**, not this repository's measurements;
* **digitised from a figure** (the marker values were read out of the paper's
  PGF vector graphic), not a raw log file, hence they carry the paper's own
  plot precision and are only meaningful to 2-3 significant figures;
* **X memory**, superdense Si1000 noise, logical error **per round**.

They are used in ``scripts/sweep_bench.py --compare-oracle`` to answer one
question: *does this repository's independent reproduction of the Chromobius
baseline land on the published curve?* They must never be reported as a result
of this project.
"""

from __future__ import annotations

# d -> p -> logical error rate per round (X memory, superdense Si1000)
ORACLE_CHROMOBIUS: dict[int, dict[float, float]] = {
    5: {
        1.0e-4: 4.06144e-05,
        5.0e-4: 4.95438e-04,
        1.0e-3: 1.81149e-03,
        2.0e-3: 7.99629e-03,
        3.0e-3: 2.00239e-02,
        4.0e-3: 3.56376e-02,
    },
    7: {
        1.0e-4: 1.01430e-06,
        5.0e-4: 7.49778e-05,
        1.0e-3: 5.73005e-04,
        2.0e-3: 4.91306e-03,
        3.0e-3: 1.60765e-02,
        4.0e-3: 3.56073e-02,
    },
    11: {
        1.0e-4: 9.09089e-09,
        5.0e-4: 2.61828e-06,
        1.0e-3: 7.78991e-05,
        2.0e-3: 2.17557e-03,
        3.0e-3: 1.35672e-02,
        4.0e-3: 4.21925e-02,
    },
}

# The same figure's "this work" series = pre-decoder + Chromobius. Kept only to
# show, in the paper's discussion, how large a gap the AI pre-decoder is claimed
# to close; this repository does NOT reproduce it (the checkpoint is gated).
ORACLE_PREDECODER: dict[int, dict[float, float]] = {
    5: {
        1.0e-4: 9.60009e-07,
        5.0e-4: 7.16870e-05,
        1.0e-3: 5.43991e-04,
        2.0e-3: 3.38561e-03,
        3.0e-3: 1.17826e-02,
        4.0e-3: 2.44104e-02,
    },
    7: {
        1.0e-4: 7.14286e-08,
        5.0e-4: 1.10301e-05,
        1.0e-3: 1.45734e-04,
        2.0e-3: 2.13128e-03,
        3.0e-3: 8.57147e-03,
        4.0e-3: 2.45874e-02,
    },
    11: {
        5.0e-4: 4.68575e-07,
        1.0e-3: 1.45919e-05,
        2.0e-3: 7.11701e-04,
        3.0e-3: 6.11811e-03,
        4.0e-3: 2.42294e-02,
    },
}

ORACLE_SOURCE = (
    "NVIDIA/Ising-Decoding code/qec/color_code/reference_superdense_noise.py "
    "(PGF-extracted from arXiv:2508.15743v1, superdensesi_vs_chromob.pgf)"
)


def lookup(series: str, distance: int, p: float, rel_tol: float = 1e-6) -> float | None:
    """Return the published value for (distance, p), or None if that cell was not plotted."""
    table = {"chromobius": ORACLE_CHROMOBIUS, "predecoder": ORACLE_PREDECODER}[series]
    row = table.get(int(distance))
    if row is None:
        return None
    for key, value in row.items():
        if abs(key - p) <= rel_tol * max(abs(p), 1e-12):
            return value
    return None
