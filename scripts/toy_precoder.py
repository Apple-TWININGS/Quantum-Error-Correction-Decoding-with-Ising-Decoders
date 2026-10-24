"""toy_precoder.py — end-to-end pre-decoder → residual → global-decoder chain.

Why this exists
---------------
The paper's baselines are classical, and the vendor's pre-decoder checkpoints are gated, which
leaves an obvious question from any reviewer: *is the harness actually able to measure the AI side
at all?* This script answers that with a deliberately weak, fully public stand-in: a small MLP
trained from scratch on the same circuit. It is **not** a performance claim and it is **not** a
re-implementation of NVIDIA's 3D CNN — it is the proof that the measurement apparatus closes the
loop: syndrome → learned prediction → residual → MWPM → logical error rate, with an exact
accounting of the correction.

The chain is exact, and here is why
-----------------------------------
A pre-decoder's job is to predict a correction. We parametrise the correction as a **measurement
flip frame** ``P`` (which measurement outcomes differ from the noiseless run). ``stim``'s
measurement-to-detector converter is a *linear* map over GF(2):

    (dets, obs) = m2d.convert(measurements=P, separate_observables=True)

(verified: converting the noiseless record gives zero detectors, and ``convert(a xor b) ==
convert(a) xor convert(b)``). So a predicted frame induces a predicted detector pattern ``d_P`` and
a predicted logical flip ``o_P``. Feeding the residual ``d_true xor d_P`` to MWPM yields ``o_res``,
and the final prediction is ``o_P xor o_res``. This is algebraically identical to decoding the true
error with the decomposition ``E = P + R``; no approximation is involved. When ``P = 0`` the chain
reduces exactly to plain MWPM, so the comparison is apples-to-apples.

The toy predicts only the **ancilla** measurement frame (the stabilizer record), never the final
data-qubit measurements: the logical value is *not* determined by the syndrome, so a network asked
to guess it would inject logical errors rather than remove them. With the data measurements left at
zero, ``o_P = 0`` and the final answer is simply the residual decode — the standard pre-decoder
role of "predict the error up to stabilizer equivalence".

Metrics reported
----------------
* LER of plain MWPM, of the toy pipeline, and of an "oracle" pre-decoder (P = the true measurement
  frame, which must give LER 0 — a unit test of the wiring, not a result);
* residual syndrome density (the mechanism: a good pre-decoder leaves fewer fired detectors);
* pre-decoder forward latency, single-shot and batched, on CPU.

Honest label: ``toy_precoder`` results are *harness validation*, not a claim about AI pre-decoding
quality. If the toy pipeline is worse than MWPM, that is what gets reported.

Usage
-----
    python scripts/toy_precoder.py --distance 5 --train-shots 300000 --epochs 3 --shots 20000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qec_metrics import (  # noqa: E402
    RESULTS,
    environment_fingerprint,
    summarize_counts,
    write_json,
)
from sweep_bench import make_decoder, surface_code_circuit  # noqa: E402

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None


class ToyPreDecoder(nn.Module):
    """Small MLP over the (flattened) detector vector, predicting measurement flips."""

    def __init__(self, num_detectors: int, num_measurements: int, width: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_detectors, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, num_measurements),
        )

    def forward(self, x):
        return self.net(x)


def _sample_measurements(circuit, shots: int, seed: int) -> np.ndarray:
    """Sample raw measurement records (the observable is appended by stim)."""
    sampler = circuit.compile_sampler(seed=seed)
    return sampler.sample(shots)


def _convert(m2d, measurements: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dets, obs = m2d.convert(measurements=measurements, separate_observables=True)
    return np.asarray(dets, dtype=bool), np.asarray(obs, dtype=bool)


def _train(model, X: np.ndarray, Y: np.ndarray, epochs: int, seed: int, batch: int = 4096) -> dict:
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    # Measurement flips are sparse (~p per round), so an unweighted BCE collapses
    # to predicting the base rate and never learns structure. pos_weight balances
    # the two classes; it changes the loss, not the metric.
    positives = float(Y.sum())
    pos_weight = torch.tensor([(Y.size - positives) / max(positives, 1.0)], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    history = []
    for epoch in range(epochs):
        perm = rng.permutation(n)
        total, count, t0 = 0.0, 0, time.time()
        correct_frac = 0.0
        for start in range(0, n, batch):
            idx = perm[start:start + batch]
            xb = torch.from_numpy(X[idx].astype(np.float32))
            yb = torch.from_numpy(Y[idx].astype(np.float32))
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)
            correct_frac += float(((logits > 0).float() == yb).float().mean().item()) * len(idx)
            count += len(idx)
        history.append({"epoch": epoch + 1, "train_loss": total / count,
                        "train_bit_accuracy": correct_frac / count,
                        "seconds": round(time.time() - t0, 2)})
        print(f"[train] epoch {epoch+1}/{epochs} loss={total/count:.4f} "
              f"bitacc={correct_frac/count:.4f} ({time.time()-t0:.1f}s)")
    return {"history": history, "pos_weight": float(pos_weight)}


def _mwpm_decode(matching, dets: np.ndarray) -> np.ndarray:
    preds = np.asarray(matching.decode_batch(dets))
    return preds.reshape(dets.shape[0], -1) != 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--distance", type=int, default=5)
    ap.add_argument("--p", type=float, default=3e-3)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--shots", type=int, default=20000, help="held-out evaluation shots")
    ap.add_argument("--train-shots", type=int, default=300000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if torch is None:
        raise SystemExit("[deps] torch not installed: pip install torch")

    rounds = args.rounds or args.distance
    circuit = surface_code_circuit(args.distance, rounds, args.p, "Z")
    m2d = circuit.compile_m2d_converter()
    matching = make_decoder(circuit, "pymatching")
    num_det = int(circuit.num_detectors)
    num_meas = int(circuit.num_measurements)
    # Ancilla measurements = everything except the final d^2 data-qubit readout.
    num_anc = num_meas - args.distance * args.distance
    if num_anc <= 0:
        raise SystemExit(f"unexpected measurement count {num_meas} for d={args.distance}")
    print(f"[setup] d={args.distance} rounds={rounds} p={args.p} "
          f"detectors={num_det} measurements={num_meas} (ancilla {num_anc})")

    def pad_frame(ancilla_frame: np.ndarray) -> np.ndarray:
        """Lift an ancilla-only prediction to a full measurement frame (data readout = 0)."""
        full = np.zeros((ancilla_frame.shape[0], num_meas), dtype=bool)
        full[:, :num_anc] = ancilla_frame
        return full

    # ---- training data. The noiseless record is all-zero, so the sampled record
    # IS the flip frame P; converting it gives the detector samples for free.
    t0 = time.time()
    m_train = _sample_measurements(circuit, args.train_shots, seed=args.seed + 1)
    d_train, _ = _convert(m2d, m_train)
    y_train = m_train[:, :num_anc].copy()
    del m_train
    print(f"[data] train {d_train.shape} -> {y_train.shape} in {time.time()-t0:.1f}s")

    model = ToyPreDecoder(num_det, num_anc, width=args.width)
    train_info = _train(model, d_train, y_train, args.epochs, args.seed)
    del y_train, d_train

    # ---- held-out evaluation
    m_test = _sample_measurements(circuit, args.shots, seed=args.seed + 2)
    d_test, o_true = _convert(m2d, m_test)
    o_true = o_true.reshape(args.shots, -1)

    # baseline: plain MWPM on the true detectors
    o_base = _mwpm_decode(matching, d_test)
    base = summarize_counts(int(np.any(o_base != o_true, axis=1).sum()),
                            shots=args.shots, n_rounds=rounds)

    # toy pipeline: predicted ancilla frame -> induced detectors -> residual -> MWPM
    t_infer = time.time()
    with torch.no_grad():
        logits = model(torch.from_numpy(d_test.astype(np.float32)))
        p_hat_anc = (torch.sigmoid(logits) > 0.5).numpy()
    p_hat = pad_frame(p_hat_anc)
    d_pred, o_pred = _convert(m2d, p_hat)
    if o_pred.any():
        raise SystemExit("[bug] ancilla-only prediction produced a logical flip; "
                         "the frame lifting is wrong")
    residual = np.logical_xor(d_test, d_pred)
    o_res = _mwpm_decode(matching, residual)
    o_hat = np.logical_xor(o_pred.reshape(args.shots, -1), o_res)
    toy = summarize_counts(int(np.any(o_hat != o_true, axis=1).sum()),
                           shots=args.shots, n_rounds=rounds)

    # oracle "pre-decoder": P = the true frame. Must give zero logical errors;
    # this validates the algebra of the chain, it is not a result.
    d_or, o_or = _convert(m2d, m_test)
    oracle_res = np.logical_xor(d_test, d_or)
    oracle = summarize_counts(int(oracle_res.any(axis=1).sum()),
                             shots=args.shots, n_rounds=rounds)

    density = {
        "original": float(d_test.mean()),
        "residual": float(residual.mean()),
        "oracle_residual": float(oracle_res.mean()),
        "sparsification_factor": float(d_test.mean() / residual.mean()) if residual.mean() > 0 else None,
    }

    # ---- wiring control: a *partial oracle* that knows the true frame on a
    # random fraction q of the shots. q = 1 must give LER 0 and q = 0 must
    # reproduce plain MWPM exactly; in between the curve must be monotone.
    # This is a unit test of the composition, not a performance claim: it shows
    # the harness responds to pre-decoder quality instead of saturating.
    wiring_control = []
    rng = np.random.default_rng(args.seed + 11)
    for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
        keep = rng.random(args.shots) < q
        frame = np.zeros((args.shots, num_meas), dtype=bool)
        frame[keep] = m_test[keep]
        d_q, o_q = _convert(m2d, frame)
        res_q = np.logical_xor(d_test, d_q)
        o_res_q = _mwpm_decode(matching, res_q)
        o_q_hat = np.logical_xor(o_q.reshape(args.shots, -1), o_res_q)
        row = summarize_counts(int(np.any(o_q_hat != o_true, axis=1).sum()),
                               shots=args.shots, n_rounds=rounds)
        row["oracle_fraction"] = q
        row["residual_density"] = float(res_q.mean())
        wiring_control.append(row)

    # ---- prediction-threshold sweep on the *model's* own logits: shows how the
    # pipeline behaves as the predicted flip density changes.
    threshold_sweep = []
    with torch.no_grad():
        probs = torch.sigmoid(logits).numpy()
    for tau in (0.1, 0.25, 0.5, 0.75, 0.9):
        p_tau = pad_frame(probs > tau)
        d_tau, o_tau = _convert(m2d, p_tau)
        res_tau = np.logical_xor(d_test, d_tau)
        o_res_tau = _mwpm_decode(matching, res_tau)
        o_tau_hat = np.logical_xor(o_tau.reshape(args.shots, -1), o_res_tau)
        row = summarize_counts(int(np.any(o_tau_hat != o_true, axis=1).sum()),
                               shots=args.shots, n_rounds=rounds)
        row["threshold"] = tau
        row["predicted_flip_density"] = float(p_tau[:, :num_anc].mean())
        row["residual_density"] = float(res_tau.mean())
        threshold_sweep.append(row)

    # ---- latency: forward pass alone, and the complete pipeline per shot
    n_time = min(1000, args.shots)
    x = torch.from_numpy(d_test[:n_time].astype(np.float32))
    with torch.no_grad():
        model(x[:32])  # warm-up
        t0 = time.perf_counter()
        for i in range(n_time):
            model(x[i:i + 1])
        single_ns = (time.perf_counter() - t0) / n_time * 1e9
        t0 = time.perf_counter()
        model(x)
        batch_ns = (time.perf_counter() - t0) / n_time * 1e9

    payload = {
        "meta": {
            "role": "harness validation with a public stand-in pre-decoder; not a performance claim",
            "distance": args.distance,
            "rounds": rounds,
            "p": args.p,
            "train_shots": args.train_shots,
            "eval_shots": args.shots,
            "epochs": args.epochs,
            "width": args.width,
            "seed": args.seed,
            "num_detectors": num_det,
            "num_measurements": num_meas,
            "parameters": int(sum(p.numel() for p in model.parameters())),
        },
        "training": train_info,
        "plain_mwpm": base,
        "toy_precoder_plus_mwpm": toy,
        "oracle_precoder_unit_test": oracle,
        "syndrome_density": density,
        "wiring_control_partial_oracle": wiring_control,
        "prediction_threshold_sweep": threshold_sweep,
        "precoder_latency_ns": {
            "single_shot_mean": single_ns,
            "batched_per_shot": batch_ns,
            "batch_size": n_time,
            "device": "cpu",
        },
        "inference_wall_s_for_eval": round(time.time() - t_infer, 3),
        "environment": environment_fingerprint(),
    }

    out = Path(args.out) if args.out else RESULTS / f"toy_precoder_d{args.distance}.json"
    write_json(out, payload)

    print(f"\n| pipeline | LER/round | 95% CI |")
    print("|---|---|---|")
    for name, row in (("plain MWPM", base), ("toy pre-decoder + MWPM", toy),
                      ("oracle pre-decoder (unit test, must be 0)", oracle)):
        lo, hi = row["ler_per_round_ci95"]
        print(f"| {name} | {row['ler_per_round']:.4e} | [{lo:.2e}, {hi:.2e}] |")
    print(f"\n[residual] density {density['original']:.4f} -> {density['residual']:.4f} "
          f"({density['sparsification_factor']:.1f}x sparser)")
    print("[wiring control] partial oracle: q -> LER/round")
    for row in wiring_control:
        print(f"  q={row['oracle_fraction']:.2f} residual={row['residual_density']:.4f} "
              f"LER={row['ler_per_round']:.4e}")
    print(f"[latency] toy forward: {single_ns/1000:.2f} us single-shot, "
          f"{batch_ns/1000:.2f} us/shot batched")
    print(f"[save] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
