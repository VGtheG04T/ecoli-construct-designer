"""Simulate reference-protein adjustment on eSOL (v0.6 feature).

Question: if a user gives reference protein(s) with known measured
solubility, does adjusting the target prediction by the model's
error on the reference(s) improve accuracy?

Design (no leakage, frozen split respected):
- Predictions are the shipped v0.5 models' cached out-of-fold (OOF)
  predictions on train and test predictions, from
  data/cache/experiment_preds_r2.npz (regenerable, gitignored).
  Using OOF for train references matters: the shipped model was
  trained on train, so in-sample reference errors would be
  artificially small.
- Shrinkage lambda is examined on train-OOF simulation only; the
  frozen test set (targets) with train references is reported once
  at the shipped lambda = min(0.3, n/(n+6)).
- Scenarios: 1/3/5 random references, 1/3/5 most-similar references
  (3-mer cosine; same-cluster references excluded for train targets).
- A synthetic "lab shift" scenario (user's assay reads a constant
  +/- points vs eSOL for both references and target) is included as
  an illustration of the intended use, NOT as validation: no public
  data can validate cross-lab calibration.

Requires the [solubility] extra (numpy) and the cached predictions.
Writes results/reference_simulation.json.
"""
from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    "default": "distill3-default-hgb w=0.1",
    "baseline": "distill3-baseline-hgb-only w=0.1",
}
LAMBDAS = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0]


def metrics(y, p):
    p = np.clip(p, 0, 100)
    return {
        "mae": round(float(np.mean(np.abs(y - p))), 2),
        "r2": round(float(1 - ((y - p) ** 2).sum()
                          / ((y - y.mean()) ** 2).sum()), 3),
    }


def shipped_lambda(n):
    return min(0.3, n / (n + 6.0))


def kmer_matrix(seqs, k=3):
    idx = {"".join(p): i for i, p in enumerate(
        itertools.product("ACDEFGHIKLMNPQRSTVWY", repeat=k))}
    m = np.zeros((len(seqs), len(idx)), dtype=np.float32)
    for i, s in enumerate(seqs):
        for j in range(len(s) - k + 1):
            km = s[j:j + k]
            if km in idx:
                m[i, idx[km]] += 1
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.maximum(norms, 1e-9)


def scenario_offsets(kind, n_ref, sim, ref_offset, n_targets,
                     exclude_self=False, seeds=20):
    """Yield median-offset arrays (one per seed for random refs)."""
    if kind == "nearest":
        refs = np.argsort(-sim, axis=1)[:, :n_ref]
        yield np.median(ref_offset[refs], axis=1)
    else:
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            refs = rng.integers(0, len(ref_offset),
                                size=(n_targets, n_ref))
            if exclude_self:
                refs = np.where(
                    refs == np.arange(n_targets)[:, None],
                    (refs + 1) % len(ref_offset), refs)
            yield np.median(ref_offset[refs], axis=1)


def main():
    rows = list(csv.DictReader(
        open(ROOT / "data/processed/esol_dataset.csv")))
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    y_tr = np.array([float(r["solubility_percent"]) for r in train])
    y_te = np.array([float(r["solubility_percent"]) for r in test])
    cache = np.load(ROOT / "data/cache/experiment_preds_r2.npz")

    k_tr = kmer_matrix([r["sequence"] for r in train])
    k_te = kmer_matrix([r["sequence"] for r in test])
    sim_tr = k_tr @ k_tr.T
    clusters = np.array([int(r["cluster"]) for r in train])
    sim_tr = np.where(clusters[:, None] == clusters[None, :],
                      -1.0, sim_tr)  # no same-cluster references
    sim_te = k_te @ k_tr.T

    out = {
        "description": "Reference-adjustment simulation on eSOL; "
                       "shrinkage examined on train OOF, frozen test "
                       "reported once at shipped lambda. Synthetic "
                       "lab-shift rows are illustration, not "
                       "validation.",
        "shipped_lambda": "min(0.3, n_refs/(n_refs+6))",
        "models": {},
    }
    for model_name, key in MODELS.items():
        p_tr = np.clip(cache[key + "|oof"], 0, 100)
        p_te = np.clip(cache[key + "|test"], 0, 100)
        ref_offset = y_tr - p_tr
        entry = {
            "raw_train_oof": metrics(y_tr, p_tr),
            "raw_test": metrics(y_te, p_te),
            "train_oof_lambda_scan": {},
            "test_at_shipped_lambda": {},
            "synthetic_lab_shift_test": {},
        }
        for kind in ("random", "nearest"):
            for n_ref in (1, 3, 5):
                name = f"{kind}{n_ref}"
                offsets = list(scenario_offsets(
                    kind, n_ref, sim_tr, ref_offset, len(y_tr),
                    exclude_self=True))
                entry["train_oof_lambda_scan"][name] = {
                    str(lam): round(float(np.mean([
                        metrics(y_tr, p_tr + lam * off)["mae"]
                        for off in offsets])), 2)
                    for lam in LAMBDAS}
                lam = shipped_lambda(n_ref)
                test_offsets = list(scenario_offsets(
                    kind, n_ref, sim_te, ref_offset, len(y_te)))
                maes = [metrics(y_te, p_te + lam * off)["mae"]
                        for off in test_offsets]
                r2s = [metrics(y_te, p_te + lam * off)["r2"]
                       for off in test_offsets]
                entry["test_at_shipped_lambda"][name] = {
                    "lambda": round(lam, 3),
                    "mae": round(float(np.mean(maes)), 2),
                    "r2": round(float(np.mean(r2s)), 3),
                }
        # Synthetic lab shift (illustration only): user's assay reads
        # a constant shift vs eSOL; references and target both shift.
        for shift in (20.0, -15.0):
            y_lab = np.clip(y_te + shift, 0, 100)
            ref_offset_lab = np.clip(y_tr + shift, 0, 100) - p_tr
            row = {"raw": metrics(y_lab, p_te)}
            for n_ref in (1, 3, 5):
                lam = shipped_lambda(n_ref)
                maes = [metrics(y_lab, p_te + lam * off)["mae"]
                        for off in scenario_offsets(
                            "random", n_ref, sim_te, ref_offset_lab,
                            len(y_te))]
                row[f"random{n_ref}_adjusted_mae"] = round(
                    float(np.mean(maes)), 2)
            entry["synthetic_lab_shift_test"][f"shift{shift:+.0f}"] = row
        out["models"][model_name] = entry
        print(model_name, "raw test", entry["raw_test"],
              "test@shipped", entry["test_at_shipped_lambda"])
    dest = ROOT / "results/reference_simulation.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", dest)


if __name__ == "__main__":
    main()
