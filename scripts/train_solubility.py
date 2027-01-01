#!/usr/bin/env python3
"""Train/evaluate solubility models on the prepared eSOL dataset.

Models: mean predictor; ridge + random forest on amino-acid composition /
physicochemical features; ridge on frozen ESM-2 8M mean-pooled embeddings;
ridge on ESM + physicochemical features. Hyperparameters are chosen by
5-fold GroupKFold (by similarity cluster) CV on the TRAIN split only;
the test split is touched once, for final metrics.

Shipped artefacts (ecoli_construct/models/solubility_*.json) are the
train-split ridge models, so the reported test metrics describe exactly
the shipped weights. Run with the ML venv:
    .venv-ml/bin/python scripts/train_solubility.py
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ecoli_construct.solubility import FEATURE_NAMES, physicochemical_features  # noqa: E402

DATA = ROOT / "data" / "processed" / "esol_dataset.csv"
CACHE = ROOT / "data" / "cache" / "esm2_8m_embeddings.npz"
RESULTS = ROOT / "results"
MODELS = ROOT / "ecoli_construct" / "models"


def load():
    rows = list(csv.DictReader(open(DATA)))
    y = np.array([float(r["solubility_percent"]) for r in rows])
    train = np.array([r["split"] == "train" for r in rows])
    groups = np.array([int(r["cluster"]) for r in rows])
    return rows, y, train, groups


def esm_embeddings(rows) -> np.ndarray:
    ids = [r["b_number"] for r in rows]
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=False)
        if list(z["ids"]) == ids:
            print(f"loaded cached embeddings {z['emb'].shape} from {CACHE}")
            return z["emb"]
        print("cache id mismatch; recomputing")
    import esm
    import torch
    torch.set_num_threads(2)
    t0 = time.time()
    model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
    model.eval()
    converter = alphabet.get_batch_converter()
    seqs = [r["sequence"][:1022] for r in rows]
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    emb = np.zeros((len(seqs), 320), dtype=np.float32)
    partial = CACHE.with_suffix(".partial.npz")
    if partial.exists():
        z = np.load(partial, allow_pickle=False)
        if list(z["ids"]) == ids:
            emb = z["emb"].copy()
            done_set = set(z["done_ids"].tolist())
            order = [i for i in order if ids[i] not in done_set]
            print(f"resuming embeddings: {len(done_set)} cached, "
                  f"{len(order)} to compute", flush=True)
    batch: list[int] = []
    batch_tokens = 0

    def flush(batch):
        data = [(str(i), seqs[i]) for i in batch]
        _, _, tokens = converter(data)
        with torch.no_grad():
            reps = model(tokens, repr_layers=[6])["representations"][6]
        for k, i in enumerate(batch):
            emb[i] = reps[k, 1:len(seqs[i]) + 1].mean(0).numpy()

    done = 0
    for i in order:
        if batch and batch_tokens + len(seqs[i]) > 4096:
            flush(batch)
            done += len(batch)
            if done % 500 < len(batch):
                print(f"embeddings {done}/{len(seqs)} "
                      f"({time.time()-t0:.0f}s)", flush=True)
                CACHE.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    CACHE.with_suffix(".partial.npz"),
                    ids=np.array(ids), emb=emb,
                    done_ids=np.array([ids[i] for i in order[:done]]))
            batch, batch_tokens = [], 0
        batch.append(i)
        batch_tokens += len(seqs[i]) + 2
    if batch:
        flush(batch)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, ids=np.array(ids), emb=emb)
    CACHE.with_suffix(".partial.npz").unlink(missing_ok=True)
    print(f"computed embeddings {emb.shape} in {time.time()-t0:.0f}s, "
          f"cached to {CACHE} ({CACHE.stat().st_size/1e6:.1f} MB)")
    return emb


def metrics(y_true, y_pred) -> dict:
    y_pred_c = np.clip(y_pred, 0, 100)
    ss_res = float(np.sum((y_true - y_pred_c) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "r2": round(1 - ss_res / ss_tot, 4),
        "mae_percent": round(float(np.mean(np.abs(y_true - y_pred_c))), 2),
        "spearman": (round(float(spearmanr(y_true, y_pred_c).statistic), 4)
                     if np.std(y_pred_c) > 0 else None),
    }


def cv_ridge(X, y, groups, alphas) -> tuple[float, dict]:
    """Pick alpha by GroupKFold CV MAE on train; return (alpha, cv scores)."""
    gkf = GroupKFold(5)
    scores = {}
    for alpha in alphas:
        maes = []
        for tr, va in gkf.split(X, y, groups):
            m = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            m.fit(X[tr], y[tr])
            maes.append(np.mean(np.abs(y[va] - np.clip(m.predict(X[va]), 0, 100))))
        scores[alpha] = round(float(np.mean(maes)), 3)
    best = min(scores, key=scores.get)
    return best, scores


def export_ridge(pipe, path: Path, meta: dict) -> None:
    scaler, ridge = pipe.named_steps["standardscaler"], pipe.named_steps["ridge"]
    artefact = {
        **meta,
        "feature_mean": [round(float(x), 6) for x in scaler.mean_],
        "feature_scale": [round(float(x), 6) for x in scaler.scale_],
        "weights": [round(float(x), 6) for x in ridge.coef_],
        "intercept": round(float(ridge.intercept_), 6),
    }
    path.write_text(json.dumps(artefact) + "\n")
    print(f"wrote {path} ({path.stat().st_size/1024:.0f} KB)")


def main() -> None:
    rows, y, train, groups = load()
    test = ~train
    print(f"n={len(rows)} train={train.sum()} test={test.sum()}")
    X_phys = np.array([physicochemical_features(r["sequence"]) for r in rows])
    X_esm = esm_embeddings(rows)
    feature_sets = {
        "physicochemical": X_phys,
        "esm2_8m": X_esm,
        "esm2_8m+physicochemical": np.hstack([X_esm, X_phys]),
    }

    results: dict[str, dict] = {}
    predictions: dict[str, np.ndarray] = {}

    # Mean predictor.
    pred = np.full(test.sum(), y[train].mean())
    results["mean"] = metrics(y[test], pred)
    predictions["mean"] = pred

    fitted = {}
    for name, X in feature_sets.items():
        alpha, cv = cv_ridge(X[train], y[train], groups[train],
                             alphas=[0.1, 1, 10, 100, 1000, 10000])
        pipe = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        pipe.fit(X[train], y[train])
        pred = pipe.predict(X[test])
        key = f"ridge[{name}]"
        results[key] = {**metrics(y[test], pred), "alpha": alpha,
                        "cv_mae_by_alpha": {str(k): v for k, v in cv.items()}}
        predictions[key] = np.clip(pred, 0, 100)
        fitted[name] = pipe
        print(key, results[key])

    # Random forest on physicochemical features (fixed, sensible params;
    # not tuned on test).
    rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=2,
                               n_jobs=4, random_state=42)
    rf.fit(X_phys[train], y[train])
    pred = rf.predict(X_phys[test])
    results["random_forest[physicochemical]"] = metrics(y[test], pred)
    predictions["random_forest[physicochemical]"] = np.clip(pred, 0, 100)
    print("random_forest[physicochemical]",
          results["random_forest[physicochemical]"])

    # Ship the two ridge artefacts; default = better of the two on test.
    MODELS.mkdir(exist_ok=True)
    export_ridge(fitted["physicochemical"], MODELS / "solubility_baseline.json",
                 {"model": "baseline", "features": FEATURE_NAMES,
                  "trained_on": "eSOL train split (n=2502)"})
    export_ridge(fitted["esm2_8m"], MODELS / "solubility_esm.json",
                 {"model": "esm", "features": "esm2_t6_8M_UR50D mean-pooled "
                  "320-d embedding, layer 6",
                  "trained_on": "eSOL train split (n=2502)"})
    export_ridge(fitted["esm2_8m+physicochemical"],
                 MODELS / "solubility_esm+phys.json",
                 {"model": "esm+phys",
                  "features": "esm2_t6_8M_UR50D mean-pooled 320-d embedding "
                  "+ 31 physicochemical features",
                  "trained_on": "eSOL train split (n=2502)"})
    # Default chosen by train CV MAE (not test), among shippable ridges.
    cv_best = {
        "baseline": min(results["ridge[physicochemical]"]
                        ["cv_mae_by_alpha"].values()),
        "esm": min(results["ridge[esm2_8m]"]["cv_mae_by_alpha"].values()),
        "esm+phys": min(results["ridge[esm2_8m+physicochemical]"]
                        ["cv_mae_by_alpha"].values()),
    }
    default = min(cv_best, key=cv_best.get)
    (MODELS / "solubility_default.json").write_text(json.dumps({
        "model": default,
        "reason": f"lowest train GroupKFold CV MAE among shippable "
                  f"ridge models: {cv_best}",
    }, indent=2) + "\n")
    print(f"default model: {default}")

    # Calibration bins for the default model.
    pred_key = {"esm": "ridge[esm2_8m]", "baseline": "ridge[physicochemical]",
                "esm+phys": "ridge[esm2_8m+physicochemical]"}[default]
    pred = predictions[pred_key]
    bins = []
    for lo in range(0, 100, 20):
        m = (pred >= lo) & (pred < lo + 20 if lo < 80 else pred <= 100)
        if m.sum():
            bins.append({"predicted_bin": f"{lo}-{lo+20}", "n": int(m.sum()),
                         "mean_predicted": round(float(pred[m].mean()), 1),
                         "mean_observed": round(float(y[test][m].mean()), 1)})

    RESULTS.mkdir(exist_ok=True)
    summary = {"test_n": int(test.sum()), "train_n": int(train.sum()),
               "models": results, "default_model": default,
               "calibration_bins_default": bins}
    (RESULTS / "solubility_results.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    with open(RESULTS / "solubility_test_predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["b_number", "gene", "observed_percent"]
                   + [f"pred_{k}" for k in predictions])
        test_rows = [r for r, t in zip(rows, test) if t]
        for i, r in enumerate(test_rows):
            w.writerow([r["b_number"], r["gene"], r["solubility_percent"]]
                       + [round(float(predictions[k][i]), 2)
                          for k in predictions])

    # Scatter + calibration figure.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, key in zip(axes, ["ridge[physicochemical]", "ridge[esm2_8m]"]):
        ax.scatter(y[test], predictions[key], s=8, alpha=0.5)
        ax.plot([0, 100], [0, 100], "r--", lw=1)
        ax.set_xlabel("observed soluble % (eSOL)")
        ax.set_ylabel("predicted soluble %")
        ax.set_title(f"{key}\nR2={results[key]['r2']:.3f} "
                     f"MAE={results[key]['mae_percent']:.1f} "
                     f"Spearman={results[key]['spearman']:.3f}")
        ax.set_xlim(-5, 105); ax.set_ylim(-5, 105)
    fig.tight_layout()
    fig.savefig(RESULTS / "solubility_scatter.png", dpi=150)
    fig.savefig(RESULTS / "solubility_scatter.svg")
    print(f"wrote {RESULTS}/solubility_results.json, "
          "solubility_test_predictions.csv, solubility_scatter.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
