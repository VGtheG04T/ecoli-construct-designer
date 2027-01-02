#!/usr/bin/env python3
"""Train/export the shipped solubility models on the prepared eSOL dataset.

Model selection was done in scripts/experiment_solubility.py by 5-fold
GroupKFold (similarity-cluster) CV on the TRAIN split only; the frozen
test split (n=626) is used once here for final metrics of exactly the
shipped artefacts. See MODEL_CARD.md and
results/solubility_experiments.json for the full candidate table.

Shipped models (ecoli_construct/models/solubility_*.json), v0.5
(round-2 experiments, scripts/experiment_solubility_r2.py):
- baseline: 0.5*RBF-SVR + 0.5*gradient boosting on 138 sequence
  features (103 physicochemical/extended + 35 structure/disorder).
  The gradient-boosting component is distilled from a ProtT5-XL
  (~3B) teacher: pseudo-labelled 20,000 reviewed bacterial
  Swiss-Prot proteins (weight 0.1) plus true train labels.
  Pure-stdlib inference, no torch, no teacher at inference.
- esm: ridge on frozen ESM-2 mean-pooled embedding alone.
- esm+phys (default): blend of RBF-SVR on final-layer ESM embedding
  + 138 sequence features (0.389), RBF-SVR on layer-3 pooled ESM
  embedding + 103 sequence features (0.368), and gradient boosting
  on 103 sequence features (0.243); blend weights optimised on
  train out-of-fold predictions. Needs the optional [solubility]
  extra (torch + fair-esm); CLI falls back to baseline without it.

Run with the ML venv (embeddings are cached under data/cache/; delete
the cache to recompute, ~22 min CPU for 8M):
    .venv-ml/bin/python scripts/train_solubility.py
"""
from __future__ import annotations

import base64
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ecoli_construct.solubility import (  # noqa: E402
    EXTENDED_FEATURE_NAMES, FEATURE_NAMES, STRUCTURE_FEATURE_NAMES,
    _artefact_predict, extended_sequence_features,
    physicochemical_features, structure_sequence_features)

DATA = ROOT / "data" / "processed" / "esol_dataset.csv"
CACHE_DIR = ROOT / "data" / "cache"
RESULTS = ROOT / "results"
MODELS = ROOT / "ecoli_construct" / "models"

# ESM-2 size for the shipped esm / esm+phys models (see MODEL_CARD.md
# for why 8M: 35M/150M trade-off).
ESM_SIZE = "8m"
ESM_MODELS = {
    "8m": ("esm2_t6_8M_UR50D", 6, 320),
    "35m": ("esm2_t12_35M_UR50D", 12, 480),
    "150m": ("esm2_t30_150M_UR50D", 30, 640),
}


def load():
    rows = list(csv.DictReader(open(DATA)))
    y = np.array([float(r["solubility_percent"]) for r in rows])
    train = np.array([r["split"] == "train" for r in rows])
    groups = np.array([int(r["cluster"]) for r in rows])
    return rows, y, train, groups


def esm_embeddings(rows, size: str = ESM_SIZE) -> np.ndarray:
    name, layer, dim = ESM_MODELS[size]
    cache = CACHE_DIR / f"esm2_{size}_embeddings.npz"
    ids = [r["b_number"] for r in rows]
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if list(z["ids"]) == ids:
            print(f"loaded cached {size} embeddings {z['emb'].shape}")
            return z["emb"]
        print("cache id mismatch; recomputing")
    import esm
    import torch
    torch.set_num_threads(2)
    t0 = time.time()
    model, alphabet = getattr(esm.pretrained, name)()
    model.eval()
    converter = alphabet.get_batch_converter()
    seqs = [r["sequence"][:1022] for r in rows]
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    emb = np.zeros((len(seqs), dim), dtype=np.float32)
    partial = CACHE_DIR / f"esm2_{size}_embeddings.partial.npz"
    done_set: set[str] = set()
    if partial.exists():
        z = np.load(partial, allow_pickle=False)
        if list(z["ids"]) == ids:
            emb = z["emb"].copy()
            done_set = set(z["done_ids"].tolist())
            print(f"resuming embeddings: {len(done_set)} cached")
    todo = [i for i in order if ids[i] not in done_set]
    budget = {"8m": 8192, "35m": 4096, "150m": 2048}[size]
    batch: list[int] = []
    batch_tokens = 0
    done = 0

    def flush(batch):
        data = [(str(i), seqs[i]) for i in batch]
        _, _, tokens = converter(data)
        with torch.no_grad():
            reps = model(tokens, repr_layers=[layer])["representations"][layer]
        for k, i in enumerate(batch):
            emb[i] = reps[k, 1:len(seqs[i]) + 1].mean(0).numpy()

    for i in todo:
        if batch and batch_tokens + len(seqs[i]) > budget:
            flush(batch)
            done += len(batch)
            if done % 500 < len(batch):
                print(f"embeddings {len(done_set) + done}/{len(seqs)} "
                      f"({time.time() - t0:.0f}s)", flush=True)
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    partial, ids=np.array(ids), emb=emb,
                    done_ids=np.array(sorted(
                        done_set | {ids[j] for j in todo[:done]})))
            batch, batch_tokens = [], 0
        batch.append(i)
        batch_tokens += len(seqs[i]) + 2
    if batch:
        flush(batch)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, ids=np.array(ids), emb=emb)
    partial.unlink(missing_ok=True)
    print(f"computed embeddings {emb.shape} in {time.time() - t0:.0f}s, "
          f"cached to {cache} ({cache.stat().st_size / 1e6:.1f} MB)")
    return emb


def metrics(y_true, y_pred) -> dict:
    p = np.clip(y_pred, 0, 100)
    ss_res = float(np.sum((y_true - p) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "r2": round(1 - ss_res / ss_tot, 4),
        "mae_percent": round(float(np.mean(np.abs(y_true - p))), 2),
        "spearman": (round(float(spearmanr(y_true, p).statistic), 4)
                     if len(np.unique(p)) > 1 else None),
    }


def cv_oof(make_model, X, y, groups) -> np.ndarray:
    oof = np.zeros(len(y))
    for tr, va in GroupKFold(5).split(X, y, groups):
        m = make_model()
        m.fit(X[tr], y[tr])
        oof[va] = m.predict(X[va])
    return oof


# --- ProtT5 distillation for the gradient-boosting components ---
# Teacher: SVR on UniProt precomputed ProtT5-XL-U50 per-protein
# embeddings + 138 sequence features (train CV MAE 17.22 vs student
# blend 17.63; see MODEL_CARD.md). Pool: 20,000 reviewed bacterial
# Swiss-Prot proteins excluding anything clustering with the frozen
# test set, cached by experiment stage distill3. Pseudo-label
# weight 0.1 selected by train CV. Teacher is refit inside each CV
# fold for honest OOF estimates; final teacher fits all train.
DISTILL_WEIGHT = 0.1


def load_distill(rows, X_phys2s):
    pool_cache = CACHE_DIR / "distill_bigpool.npz"
    t5_cache = CACHE_DIR / "prott5_ecoli_per-protein.h5"
    if not pool_cache.exists() or not t5_cache.exists():
        raise SystemExit(
            "distillation caches missing; download UniProt ProtT5 "
            "embeddings (E. coli proteome + Swiss-Prot) and run: "
            ".venv-ml/bin/python scripts/experiment_solubility_r2.py "
            "--stage distill3 (see MODEL_CARD.md)")
    import h5py
    with h5py.File(t5_cache) as f:
        t5 = np.array([f[r["uniprot"]][:] for r in rows],
                      dtype=np.float64)
    pool = np.load(pool_cache)
    teacher_X = np.hstack([t5, X_phys2s])
    pool_teacher_X = np.hstack([pool["prott5"], pool["seq138"]])
    return teacher_X, pool_teacher_X, pool


def make_teacher():
    return make_pipeline(
        StandardScaler(),
        SVR(kernel="rbf", C=30, gamma=0.0005, epsilon=5.0))


def fit_distilled_hgb(make, X_train, y_train, X_pool, pseudo):
    m = make()
    m.fit(np.vstack([X_train, X_pool]),
          np.concatenate([y_train, pseudo]),
          sample_weight=np.concatenate(
              [np.ones(len(y_train)),
               np.full(len(pseudo), DISTILL_WEIGHT)]))
    return m


def cv_oof_distilled_hgb(make, X, y, groups, teacher_X,
                         pool_teacher_X, X_pool):
    oof = np.zeros(len(y))
    for tr, va in GroupKFold(5).split(X, y, groups):
        teacher = make_teacher().fit(teacher_X[tr], y[tr])
        pseudo = np.clip(teacher.predict(pool_teacher_X), 0, 100)
        m = fit_distilled_hgb(make, X[tr], y[tr], X_pool, pseudo)
        oof[va] = m.predict(X[va])
    return oof


# --- Model factories (hyperparameters from train-CV experiments) ---

def make_hgb_phys2():
    return HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=250, learning_rate=0.06,
        max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0,
        early_stopping=False, random_state=42)


def make_hgb_phys2s():
    return HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=250, learning_rate=0.06,
        max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0,
        early_stopping=False, random_state=42)


def make_svr_phys2s():
    return make_pipeline(StandardScaler(),
                         SVR(kernel="rbf", C=20, gamma=0.006, epsilon=5.0))


def make_svr_esm_phys2s():
    return make_pipeline(StandardScaler(),
                         SVR(kernel="rbf", C=30, gamma=0.0009, epsilon=5.0))


def make_svr_pool_l3():
    return make_pipeline(StandardScaler(),
                         SVR(kernel="rbf", C=30, gamma=0.001, epsilon=5.0))


def make_ridge_esm():
    return make_pipeline(StandardScaler(), Ridge(alpha=100))


# --- Artefact export (JSON, stdlib inference in solubility.py) ---

def _round(xs, nd=6):
    return [round(float(x), nd) for x in xs]


def export_ridge(pipe, feature_set: str, weight: float = 1.0) -> dict:
    scaler = pipe.named_steps["standardscaler"]
    ridge = pipe.named_steps["ridge"]
    return {
        "kind": "ridge", "feature_set": feature_set, "esm_size": ESM_SIZE,
        "weight": weight,
        "feature_mean": _round(scaler.mean_),
        "feature_scale": _round(scaler.scale_),
        "weights": _round(ridge.coef_),
        "intercept": round(float(ridge.intercept_), 6),
    }


def export_svr(pipe, feature_set: str, weight: float = 1.0) -> dict:
    scaler = pipe.named_steps["standardscaler"]
    svr = pipe.named_steps["svr"]
    return {
        "kind": "svr", "feature_set": feature_set, "esm_size": ESM_SIZE,
        "weight": weight, "gamma": float(svr.gamma),
        "feature_mean": _round(scaler.mean_),
        "feature_scale": _round(scaler.scale_),
        # Support vectors live in standardised space (pipeline input),
        # stored float16/base64 to keep the artefact small (verified
        # below to reproduce sklearn predictions to <0.1 points).
        # int8 quantisation was tried and rejected: dual coefficients
        # saturate at C, so predictions rely on large cancellations
        # and quantisation noise shifts them by >0.7 points.
        "support_vectors_b64": base64.b64encode(
            svr.support_vectors_.astype("<f2").tobytes()).decode(),
        "support_vector_shape": list(svr.support_vectors_.shape),
        "dual_coef": _round(svr.dual_coef_[0], 6),
        "intercept": round(float(svr.intercept_[0]), 6),
    }


def export_hgb(model, feature_set: str, weight: float = 1.0) -> dict:
    # Thresholds are exported unrounded: many features are exact
    # fractions (e.g. 3/11) and any rounding flips the comparison
    # for values sitting exactly on the threshold.
    trees = []
    for predictor in model._predictors:
        nodes = predictor[0].nodes
        trees.append([
            [-1, 0.0, 0, 0, round(float(n["value"]), 6)]
            if n["is_leaf"] else
            [int(n["feature_idx"]),
             float(n["num_threshold"]),
             int(n["left"]), int(n["right"]), 0.0]
            for n in nodes
        ])
    return {
        "kind": "hgb", "feature_set": feature_set, "weight": weight,
        "baseline_prediction": round(
            float(model._baseline_prediction.ravel()[0]), 6),
        "trees": trees,
    }


def write_artefact(name: str, artefact: dict) -> None:
    MODELS.mkdir(exist_ok=True)
    if artefact.get("kind") == "ensemble" and len(
            json.dumps(artefact)) > 2_000_000:
        # Split large ensembles: one JSON per component plus a
        # small manifest, so no single file is unwieldy.
        comps = []
        for i, comp in enumerate(artefact["components"], 1):
            fname = f"solubility_{name}_part{i}.json"
            (MODELS / fname).write_text(json.dumps(comp) + "\n")
            print(f"wrote {MODELS / fname} "
                  f"({(MODELS / fname).stat().st_size / 1024:.0f} KB)")
            comps.append({"file": fname,
                          "weight": comp.get("weight", 1.0)})
        artefact = {**artefact, "components": comps}
    path = MODELS / f"solubility_{name}.json"
    path.write_text(json.dumps(artefact) + "\n")
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB)")


def main() -> None:
    rows, y, train, groups = load()
    test = ~train
    print(f"n={len(rows)} train={train.sum()} test={test.sum()}")
    X_phys = np.array([physicochemical_features(r["sequence"]) for r in rows])
    X_ext = np.array([extended_sequence_features(r["sequence"])
                      for r in rows])
    X_struct = np.array([structure_sequence_features(r["sequence"])
                         for r in rows])
    X_phys2 = np.hstack([X_phys, X_ext])
    X_phys2s = np.hstack([X_phys2, X_struct])
    X_esm = esm_embeddings(rows)
    pool_cache = CACHE_DIR / "esm2_8m_pooling.npz"
    if not pool_cache.exists():
        raise SystemExit(
            "layer-3 pooling cache missing; run: .venv-ml/bin/python "
            "scripts/experiment_solubility_r2.py --stage pooling")
    z = np.load(pool_cache)
    assert list(z["ids"]) == [r["b_number"] for r in rows]
    X_esm_l3 = z["L3-mean"]
    X_esm_phys2s = np.hstack([X_esm, X_phys2s])
    X_pool_l3 = np.hstack([X_esm_l3, X_phys2])
    feature_names = (FEATURE_NAMES + EXTENDED_FEATURE_NAMES
                     + STRUCTURE_FEATURE_NAMES)
    assert X_phys2s.shape[1] == len(feature_names)

    # Components: (factory, X). Ensembles are weighted means of the
    # clipped component predictions, matching solubility.py.
    components = {
        "svr_phys2s": (make_svr_phys2s, X_phys2s),
        "hgb_phys2s": (make_hgb_phys2s, X_phys2s),
        "hgb_phys2": (make_hgb_phys2, X_phys2),
        "svr_esm_phys2s": (make_svr_esm_phys2s, X_esm_phys2s),
        "svr_pool_l3": (make_svr_pool_l3, X_pool_l3),
        "ridge_esm": (make_ridge_esm, X_esm),
    }
    teacher_X, pool_teacher_X, pool = load_distill(rows, X_phys2s)
    pool_X = {"hgb_phys2s": pool["seq138"],
              "hgb_phys2": pool["phys2"]}
    fitted, oof, test_pred = {}, {}, {}
    for name, (make, X) in components.items():
        if name in pool_X:
            oof[name] = np.clip(cv_oof_distilled_hgb(
                make, X[train], y[train], groups[train],
                teacher_X[train], pool_teacher_X, pool_X[name]),
                0, 100)
            teacher = make_teacher().fit(teacher_X[train],
                                         y[train])
            pseudo = np.clip(teacher.predict(pool_teacher_X),
                             0, 100)
            fitted[name] = fit_distilled_hgb(
                make, X[train], y[train], pool_X[name], pseudo)
        else:
            oof[name] = np.clip(cv_oof(make, X[train], y[train],
                                       groups[train]), 0, 100)
            fitted[name] = make().fit(X[train], y[train])
        test_pred[name] = np.clip(fitted[name].predict(X[test]), 0, 100)
        print(name, "CV", metrics(y[train], oof[name]),
              "test", metrics(y[test], test_pred[name]))

    shipped = {
        # name -> (weighted component list, description)
        "baseline": ([(0.5, "svr_phys2s"), (0.5, "hgb_phys2s")],
                     "0.5*RBF-SVR + 0.5*gradient boosting on 138 "
                     "sequence features incl. structure/disorder; "
                     "gradient boosting distilled from ProtT5-XL "
                     "teacher pseudo-labels on 20k bacterial "
                     "Swiss-Prot proteins, weight 0.1 (stdlib "
                     "only inference)"),
        "esm": ([(1.0, "ridge_esm")],
                f"ridge on ESM-2 {ESM_SIZE} mean-pooled embedding"),
        "esm+phys": ([(0.389, "svr_esm_phys2s"), (0.368, "svr_pool_l3"),
                      (0.243, "hgb_phys2")],
                     f"blend: 0.389*RBF-SVR on ESM-2 {ESM_SIZE} "
                     "final-layer embedding + 138 sequence features, "
                     "0.368*RBF-SVR on layer-3 pooled embedding + 103 "
                     "sequence features, 0.243*gradient boosting on "
                     "103 sequence features (weights optimised on "
                     "train out-of-fold predictions, round-2 "
                     "experiments)"),
    }
    exporters = {
        "svr_phys2s": lambda m, w: export_svr(m, "phys2s", w),
        "hgb_phys2s": lambda m, w: export_hgb(m, "phys2s", w),
        "hgb_phys2": lambda m, w: export_hgb(m, "phys2", w),
        "svr_esm_phys2s": lambda m, w: export_svr(m, "esm+phys2s", w),
        "svr_pool_l3": lambda m, w: export_svr(m, "esmL3+phys2", w),
        "ridge_esm": lambda m, w: export_ridge(m, "esm", w),
    }

    results: dict[str, dict] = {}
    predictions: dict[str, np.ndarray] = {}
    # Mean predictor reference.
    pred = np.full(test.sum(), y[train].mean())
    results["mean"] = {"test": {**metrics(y[test], pred),
                                "spearman": None}}
    predictions["mean"] = pred

    for name, (parts, desc) in shipped.items():
        cv_pred = sum(w * oof[c] for w, c in parts)
        te_pred = sum(w * test_pred[c] for w, c in parts)
        results[name] = {
            "description": desc,
            "cv": metrics(y[train], cv_pred),
            "test": metrics(y[test], te_pred),
        }
        predictions[name] = te_pred
        print(name, results[name])
        if len(parts) == 1:
            artefact = exporters[parts[0][1]](fitted[parts[0][1]], 1.0)
        else:
            artefact = {
                "kind": "ensemble",
                "components": [exporters[c](fitted[c], w) for w, c in parts],
            }
        artefact.update({
            "model": name,
            "features": feature_names if name != "esm" else
            f"esm2 {ESM_SIZE} mean-pooled embedding",
            "trained_on": "eSOL train split (n=2502)",
        })
        write_artefact(name, artefact)

        # Verify shipped JSON artefact reproduces sklearn predictions
        # through the stdlib inference path (stub embedding per row).
        test_rows = [r for r, t in zip(rows, test) if t]
        test_emb = X_esm[test]
        test_emb_l3 = X_esm_l3[test]
        artefact_pred = np.array([
            _artefact_predict(
                artefact, r["sequence"],
                embedding_fn=lambda _s, layer=None, i=i: list(
                    test_emb_l3[i] if layer == 3 else test_emb[i]))
            for i, r in enumerate(test_rows)])
        max_diff = float(np.max(np.abs(artefact_pred - te_pred)))
        print(f"  artefact vs sklearn max |diff| on test: {max_diff:.4f}")
        assert max_diff < 0.1, (name, max_diff)

    default = "esm+phys"
    (MODELS / "solubility_default.json").write_text(json.dumps({
        "model": default,
        "reason": "lowest train GroupKFold CV MAE among shipped models "
                  f"({results[default]['cv']['mae_percent']} vs baseline "
                  f"{results['baseline']['cv']['mae_percent']}, esm "
                  f"{results['esm']['cv']['mae_percent']}); see "
                  "results/solubility_experiments_r2.json",
    }, indent=2) + "\n")
    print(f"default model: {default}")

    # Calibration bins for the default model.
    pred = predictions[default]
    bins = []
    for lo in range(0, 100, 20):
        m = (pred >= lo) & (pred < lo + 20 if lo < 80 else pred <= 100)
        if m.sum():
            bins.append({"predicted_bin": f"{lo}-{lo + 20}",
                         "n": int(m.sum()),
                         "mean_predicted": round(float(pred[m].mean()), 1),
                         "mean_observed": round(float(y[test][m].mean()), 1)})

    RESULTS.mkdir(exist_ok=True)
    summary = {"test_n": int(test.sum()), "train_n": int(train.sum()),
               "esm_size": ESM_SIZE, "models": results,
               "default_model": default,
               "calibration_bins_default": bins}
    (RESULTS / "solubility_results.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    with open(RESULTS / "solubility_test_predictions.csv", "w",
              newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["b_number", "gene", "observed_percent"]
                   + [f"pred_{k}" for k in predictions])
        test_rows = [r for r, t in zip(rows, test) if t]
        for i, r in enumerate(test_rows):
            w.writerow([r["b_number"], r["gene"], r["solubility_percent"]]
                       + [round(float(predictions[k][i]), 2)
                          for k in predictions])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, key in zip(axes, ["baseline", default]):
        ax.scatter(y[test], predictions[key], s=8, alpha=0.5)
        ax.plot([0, 100], [0, 100], "r--", lw=1)
        ax.set_xlabel("observed soluble % (eSOL)")
        ax.set_ylabel("predicted soluble %")
        m = results[key]["test"]
        ax.set_title(f"{key}\nR2={m['r2']:.3f} MAE={m['mae_percent']:.1f} "
                     f"Spearman={m['spearman']:.3f}")
        ax.set_xlim(-5, 105)
        ax.set_ylim(-5, 105)
    fig.tight_layout()
    fig.savefig(RESULTS / "solubility_scatter.png", dpi=150)
    fig.savefig(RESULTS / "solubility_scatter.svg")
    print(f"wrote {RESULTS}/solubility_results.json, "
          "solubility_test_predictions.csv, solubility_scatter.svg")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
