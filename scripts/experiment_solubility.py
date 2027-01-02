#!/usr/bin/env python3
"""Improvement experiments for the solubility predictor.

Same frozen eSOL split as scripts/train_solubility.py (train 2,502 /
test 626, similarity-cluster aware). Every candidate is selected/tuned
by 5-fold GroupKFold CV on the TRAIN split only; the test split is
evaluated once per candidate for reporting. Nothing here ships a
model: scripts/train_solubility.py trains/exports the chosen model.

Usage (ML venv):
    .venv-ml/bin/python scripts/experiment_solubility.py
    .venv-ml/bin/python scripts/experiment_solubility.py --embed-35m
    .venv-ml/bin/python scripts/experiment_solubility.py --embed-150m

Writes results/solubility_experiments.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor,
                              HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ecoli_construct.solubility import (  # noqa: E402
    AA_ORDER, extended_sequence_features, physicochemical_features)

DATA = ROOT / "data" / "processed" / "esol_dataset.csv"
CACHE_DIR = ROOT / "data" / "cache"
RESULTS = ROOT / "results" / "solubility_experiments.json"

ESM_MODELS = {
    "8m": ("esm2_t6_8M_UR50D", 6, 320),
    "35m": ("esm2_t12_35M_UR50D", 12, 480),
    "150m": ("esm2_t30_150M_UR50D", 30, 640),
}


def load():
    rows = list(csv.DictReader(open(DATA)))
    y = np.array([float(r["solubility_percent"]) for r in rows])
    y_raw = np.array([float(r["solubility_raw_percent"]) for r in rows])
    train = np.array([r["split"] == "train" for r in rows])
    groups = np.array([int(r["cluster"]) for r in rows])
    return rows, y, y_raw, train, groups


def full_dipeptide(seq: str) -> list[float]:
    idx = {a: i for i, a in enumerate(AA_ORDER)}
    out = [0.0] * 400
    for a, b in zip(seq, seq[1:]):
        out[idx[a] * 20 + idx[b]] += 1.0
    return [v / max(len(seq) - 1, 1) for v in out]


def embeddings(rows, size: str, compute: bool) -> np.ndarray | None:
    name, layer, dim = ESM_MODELS[size]
    cache = CACHE_DIR / f"esm2_{size}_embeddings.npz"
    ids = [r["b_number"] for r in rows]
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if list(z["ids"]) == ids:
            print(f"loaded cached {size} embeddings {z['emb'].shape}")
            return z["emb"]
    if not compute:
        print(f"no cached {size} embeddings (pass --embed-{size} to compute)")
        return None
    import esm
    import torch
    torch.set_num_threads(2)
    t0 = time.time()
    model, alphabet = getattr(esm.pretrained, name)()
    model.eval()
    print(f"loaded {name} in {time.time()-t0:.0f}s", flush=True)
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
            print(f"resuming {size}: {len(done_set)} cached", flush=True)
    todo = [i for i in order if ids[i] not in done_set]
    # Token budget per batch: smaller for bigger models (memory).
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
                elapsed = time.time() - t0
                print(f"{size} embeddings {len(done_set)+done}/{len(seqs)} "
                      f"({elapsed:.0f}s)", flush=True)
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
    print(f"computed {size} embeddings {emb.shape} in "
          f"{time.time()-t0:.0f}s, cached {cache.stat().st_size/1e6:.1f} MB")
    return emb


def metrics(y_true, y_pred) -> dict:
    p = np.clip(y_pred, 0, 100)
    ss_res = float(np.sum((y_true - p) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "r2": round(1 - ss_res / ss_tot, 4),
        "mae": round(float(np.mean(np.abs(y_true - p))), 2),
        "spearman": (round(float(spearmanr(y_true, p).statistic), 4)
                     if np.std(p) > 0 else None),
    }


def cv_oof(make_model, X, y, groups) -> np.ndarray:
    """Out-of-fold predictions on train (GroupKFold by cluster)."""
    oof = np.zeros(len(y))
    for tr, va in GroupKFold(5).split(X, y, groups):
        m = make_model()
        m.fit(X[tr], y[tr])
        oof[va] = m.predict(X[va])
    return oof


def evaluate(name, make_model, X, y, train, groups, y_fit=None,
             results=None, oof_store=None, test_store=None):
    """CV-select nothing here: caller passes one configured model.

    y_fit: training labels if different from y (e.g. unclipped raw).
    CV is always scored against clipped y; test scored once.
    """
    ytr = y[train] if y_fit is None else y_fit[train]
    cache_path = CACHE_DIR / "experiment_preds.npz"
    cache = {}
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=False)
        cache = {k: z[k] for k in z.files}
    oof_key, test_key = name + "|oof", name + "|test"
    if oof_key in cache and test_key in cache:
        oof, test_pred = cache[oof_key], cache[test_key]
        cv = metrics(y[train], oof)
        test = metrics(y[~train], test_pred)
        print(f"{name:55s} CV MAE {cv['mae']:6.2f} R2 {cv['r2']:.3f} | "
              f"test MAE {test['mae']:6.2f} R2 {test['r2']:.3f} "
              f"rho {test['spearman']} (cached)", flush=True)
        if results is not None:
            results[name] = {"cv": cv, "test": test}
        if oof_store is not None:
            oof_store[name] = np.clip(oof, 0, 100)
        if test_store is not None:
            test_store[name] = np.clip(test_pred, 0, 100)
        return cv, test
    oof = cv_oof(make_model, X[train], ytr, groups[train])
    cv = metrics(y[train], oof)
    model = make_model()
    model.fit(X[train], ytr)
    test_pred = model.predict(X[~train])
    cache[oof_key], cache[test_key] = oof, test_pred
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **cache)
    test = metrics(y[~train], test_pred)
    print(f"{name:55s} CV MAE {cv['mae']:6.2f} R2 {cv['r2']:.3f} | "
          f"test MAE {test['mae']:6.2f} R2 {test['r2']:.3f} "
          f"rho {test['spearman']}", flush=True)
    if results is not None:
        results[name] = {"cv": cv, "test": test}
    if oof_store is not None:
        oof_store[name] = np.clip(oof, 0, 100)
    if test_store is not None:
        test_store[name] = np.clip(test_pred, 0, 100)
    return cv, test


def ridge(alpha):
    return lambda: make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed-35m", action="store_true")
    ap.add_argument("--embed-150m", action="store_true")
    ap.add_argument("--only-embed", action="store_true",
                    help="compute embeddings and exit")
    args = ap.parse_args()

    rows, y, y_raw, train, groups = load()
    print(f"n={len(rows)} train={train.sum()} test={(~train).sum()} "
          f"raw>100: {(y_raw > 100).sum()}")

    emb = {}
    for size, flag in [("8m", True), ("35m", args.embed_35m),
                       ("150m", args.embed_150m)]:
        emb[size] = embeddings(rows, size, compute=flag)
    if args.only_embed:
        return

    X_phys = np.array([physicochemical_features(r["sequence"]) for r in rows])
    X_ext = np.array([extended_sequence_features(r["sequence"])
                      for r in rows])
    X_dipep = np.array([full_dipeptide(r["sequence"]) for r in rows])
    X_phys2 = np.hstack([X_phys, X_ext])               # richer baseline
    X_phys3 = np.hstack([X_phys, X_ext, X_dipep])      # + full dipeptides
    print("feature shapes", X_phys.shape, X_phys2.shape, X_phys3.shape)

    results: dict = {}
    oof_store: dict = {}
    test_store: dict = {}

    def ev(name, make, X, **kw):
        return evaluate(name, make, X, y, train, groups,
                        results=results, oof_store=oof_store,
                        test_store=test_store, **kw)

    # --- Reference: current shipped models (reproduce) ---
    ev("ridge[phys] alpha=0.1 (current baseline)", ridge(0.1), X_phys)
    if emb["8m"] is not None:
        X8 = np.hstack([emb["8m"], X_phys])
        ev("ridge[esm8m+phys] alpha=100 (current default)", ridge(100), X8)
    else:
        X8 = None

    # --- 1. Richer sequence features (stdlib-computable) ---
    for alpha in (0.3, 1, 3, 10, 100):
        ev(f"ridge[phys2] alpha={alpha}", ridge(alpha), X_phys2)
    for alpha in (10, 100, 1000):
        ev(f"ridge[phys3+dipep400] alpha={alpha}", ridge(alpha), X_phys3)
    if X8 is not None:
        for alpha in (300, 1000):
            ev(f"ridge[esm8m+phys] alpha={alpha}", ridge(alpha), X8)
        X8b = np.hstack([emb["8m"], X_phys2])
        for alpha in (100, 300, 1000, 3000):
            ev(f"ridge[esm8m+phys2] alpha={alpha}", ridge(alpha), X8b)

    # --- 2. Non-linear heads on existing features ---
    def hgb(**kw):
        base = dict(max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                    min_samples_leaf=20, l2_regularization=1.0,
                    early_stopping=False, random_state=42)
        base.update(kw)
        return lambda: HistGradientBoostingRegressor(**base)

    ev("hgb[phys]", hgb(), X_phys)
    ev("hgb[phys2]", hgb(), X_phys2)
    ev("hgb[phys2] lr0.03 iter500", hgb(learning_rate=0.03, max_iter=500),
       X_phys2)
    ev("hgb[phys2] leaf15", hgb(max_leaf_nodes=15), X_phys2)
    ev("hgb[phys2] minleaf10", hgb(min_samples_leaf=10), X_phys2)
    ev("hgb[phys2] minleaf40 l2=10",
       hgb(min_samples_leaf=40, l2_regularization=10.0), X_phys2)

    def gbm(depth):
        return lambda: GradientBoostingRegressor(
            n_estimators=500, learning_rate=0.05, max_depth=depth,
            min_samples_leaf=10, subsample=0.8, random_state=42)

    ev("gbm[phys2] depth2", gbm(2), X_phys2)

    def rf(**kw):
        base = dict(n_estimators=400, min_samples_leaf=2, n_jobs=4,
                    random_state=42)
        base.update(kw)
        return lambda: RandomForestRegressor(**base)

    ev("rf[phys2]", rf(), X_phys2)

    def et(**kw):
        base = dict(n_estimators=400, min_samples_leaf=2, n_jobs=4,
                    random_state=42)
        base.update(kw)
        return lambda: ExtraTreesRegressor(**base)

    ev("extratrees[phys2]", et(), X_phys2)

    def krr(alpha, gamma):
        return lambda: make_pipeline(
            StandardScaler(),
            KernelRidge(kernel="rbf", alpha=alpha, gamma=gamma))

    ev("krr-rbf[phys2] a=1 g=0.01", krr(1.0, 0.01), X_phys2)
    if X8 is not None:
        ev("krr-rbf[esm8m+phys] a=1 g=0.001", krr(1.0, 0.001), X8)
        ev("krr-rbf[esm8m+phys] a=0.3 g=0.003", krr(0.3, 0.003), X8)

    def svr(C, gamma, eps=5.0):
        return lambda: make_pipeline(
            StandardScaler(), SVR(kernel="rbf", C=C, gamma=gamma,
                                  epsilon=eps))

    ev("svr[phys2] C=30 g=0.01 eps5", svr(30, 0.01), X_phys2)
    if X8 is not None:
        ev("svr[esm8m+phys] C=30 g=0.001 eps5", svr(30, 0.001), X8)
        ev("svr[esm8m+phys] C=10 g=0.001 eps5", svr(10, 0.001), X8)
        ev("svr[esm8m+phys] C=100 g=0.001 eps5", svr(100, 0.001), X8)
        ev("svr[esm8m+phys] C=30 g=0.0005 eps5", svr(30, 0.0005), X8)
        ev("svr[esm8m+phys] C=30 g=0.002 eps5", svr(30, 0.002), X8)
        ev("svr[esm8m+phys2] C=30 g=0.001 eps5", svr(30, 0.001),
           np.hstack([emb["8m"], X_phys2]))
    ev("svr[phys2] C=10 g=0.01 eps5", svr(10, 0.01), X_phys2)
    ev("svr[phys2] C=100 g=0.01 eps5", svr(100, 0.01), X_phys2)
    if X8 is not None:
        X8b2 = np.hstack([emb["8m"], X_phys2])
        ev("svr[esm8m+phys2] C=20 g=0.001 eps5", svr(20, 0.001), X8b2)
        ev("svr[esm8m+phys2] C=50 g=0.001 eps5", svr(50, 0.001), X8b2)
        ev("svr[esm8m+phys2] C=30 g=0.0007 eps5", svr(30, 0.0007), X8b2)
        ev("svr[esm8m+phys2] C=30 g=0.0015 eps5", svr(30, 0.0015), X8b2)
        ev("svr[esm8m+phys2] C=30 g=0.001 eps2", svr(30, 0.001, 2.0), X8b2)
        ev("svr[esm8m+phys2] C=30 g=0.001 eps8", svr(30, 0.001, 8.0), X8b2)
    ev("svr[phys2] C=20 g=0.007 eps5", svr(20, 0.007), X_phys2)
    ev("svr[phys2] C=15 g=0.01 eps5", svr(15, 0.01), X_phys2)

    def mlp(hidden, alpha):
        return lambda: make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha,
                         max_iter=1000, early_stopping=False,
                         random_state=42))

    ev("mlp[phys2] (64,) a=1", mlp((64,), 1.0), X_phys2)
    ev("mlp[phys2] (128,32) a=1", mlp((128, 32), 1.0), X_phys2)
    if X8 is not None:
        ev("mlp[esm8m+phys] (64,) a=1", mlp((64,), 1.0), X8)

    # --- 3. Target handling: unclipped labels / robust loss ---
    ev("ridge[phys2] alpha=10 train-raw-unclipped", ridge(10), X_phys2,
       y_fit=y_raw)
    if X8 is not None:
        ev("ridge[esm8m+phys] alpha=100 train-raw-unclipped", ridge(100),
           X8, y_fit=y_raw)
        ev("hgb[phys2] train-raw-unclipped", hgb(), X_phys2, y_fit=y_raw)

    def huber(alpha):
        return lambda: make_pipeline(
            StandardScaler(),
            HuberRegressor(alpha=alpha, epsilon=1.35, max_iter=2000))

    ev("huber[phys2] alpha=0.1", huber(0.1), X_phys2)
    ev("hgb[phys2] loss=absolute_error",
       hgb(loss="absolute_error"), X_phys2)

    # --- 4. Larger ESM-2 embeddings (if computed/cached) ---
    for size in ("35m", "150m"):
        if emb[size] is None:
            continue
        Xe = np.hstack([emb[size], X_phys])
        Xe2 = np.hstack([emb[size], X_phys2])
        ev(f"ridge[esm{size}] alpha=100", ridge(100), emb[size])
        for alpha in (10, 100, 1000):
            ev(f"ridge[esm{size}+phys] alpha={alpha}", ridge(alpha), Xe)
        ev(f"ridge[esm{size}+phys2] alpha=100", ridge(100), Xe2)
        ev(f"svr[esm{size}+phys2] C=30 g=0.001 eps5", svr(30, 0.001), Xe2)
        ev(f"svr[esm{size}+phys2] C=30 g=0.0007 eps5", svr(30, 0.0007), Xe2)
        ev(f"svr[esm{size}+phys] C=30 g=0.001 eps5", svr(30, 0.001), Xe)

    # --- 5. Simple ensembles (equal-weight mean of OOF/test preds) ---
    ranked = sorted(results, key=lambda k: results[k]["cv"]["mae"])
    print("\nTop by CV MAE:", ranked[:8])
    for k in (2, 3, 5):
        members = ranked[:k]
        name = f"ensemble-mean-top{k}[{'; '.join(members)}]"
        oof = np.mean([oof_store[m] for m in members], axis=0)
        test_pred = np.mean([test_store[m] for m in members], axis=0)
        cv, test = metrics(y[train], oof), metrics(y[~train], test_pred)
        print(f"{name}\n  CV MAE {cv['mae']} R2 {cv['r2']} | "
              f"test MAE {test['mae']} R2 {test['r2']} rho {test['spearman']}")
        results[name] = {"cv": cv, "test": test, "members": members}
        oof_store[name] = oof
        test_store[name] = test_pred

    diverse = [
        ["svr[esm8m+phys2] C=30 g=0.001 eps5",
         "hgb[phys2] loss=absolute_error"],
        ["svr[esm8m+phys2] C=30 g=0.001 eps5",
         "ridge[esm8m+phys2] alpha=300"],
        ["svr[esm8m+phys2] C=30 g=0.001 eps5",
         "svr[phys2] C=10 g=0.01 eps5",
         "hgb[phys2] loss=absolute_error"],
        ["svr[esm8m+phys2] C=30 g=0.001 eps5",
         "ridge[esm8m+phys2] alpha=300",
         "hgb[phys2] loss=absolute_error"],
    ]
    for members in diverse:
        if not all(m in oof_store for m in members):
            continue
        name = f"ensemble-diverse[{'; '.join(members)}]"
        oof = np.mean([oof_store[m] for m in members], axis=0)
        test_pred = np.mean([test_store[m] for m in members], axis=0)
        cv, test = metrics(y[train], oof), metrics(y[~train], test_pred)
        print(f"{name}\n  CV MAE {cv['mae']} R2 {cv['r2']} | "
              f"test MAE {test['mae']} R2 {test['r2']} rho {test['spearman']}")
        results[name] = {"cv": cv, "test": test, "members": members}

    weighted = [
        ([0.6, 0.4],
         ["svr[esm8m+phys2] C=30 g=0.001 eps5",
          "hgb[phys2] loss=absolute_error"]),
        ([0.5, 0.25, 0.25],
         ["svr[esm8m+phys2] C=30 g=0.001 eps5",
          "svr[phys2] C=20 g=0.007 eps5",
          "hgb[phys2] loss=absolute_error"]),
        ([0.5, 0.5],
         ["svr[phys2] C=20 g=0.007 eps5",
          "hgb[phys2] loss=absolute_error"]),
    ]
    for size in ("35m", "150m"):
        if emb[size] is not None:
            weighted.append(
                ([0.6, 0.4],
                 [f"svr[esm{size}+phys2] C=30 g=0.001 eps5",
                  "hgb[phys2] loss=absolute_error"]))
    for weights, members in weighted:
        if not all(m in oof_store for m in members):
            continue
        name = ("ensemble-weighted["
                + "; ".join(f"{w}*{m}" for w, m in zip(weights, members))
                + "]")
        oof = sum(w * oof_store[m] for w, m in zip(weights, members))
        test_pred = sum(w * test_store[m]
                        for w, m in zip(weights, members))
        cv, test = metrics(y[train], oof), metrics(y[~train], test_pred)
        print(f"{name}\n  CV MAE {cv['mae']} R2 {cv['r2']} | "
              f"test MAE {test['mae']} R2 {test['r2']} rho {test['spearman']}")
        results[name] = {"cv": cv, "test": test, "members": members,
                         "weights": weights}

    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(
        {"train_n": int(train.sum()), "test_n": int((~train).sum()),
         "selection": "5-fold GroupKFold CV MAE on train; test reported "
                      "once per candidate",
         "candidates": results}, indent=2) + "\n")
    print(f"\nwrote {RESULTS}")


if __name__ == "__main__":
    main()
