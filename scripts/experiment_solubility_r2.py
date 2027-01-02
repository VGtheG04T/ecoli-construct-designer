#!/usr/bin/env python3
"""Round-2 improvement experiments for the solubility predictor.

Same frozen eSOL split (train 2,502 / test 626, similarity-cluster
aware) and same discipline as round 1
(scripts/experiment_solubility.py): selection by 5-fold GroupKFold CV
on TRAIN only, test evaluated once per candidate for reporting,
failures included. Round 1 shipped default test R2 0.434 (CV MAE
17.77), baseline R2 0.417 (CV MAE 18.25); a round-2 candidate ships
only if it beats those CV numbers by more than fold noise.

Stages (run in order; results accumulate in
results/solubility_experiments_r2.json):
  stack     stacking / blend-weight optimisation on round-1 cached
            out-of-fold predictions (nested estimate for the meta
            step, so the CV number is not flattered by fitting the
            meta-learner on the same OOF predictions it is scored on)
  features  new structure/disorder sequence features (stdlib
            computable) added to the 103 phys2 features
  bagging   cluster-bootstrap bagging + config diversity for the
            gradient-boosting component; PCA-embedding HGB
  pooling   ESM-2 8M per-residue pooling variants (mean/max/std/
            attention, layers 3-6) -- recomputes embeddings
  finetune  fine-tune last ESM-2 8M layers + head (CPU, time-boxed)
  teacher   ProtT5-XL (~3B) teacher check: UniProt precomputed
            per-protein embeddings for the E. coli reference
            proteome (UP000000625_83333, CC BY 4.0), ridge/SVR
            heads vs the shipped-size student CV
  distill   pseudo-label distillation from the ProtT5 teacher into
            the student (ESM-2 8M + sequence features / stdlib
            baseline), unlabelled E. coli proteome pool excluding
            anything clustering with the frozen test set

Usage: .venv-ml/bin/python scripts/experiment_solubility_r2.py --stage stack
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ecoli_construct.solubility import (  # noqa: E402
    extended_sequence_features, physicochemical_features,
    structure_sequence_features)

DATA = ROOT / "data" / "processed" / "esol_dataset.csv"
CACHE = ROOT / "data" / "cache"
RESULTS = ROOT / "results" / "solubility_experiments_r2.json"
PREDS_R2 = CACHE / "experiment_preds_r2.npz"

# Round-1 shipped reference (train CV): a candidate must beat these.
REF = {"default_cv_mae": 17.77, "baseline_cv_mae": 18.25}


def load():
    rows = list(csv.DictReader(open(DATA)))
    y = np.array([float(r["solubility_percent"]) for r in rows])
    train = np.array([r["split"] == "train" for r in rows])
    groups = np.array([int(r["cluster"]) for r in rows])
    return rows, y, train, groups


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


def fold_maes(y_true, oof, groups) -> list[float]:
    """Per-fold MAE of OOF predictions (fold spread for noise checks)."""
    out = []
    for _, va in GroupKFold(5).split(oof, y_true, groups):
        out.append(round(float(np.mean(
            np.abs(y_true[va] - np.clip(oof[va], 0, 100)))), 2))
    return out


class Store:
    """Accumulates candidate results + OOF/test predictions on disk."""

    def __init__(self, y, train, groups):
        self.y, self.train, self.groups = y, train, groups
        self.results: dict = {}
        if RESULTS.exists():
            self.results = json.loads(RESULTS.read_text())["candidates"]
        self.preds: dict = {}
        if PREDS_R2.exists():
            z = np.load(PREDS_R2)
            self.preds = {k: z[k] for k in z.files}

    def record(self, name, oof, test_pred, note=""):
        cv = metrics(self.y[self.train], oof)
        test = metrics(self.y[~self.train], test_pred)
        folds = fold_maes(self.y[self.train], oof, self.groups[self.train])
        self.results[name] = {"cv": cv, "cv_fold_mae": folds,
                              "test": test, "note": note}
        self.preds[name + "|oof"] = np.clip(oof, 0, 100)
        self.preds[name + "|test"] = np.clip(test_pred, 0, 100)
        print(f"{name:58s} CV MAE {cv['mae']:6.2f} R2 {cv['r2']:.3f} "
              f"folds {folds} | test MAE {test['mae']:6.2f} "
              f"R2 {test['r2']:.3f} rho {test['spearman']}", flush=True)
        self.save()
        return cv, test

    def save(self):
        RESULTS.parent.mkdir(exist_ok=True)
        RESULTS.write_text(json.dumps(
            {"train_n": int(self.train.sum()),
             "test_n": int((~self.train).sum()),
             "selection": "5-fold GroupKFold CV MAE on train; test "
                          "reported once per candidate; round-1 "
                          "reference CV MAE default 17.77 / "
                          "baseline 18.25",
             "candidates": self.results}, indent=2) + "\n")
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(PREDS_R2, **self.preds)


def cv_oof(make_model, X, y, groups, seed_offset=0):
    oof = np.zeros(len(y))
    for tr, va in GroupKFold(5).split(X, y, groups):
        m = make_model()
        m.fit(X[tr], y[tr])
        oof[va] = m.predict(X[va])
    return oof


def evaluate(store: Store, name, make_model, X, note=""):
    """GroupKFold OOF on train + full-train model scored once on test."""
    if name + "|oof" in store.preds and name in store.results:
        print(f"{name} (cached)")
        return store.results[name]["cv"], store.results[name]["test"]
    y, train, groups = store.y, store.train, store.groups
    oof = cv_oof(make_model, X[train], y[train], groups[train])
    model = make_model().fit(X[train], y[train])
    test_pred = model.predict(X[~train])
    return store.record(name, oof, test_pred, note)


# ---------------------------------------------------------------- stack

def stage_stack(store: Store):
    """Stacking / blend weights from round-1 cached OOF predictions.

    The meta step is itself cross-validated (nested within the OOF
    predictions, group-aware) for an honest CV estimate; the shipped
    form would fit the meta-learner on all OOF predictions and apply
    it to the full-train component models' test predictions.
    """
    z = np.load(CACHE / "experiment_preds.npz")
    y, train, groups = store.y, store.train, store.groups
    ytr, gtr = y[train], groups[train]

    def comp(name):
        return (np.clip(z[name + "|oof"], 0, 100),
                np.clip(z[name + "|test"], 0, 100))

    svr_e = "svr[esm8m+phys2] C=30 g=0.001 eps5"
    svr_p = "svr[phys2] C=20 g=0.007 eps5"
    hgb = "hgb[phys2] loss=absolute_error"
    ridge_e = "ridge[esm8m+phys2] alpha=300"
    ridge_p = "ridge[phys2] alpha=0.3"
    krr = "krr-rbf[esm8m+phys] a=1 g=0.001"
    svr35 = "svr[esm35m+phys2] C=30 g=0.0007 eps5"
    et = "extratrees[phys2]"
    rf = "rf[phys2]"

    sets = {
        "stack2[svrE,hgb]": [svr_e, hgb],
        "stack3[svrE,svrP,hgb]": [svr_e, svr_p, hgb],
        "stack4[svrE,svrP,hgb,ridgeE]": [svr_e, svr_p, hgb, ridge_e],
        "stack5[svrE,svrP,hgb,ridgeE,krr]": [svr_e, svr_p, hgb, ridge_e, krr],
        "stack6[+svr35,et]": [svr_e, svr_p, hgb, ridge_e, svr35, et],
        "stack-base[svrP,hgb,ridgeP,et,rf]": [svr_p, hgb, ridge_p, et, rf],
    }
    for name, members in sets.items():
        O = np.column_stack([comp(m)[0] for m in members])
        T = np.column_stack([comp(m)[1] for m in members])

        # Ridge meta-learner, nested group CV over OOF for the estimate.
        for alpha in (1.0, 10.0, 100.0):
            nested = np.zeros(len(ytr))
            for tr, va in GroupKFold(5).split(O, ytr, gtr):
                meta = Ridge(alpha=alpha).fit(O[tr], ytr[tr])
                nested[va] = meta.predict(O[va])
            meta = Ridge(alpha=alpha).fit(O, ytr)
            store.record(f"{name} ridge-meta a={alpha}", nested,
                         meta.predict(T),
                         note="nested CV over round-1 OOF preds; "
                              f"meta coef {np.round(meta.coef_,3).tolist()} "
                              f"intercept {meta.intercept_:.2f}")

        # Non-negative blend weights summing to 1, optimised on OOF
        # MAE; nested estimate refits weights per fold.
        def fit_weights(O_, y_):
            def obj(w):
                return np.mean(np.abs(y_ - np.clip(O_ @ w, 0, 100)))
            cons = {"type": "eq", "fun": lambda w: w.sum() - 1}
            res = minimize(obj, np.full(O_.shape[1], 1 / O_.shape[1]),
                           method="SLSQP", bounds=[(0, 1)] * O_.shape[1],
                           constraints=cons)
            return res.x

        nested = np.zeros(len(ytr))
        for tr, va in GroupKFold(5).split(O, ytr, gtr):
            nested[va] = O[va] @ fit_weights(O[tr], ytr[tr])
        w = fit_weights(O, ytr)
        store.record(f"{name} blend-weights-opt", nested, T @ w,
                     note=f"weights {np.round(w,3).tolist()} for {members}")

    # Reference: shipped round-1 ensembles recomputed from components.
    for name, parts in {
        "r1-default 0.6svrE+0.4hgb": [(0.6, svr_e), (0.4, hgb)],
        "r1-baseline 0.5svrP+0.5hgb": [(0.5, svr_p), (0.5, hgb)],
    }.items():
        oof = sum(w * comp(m)[0] for w, m in parts)
        test = sum(w * comp(m)[1] for w, m in parts)
        store.record(name, oof, test, note="round-1 shipped reference")


# ------------------------------------------------------------- features

# Published per-residue scales (AA_ORDER = ACDEFGHIKLMNPQRSTVWY).
AA = "ACDEFGHIKLMNPQRSTVWY"
# TOP-IDP disorder propensity (Campen et al. 2008), higher = disorder.
TOP_IDP = dict(zip(AA, [.060, .007, .192, .736, .180, .000, .007, .180,
                        .318, .000, .048, .007, .007, .007, .987, .060,
                        .007, .007, .180, .007]))
# Eisenberg consensus hydrophobicity.
EISENBERG = dict(zip(AA, [.62, .29, -.90, -.74, 1.19, -.40, -.50, .48,
                          -.40, 1.38, 1.06, -.78, .64, .12, .12, -.18,
                          -.05, 1.08, .81, .26]))
# Chou-Fasman alpha / beta propensities.
CF_ALPHA = dict(zip(AA, [1.42, .70, 1.01, 1.51, 1.13, .57, .98, 1.00,
                         1.16, 1.21, 1.45, 1.14, 1.47, .98, .57, .77,
                         .83, 1.06, 1.08, .69]))
CF_BETA = dict(zip(AA, [.83, 1.19, .54, .37, 1.38, .75, .87, 1.60,
                        .74, 1.30, 1.05, .59, 1.05, .52, .55, .75,
                        1.19, 1.70, 1.37, 1.47]))
# Boman index (protein interaction propensity), Radzicka-Wolfson.
BOMAN = dict(zip(AA, [-.31, 1.42, -2.46, -3.01, 1.04, -.94, -.40, .94,
                      2.06, 1.81, 1.70, -.99, .64, -.60, .00, -.14,
                      -.28, 1.87, 2.33, .02]))
KD = dict(zip(AA, [1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8,
                   1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9,
                   -1.3]))


def _win(vals, width):
    if len(vals) <= width:
        return [float(np.mean(vals))]
    c = np.convolve(vals, np.ones(width) / width, mode="valid")
    return c.tolist()


def _longest_run_mask(mask):
    best = run = 0
    for m in mask:
        run = run + 1 if m else 0
        best = max(best, run)
    return best


def _structure_features_numpy(seq: str) -> list[float]:
    """Structure/disorder/patterning features, stdlib-computable.

    Mirrored into ecoli_construct/solubility.py if shipped.
    """
    n = len(seq)
    pos = np.array([1.0 if a in "KR" else 0.0 for a in seq])
    neg = np.array([1.0 if a in "DE" else 0.0 for a in seq])
    fcr = float(pos.mean() + neg.mean())
    ncpr = float(pos.mean() - neg.mean())
    # Das-Pappu kappa proxy: charge asymmetry in 5-residue blobs,
    # normalised by the max asymmetry for this composition (approx).
    blobs = [seq[i:i + 5] for i in range(0, n - 4, 5)] or [seq]
    deltas = []
    for b in blobs:
        fp = sum(a in "KR" for a in b) / len(b)
        fn = sum(a in "DE" for a in b) / len(b)
        if fp + fn > 0:
            deltas.append((fp - fn) ** 2 / (fp + fn))
    kappa_proxy = float(np.mean(deltas)) if deltas else 0.0

    dis = np.array([TOP_IDP[a] for a in seq])
    dis_w = np.array(_win(dis, 9))
    eis = np.array([EISENBERG[a] for a in seq])
    alpha = np.array([CF_ALPHA[a] for a in seq])
    beta = np.array([CF_BETA[a] for a in seq])
    kd = np.array([KD[a] for a in seq])

    # Hydrophobic moment (alpha: 100 deg/residue), window 11.
    ang = np.deg2rad(100.0 * np.arange(n))
    mx = np.convolve(eis * np.cos(ang), np.ones(11), "valid")
    my = np.convolve(eis * np.sin(ang), np.ones(11), "valid")
    hmom = np.sqrt(mx ** 2 + my ** 2) / 11 if n >= 11 else np.array([0.0])

    # TM-helix proxy: KD window-19 means above 1.6.
    kd19 = np.array(_win(kd, 19))
    tm_mask = kd19 > 1.6
    tm_segments = int(np.sum(tm_mask[1:] & ~tm_mask[:-1])
                      + (1 if tm_mask[0] else 0)) if len(tm_mask) else 0

    # Coiled-coil proxy: hydrophobic at heptad a/d positions, window 28.
    hydro = np.array([1.0 if a in "AILMV" else 0.0 for a in seq])
    cc_best = 0.0
    if n >= 28:
        for phase in range(7):
            idx = [i for i in range(n) if (i + phase) % 7 in (0, 3)]
            vals = hydro[idx]
            if len(vals) >= 8:
                cc_best = max(cc_best,
                              float(np.max(_win(vals, 8))))

    # Low-complexity proxy: min window-12 Shannon entropy (bits/aa).
    ent_min, ent_frac_low = 4.32, 0.0
    if n >= 12:
        ents = []
        for i in range(n - 11):
            w = seq[i:i + 12]
            counts = [w.count(a) / 12 for a in set(w)]
            ents.append(-sum(p * math.log2(p) for p in counts))
        ents = np.array(ents)
        ent_min = float(ents.min())
        ent_frac_low = float(np.mean(ents < 2.2))

    cys_idx = [i for i, a in enumerate(seq) if a == "C"]
    cys_spacing = (float(np.mean(np.diff(cys_idx))) / n
                   if len(cys_idx) > 1 else 0.0)
    aliphatic = (seq.count("A") / n + 2.9 * seq.count("V") / n
                 + 3.9 * (seq.count("I") + seq.count("L")) / n) * 100

    feats = [
        fcr, ncpr, abs(ncpr), kappa_proxy,
        float(dis.mean()), float(np.mean(dis_w > 0.5)),
        math.log1p(_longest_run_mask(dis_w > 0.5)),
        math.log1p(_longest_run_mask(dis_w <= 0.5)),
        float(eis.mean()), float(eis.std()),
        float(np.max(_win(eis, 9))), float(np.mean(np.array(_win(eis, 9)) > 0.5)),
        float(alpha.mean()), float(beta.mean()),
        float(np.max(_win(beta, 5))), float(np.mean(beta > 1.2)),
        float(np.mean([BOMAN[a] for a in seq])),
        float(hmom.max()), float(hmom.mean()),
        float(tm_segments), float(tm_mask.mean()),
        math.log1p(_longest_run_mask(tm_mask)),
        cc_best, ent_min, ent_frac_low,
        cys_spacing, aliphatic / 100.0,
        float(np.mean(kd > 2.0)), float(np.std(kd)),
        # charge at other pH values (His titration proxy)
        float(pos.mean() + 0.5 * seq.count("H") / n - neg.mean()),
        float(pos.mean() - neg.mean() - 0.5 * seq.count("Y") / n),
        # aromatic / proline patterning
        float(np.max(_win(np.array([1.0 if a in "FWY" else 0.0
                                     for a in seq]), 9))),
        float(np.max(_win(np.array([1.0 if a == "P" else 0.0
                                     for a in seq]), 9))),
        # glycine flexibility runs
        math.log1p(_longest_run_mask([a == "G" for a in seq])),
        float(np.mean(np.array(_win(
            np.array([1.0 if a in "GP" else 0.0 for a in seq]), 9)) > 0.4)),
    ]
    return feats


def structure_features(seq: str) -> list[float]:
    """Shipped stdlib implementation (single source of truth).

    The numpy prototype above (_structure_features_numpy) differed
    only by floating-point window-sum order near thresholds; all
    reported round-2 numbers use this shipped version.
    """
    return structure_sequence_features(seq)


STRUCTURE_FEATURE_NAMES = [
    "fcr", "ncpr", "abs_ncpr", "kappa_proxy", "disorder_mean",
    "disorder_frac_w9", "log_longest_disordered", "log_longest_ordered",
    "eisenberg_mean", "eisenberg_std", "eisenberg_w9_max",
    "eisenberg_w9_frac_gt05", "cf_alpha_mean", "cf_beta_mean",
    "cf_beta_w5_max", "frac_beta_strong", "boman_index",
    "hydrophobic_moment_max", "hydrophobic_moment_mean",
    "tm_segments_proxy", "tm_frac_proxy", "log_longest_tm",
    "coiled_coil_proxy", "entropy_w12_min", "entropy_w12_frac_low",
    "cys_spacing_frac", "aliphatic_index_norm", "frac_kd_gt2", "kd_std",
    "charge_ph5_proxy", "charge_ph9_proxy", "aromatic_w9_max",
    "proline_w9_max", "log_longest_gly_run", "frac_gp_w9_gt04",
]


def feature_matrices(rows):
    X_phys2 = np.array([physicochemical_features(r["sequence"])
                        + extended_sequence_features(r["sequence"])
                        for r in rows])
    X_struct = np.array([structure_features(r["sequence"]) for r in rows])
    assert X_struct.shape[1] == len(STRUCTURE_FEATURE_NAMES)
    emb8 = np.load(CACHE / "esm2_8m_embeddings.npz")["emb"]
    return X_phys2, X_struct, emb8


def make_hgb(**kw):
    base = dict(loss="absolute_error", max_iter=250, learning_rate=0.06,
                max_leaf_nodes=31, min_samples_leaf=20,
                l2_regularization=1.0, early_stopping=False,
                random_state=42)
    base.update(kw)
    return lambda: HistGradientBoostingRegressor(**base)


def make_svr(C, gamma, eps=5.0):
    return lambda: make_pipeline(
        StandardScaler(), SVR(kernel="rbf", C=C, gamma=gamma, epsilon=eps))


def stage_features(store: Store, rows):
    X_phys2, X_struct, emb8 = feature_matrices(rows)
    X_new = np.hstack([X_phys2, X_struct])          # phys2 + structure
    print("shapes phys2", X_phys2.shape, "struct", X_struct.shape)
    evaluate(store, "hgb[phys2+struct]", make_hgb(), X_new)
    evaluate(store, "svr[phys2+struct] C=20 g=0.006",
             make_svr(20, 0.006), X_new)
    evaluate(store, "svr[esm8m+phys2+struct] C=30 g=0.0009",
             make_svr(30, 0.0009), np.hstack([emb8, X_new]))
    evaluate(store, "ridge[phys2+struct] a=1",
             lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
             X_new)
    # Ensembles mirroring shipped forms, with structure features.
    def blend(name, parts):
        oof = sum(w * store.preds[m + "|oof"] for w, m in parts)
        test = sum(w * store.preds[m + "|test"] for w, m in parts)
        store.record(name, oof, test)
    blend("ens-default-struct 0.6svrE+0.4hgb",
          [(0.6, "svr[esm8m+phys2+struct] C=30 g=0.0009"),
           (0.4, "hgb[phys2+struct]")])
    blend("ens-baseline-struct 0.5svr+0.5hgb",
          [(0.5, "svr[phys2+struct] C=20 g=0.006"),
           (0.5, "hgb[phys2+struct]")])


# -------------------------------------------------------------- bagging

class BaggedHGB:
    """Cluster-bootstrap bagging of HGB with config diversity.

    Each bag resamples similarity clusters with replacement (rows of
    a cluster stay together) and uses a different HGB config. Plain
    seed diversity does nothing for HGB here (deterministic binning
    at this n), so diversity comes from bootstrap + configs.
    """

    CONFIGS = [
        dict(loss="absolute_error", max_iter=250, learning_rate=0.06,
             max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0),
        dict(loss="absolute_error", max_iter=400, learning_rate=0.04,
             max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=3.0),
        dict(loss="squared_error", max_iter=250, learning_rate=0.06,
             max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0),
        dict(loss="absolute_error", max_iter=200, learning_rate=0.08,
             max_leaf_nodes=63, min_samples_leaf=15, l2_regularization=0.5),
        dict(loss="squared_error", max_iter=400, learning_rate=0.04,
             max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=5.0),
    ]

    def __init__(self, groups, n_bags=15, seed=0, feature_frac=1.0):
        self.groups, self.n_bags, self.seed = groups, n_bags, seed
        self.feature_frac = feature_frac

    def fit(self, X, y):
        # groups aligned with the rows passed to fit (train subset);
        # caller sets self.groups to that subset's clusters and the
        # row indices are local. We instead take groups via attribute
        # set by the factory closure per fold -- see stage_bagging,
        # which uses a custom OOF loop. Here groups must match X rows.
        rng = np.random.default_rng(self.seed)
        uniq = np.unique(self.groups)
        by_cluster = {g: np.where(self.groups == g)[0] for g in uniq}
        self.models_, self.feats_ = [], []
        for b in range(self.n_bags):
            sampled = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([by_cluster[g] for g in sampled])
            cfg = dict(self.CONFIGS[b % len(self.CONFIGS)])
            cfg.update(early_stopping=False, random_state=int(rng.integers(1e6)))
            if self.feature_frac < 1.0:
                k = max(10, int(self.feature_frac * X.shape[1]))
                feats = np.sort(rng.choice(X.shape[1], k, replace=False))
            else:
                feats = np.arange(X.shape[1])
            m = HistGradientBoostingRegressor(**cfg)
            m.fit(X[idx][:, feats], y[idx])
            self.models_.append(m)
            self.feats_.append(feats)
        return self

    def predict(self, X):
        return np.mean([m.predict(X[:, f])
                        for m, f in zip(self.models_, self.feats_)], axis=0)


def evaluate_bagged(store, name, X, n_bags=15, feature_frac=1.0, note=""):
    y, train, groups = store.y, store.train, store.groups
    Xtr, ytr, gtr = X[train], y[train], groups[train]
    oof = np.zeros(len(ytr))
    for tr, va in GroupKFold(5).split(Xtr, ytr, gtr):
        m = BaggedHGB(gtr[tr], n_bags=n_bags, seed=1,
                      feature_frac=feature_frac).fit(Xtr[tr], ytr[tr])
        oof[va] = m.predict(Xtr[va])
    full = BaggedHGB(gtr, n_bags=n_bags, seed=2,
                     feature_frac=feature_frac).fit(Xtr, ytr)
    store.record(name, oof, full.predict(X[~train]), note=note)


def stage_bagging(store: Store, rows):
    X_phys2, X_struct, emb8 = feature_matrices(rows)
    X_new = np.hstack([X_phys2, X_struct])
    evaluate_bagged(store, "bagged-hgb10[phys2]", X_phys2, n_bags=10,
                    note="cluster bootstrap + 5 configs")
    evaluate_bagged(store, "bagged-hgb10[phys2+struct]", X_new, n_bags=10)
    # PCA of embedding (+phys2) into HGB; PCA fit inside each fold.
    for dims in (32, 64):
        def make(dims=dims):
            return make_pipeline(
                StandardScaler(), PCA(n_components=dims, random_state=0),
                HistGradientBoostingRegressor(
                    loss="absolute_error", max_iter=250, learning_rate=0.06,
                    max_leaf_nodes=31, min_samples_leaf=20,
                    l2_regularization=1.0, early_stopping=False,
                    random_state=42))
        # PCA on embedding only, then append phys2 via a wrapper matrix:
        # simplest honest route is PCA over the joint matrix.
        evaluate(store, f"hgb[pca{dims}(esm8m+phys2)]", make,
                 np.hstack([emb8, X_phys2]),
                 note="PCA fit per fold on joint matrix")
    # Ensembles with bagged HGB replacing single HGB.
    def blend(name, parts):
        if all(m + "|oof" in store.preds for _, m in parts):
            oof = sum(w * store.preds[m + "|oof"] for w, m in parts)
            test = sum(w * store.preds[m + "|test"] for w, m in parts)
            store.record(name, oof, test)
    z = np.load(CACHE / "experiment_preds.npz")
    store.preds["r1-svrE|oof"] = np.clip(
        z["svr[esm8m+phys2] C=30 g=0.001 eps5|oof"], 0, 100)
    store.preds["r1-svrE|test"] = np.clip(
        z["svr[esm8m+phys2] C=30 g=0.001 eps5|test"], 0, 100)
    store.preds["r1-svrP|oof"] = np.clip(
        z["svr[phys2] C=20 g=0.007 eps5|oof"], 0, 100)
    store.preds["r1-svrP|test"] = np.clip(
        z["svr[phys2] C=20 g=0.007 eps5|test"], 0, 100)
    blend("ens-default-bagged 0.6svrE+0.4baghgb",
          [(0.6, "r1-svrE"), (0.4, "bagged-hgb10[phys2]")])
    blend("ens-baseline-bagged 0.5svrP+0.5baghgb",
          [(0.5, "r1-svrP"), (0.5, "bagged-hgb10[phys2]")])
    blend("ens-default-bagged-struct 0.6svrEstruct+0.4baghgbstruct",
          [(0.6, "svr[esm8m+phys2+struct] C=30 g=0.0009"),
           (0.4, "bagged-hgb10[phys2+struct]")])
    blend("ens-baseline-bagged-struct 0.5svrstruct+0.5baghgbstruct",
          [(0.5, "svr[phys2+struct] C=20 g=0.006"),
           (0.5, "bagged-hgb10[phys2+struct]")])


# -------------------------------------------------------------- pooling

def compute_pooling(rows):
    """ESM-2 8M per-residue pooling variants, cached.

    Variants per layer 3/4/5/6: mean, max, std, norm-attention mean;
    plus layer-6 thirds (N/mid/C mean concat) and mean of layer means.
    One forward pass, repr_layers=[3,4,5,6].
    """
    cache = CACHE / "esm2_8m_pooling.npz"
    ids = [r["b_number"] for r in rows]
    if cache.exists():
        z = np.load(cache)
        if list(z["ids"]) == ids:
            print("loaded cached pooling variants")
            return {k: z[k] for k in z.files if k != "ids"}
    import esm
    import torch
    torch.set_num_threads(2)
    t0 = time.time()
    model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
    model.eval()
    converter = alphabet.get_batch_converter()
    seqs = [r["sequence"][:1022] for r in rows]
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    variants = {}
    for layer in (3, 4, 5, 6):
        for kind in ("mean", "max", "std", "attn"):
            variants[f"L{layer}-{kind}"] = np.zeros(
                (len(seqs), 320), dtype=np.float32)
    variants["L6-thirds"] = np.zeros((len(seqs), 960), dtype=np.float32)
    variants["L3456-mean"] = np.zeros((len(seqs), 320), dtype=np.float32)
    partial = CACHE / "esm2_8m_pooling.partial.npz"
    done_set = set()
    if partial.exists():
        z = np.load(partial)
        if list(z["ids"]) == ids:
            for k in variants:
                variants[k] = z[k].copy()
            done_set = set(z["done_ids"].tolist())
            print(f"resuming pooling: {len(done_set)} cached", flush=True)
    todo = [i for i in order if ids[i] not in done_set]
    budget, batch, batch_tokens, done = 8192, [], 0, 0

    def flush(batch):
        data = [(str(i), seqs[i]) for i in batch]
        _, _, tokens = converter(data)
        with torch.no_grad():
            out = model(tokens, repr_layers=[3, 4, 5, 6])["representations"]
        for k, i in enumerate(batch):
            L = len(seqs[i])
            layer_means = []
            for layer in (3, 4, 5, 6):
                h = out[layer][k, 1:L + 1].numpy()
                variants[f"L{layer}-mean"][i] = h.mean(0)
                variants[f"L{layer}-max"][i] = h.max(0)
                variants[f"L{layer}-std"][i] = h.std(0)
                w = np.exp(np.linalg.norm(h, axis=1) / math.sqrt(320))
                w = w / w.sum()
                variants[f"L{layer}-attn"][i] = (h * w[:, None]).sum(0)
                layer_means.append(h.mean(0))
                if layer == 6:
                    thirds = np.array_split(h, 3)
                    variants["L6-thirds"][i] = np.concatenate(
                        [t.mean(0) if len(t) else np.zeros(320)
                         for t in thirds])
            variants["L3456-mean"][i] = np.mean(layer_means, axis=0)

    for i in todo:
        if batch and batch_tokens + len(seqs[i]) > budget:
            flush(batch); done += len(batch)
            if done % 500 < len(batch):
                print(f"pooling {len(done_set)+done}/{len(seqs)} "
                      f"({time.time()-t0:.0f}s)", flush=True)
                np.savez_compressed(
                    partial, ids=np.array(ids),
                    done_ids=np.array(sorted(
                        done_set | {ids[j] for j in todo[:done]})),
                    **variants)
            batch, batch_tokens = [], 0
        batch.append(i); batch_tokens += len(seqs[i]) + 2
    if batch:
        flush(batch)
    np.savez_compressed(cache, ids=np.array(ids), **variants)
    partial.unlink(missing_ok=True)
    print(f"pooling variants computed in {time.time()-t0:.0f}s")
    return variants


def stage_pooling(store: Store, rows):
    X_phys2, X_struct, emb8 = feature_matrices(rows)
    variants = compute_pooling(rows)
    # sanity: L6-mean must match cached mean-pooled embedding
    diff = float(np.abs(variants["L6-mean"] - emb8).max())
    print(f"L6-mean vs cached embedding max diff {diff:.2e}")
    names = [f"L{l}-{k}" for l in (3, 4, 5, 6)
             for k in ("mean", "max", "std", "attn")]
    names += ["L6-thirds", "L3456-mean"]
    for v in names:
        X = np.hstack([variants[v], X_phys2])
        gamma = 0.001 if variants[v].shape[1] == 320 else 0.0005
        evaluate(store, f"svr[pool-{v}+phys2] C=30 g={gamma}",
                 make_svr(30, gamma), X)
    # mean+max+std concat at L6, and mean+attn
    for combo, parts in [("L6-meanmaxstd", ["L6-mean", "L6-max", "L6-std"]),
                         ("L6-meanattn", ["L6-mean", "L6-attn"]),
                         ("L6-meanmax", ["L6-mean", "L6-max"])]:
        X = np.hstack([np.hstack([variants[p] for p in parts]), X_phys2])
        evaluate(store, f"svr[pool-{combo}+phys2] C=30 g=0.0005",
                 make_svr(30, 0.0005), X)
    # ensembles: best-CV pooling SVR + HGB (choice by CV, not test)
    cands = [n for n in store.results if n.startswith("svr[pool-")]
    best = min(cands, key=lambda n: store.results[n]["cv"]["mae"])
    print("best pooling by CV:", best, store.results[best]["cv"])
    z = np.load(CACHE / "experiment_preds.npz")
    hgb_oof = np.clip(z["hgb[phys2] loss=absolute_error|oof"], 0, 100)
    hgb_test = np.clip(z["hgb[phys2] loss=absolute_error|test"], 0, 100)
    for w in (0.5, 0.6, 0.7):
        store.record(f"ens-pool-best {w}svr+{1-w:.1f}hgb",
                     w * store.preds[best + "|oof"] + (1 - w) * hgb_oof,
                     w * store.preds[best + "|test"] + (1 - w) * hgb_test,
                     note=f"pooling component {best}")


def stage_stack2(store: Store):
    """Stacking with shippable/diverse round-1+2 components."""
    z1 = np.load(CACHE / "experiment_preds.npz")
    y, train, groups = store.y, store.train, store.groups
    ytr, gtr = y[train], groups[train]

    def comp(name):
        if name + "|oof" in store.preds:
            return (store.preds[name + "|oof"], store.preds[name + "|test"])
        return (np.clip(z1[name + "|oof"], 0, 100),
                np.clip(z1[name + "|test"], 0, 100))

    svr_e = "svr[esm8m+phys2] C=30 g=0.001 eps5"
    svr_p = "svr[phys2] C=20 g=0.007 eps5"
    hgb = "hgb[phys2] loss=absolute_error"
    ridge_e = "ridge[esm8m+phys2] alpha=300"
    svr35 = "svr[esm35m+phys2] C=30 g=0.0007 eps5"
    ridge35 = "ridge[esm35m+phys2] alpha=100"
    sets = {
        "stack2-ship[svrE,svrP,hgb,ridgeE,svrEstruct,hgbstruct]":
            [svr_e, svr_p, hgb, ridge_e,
             "svr[esm8m+phys2+struct] C=30 g=0.0009", "hgb[phys2+struct]"],
        "stack2-ship[svrE,hgb,svrEstruct]":
            [svr_e, hgb, "svr[esm8m+phys2+struct] C=30 g=0.0009"],
        "stack2-dual[svrE,svr35,hgb]": [svr_e, svr35, hgb],
        "stack2-35only[svr35,svrP,hgb,ridge35]":
            [svr35, svr_p, hgb, ridge35],
        "stack2-base[svrP,hgb,svrPstruct,hgbstruct]":
            [svr_p, hgb, "svr[phys2+struct] C=20 g=0.006",
             "hgb[phys2+struct]"],
        "stack2-pool[svrE,hgb,poolL3,poolL3456]":
            [svr_e, hgb, "svr[pool-L3-mean+phys2] C=30 g=0.001",
             "svr[pool-L3456-mean+phys2] C=30 g=0.001"],
        "stack2-allship[svrE,svrP,hgb,svrEstruct,poolL3]":
            [svr_e, svr_p, hgb, "svr[esm8m+phys2+struct] C=30 g=0.0009",
             "svr[pool-L3-mean+phys2] C=30 g=0.001"],
    }
    for name, members in sets.items():
        O = np.column_stack([comp(m)[0] for m in members])
        T = np.column_stack([comp(m)[1] for m in members])
        for alpha in (10.0, 100.0, 1000.0):
            def make_meta(alpha=alpha):
                return make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            nested = np.zeros(len(ytr))
            for tr, va in GroupKFold(5).split(O, ytr, gtr):
                nested[va] = make_meta().fit(O[tr], ytr[tr]).predict(O[va])
            meta = make_meta().fit(O, ytr)
            store.record(f"{name} ridge-meta-std a={alpha}", nested,
                         meta.predict(T),
                         note=f"members {members}")
        def fit_weights(O_, y_):
            def obj(w):
                return np.mean(np.abs(y_ - np.clip(O_ @ w, 0, 100)))
            cons = {"type": "eq", "fun": lambda w: w.sum() - 1}
            return minimize(obj, np.full(O_.shape[1], 1 / O_.shape[1]),
                            method="SLSQP",
                            bounds=[(0, 1)] * O_.shape[1],
                            constraints=cons).x
        nested = np.zeros(len(ytr))
        for tr, va in GroupKFold(5).split(O, ytr, gtr):
            nested[va] = O[va] @ fit_weights(O[tr], ytr[tr])
        w = fit_weights(O, ytr)
        store.record(f"{name} blend-weights-opt", nested, T @ w,
                     note=f"weights {np.round(w,3).tolist()} members {members}")


def stage_finetune(store: Store, rows):
    """Time-boxed fine-tune probe: ONE GroupKFold fold (fold 0).

    Full 5-fold fine-tuning is impractical on this CPU (timing probe:
    ~2.4 s/batch at token budget 4096 for short sequences, 201
    batches/epoch -> roughly 15-20 min/epoch; 5 folds x 2 epochs
    would be ~3 h). So: train on folds 1-4, validate on fold 0,
    2 epochs, last 2 ESM layers + linear head on pooled embedding
    concatenated with standardised phys2 features. No test-set use.
    Compare fold-0 MAE against the frozen round-1 ensemble fold-0
    MAE (19.34) and SVR component fold-0 MAE.
    """
    import torch
    import esm as esm_lib
    torch.set_num_threads(2)
    torch.manual_seed(0)
    y, train, groups = store.y, store.train, store.groups
    X_phys2, _, _ = feature_matrices(rows)
    tr_idx_all = np.where(train)[0]
    folds = list(GroupKFold(5).split(X_phys2[train], y[train],
                                     groups[train]))
    tr_local, va_local = folds[0]
    tr_idx, va_idx = tr_idx_all[tr_local], tr_idx_all[va_local]
    scaler = StandardScaler().fit(X_phys2[tr_idx])
    phys = scaler.transform(X_phys2).astype(np.float32)

    model, alphabet = esm_lib.pretrained.esm2_t6_8M_UR50D()
    for n_, p_ in model.named_parameters():
        p_.requires_grad = (any(f"layers.{i}." in n_ for i in (4, 5))
                            or "emb_layer_norm_after" in n_)
    head = torch.nn.Linear(320 + X_phys2.shape[1], 1)
    with torch.no_grad():
        head.bias.fill_(float(y[tr_idx].mean()))
        head.weight.mul_(0.01)
    opt = torch.optim.AdamW([
        {"params": [p_ for p_ in model.parameters() if p_.requires_grad],
         "lr": 5e-6},
        {"params": head.parameters(), "lr": 5e-4, "weight_decay": 1e-2},
    ])
    conv = alphabet.get_batch_converter()

    def batches(idxs, budget=6144, shuffle=False, rng=None):
        order = sorted(idxs, key=lambda i: len(rows[i]["sequence"]))
        out, b, tok = [], [], 0
        for i in order:
            L = min(len(rows[i]["sequence"]), 768)
            if b and tok + L > budget:
                out.append(b); b, tok = [], 0
            b.append(i); tok += L + 2
        if b:
            out.append(b)
        if shuffle:
            rng.shuffle(out)
        return out

    def forward(idxs):
        seqs = [rows[i]["sequence"][:768] for i in idxs]
        _, _, tokens = conv([(str(i), s) for i, s in zip(idxs, seqs)])
        reps = model(tokens, repr_layers=[6])["representations"][6]
        pooled = torch.stack(
            [reps[k, 1:len(s) + 1].mean(0) for k, s in enumerate(seqs)])
        feats = torch.cat([pooled, torch.tensor(phys[idxs])], dim=1)
        return head(feats).squeeze(-1)

    def evaluate_val():
        model.eval(); head.eval()
        preds = np.zeros(len(va_idx))
        pos = {idx: k for k, idx in enumerate(va_idx)}
        with torch.no_grad():
            for b in batches(va_idx):
                p_ = forward(b).numpy()
                for k, i in enumerate(b):
                    preds[pos[i]] = p_[k]
        model.train(); head.train()
        return metrics(y[va_idx], preds), preds

    rng = np.random.default_rng(0)
    log = {"fold": 0, "train_n": int(len(tr_idx)),
           "val_n": int(len(va_idx)), "epochs": []}
    m0, _ = evaluate_val()
    print("epoch 0 (frozen init head) val", m0, flush=True)
    log["epochs"].append({"epoch": 0, "val": m0})
    for epoch in (1, 2):
        t0 = time.time()
        tot, nb = 0.0, 0
        for b in batches(tr_idx, shuffle=True, rng=rng):
            pred = forward(b)
            loss = torch.nn.functional.huber_loss(
                pred, torch.tensor(y[b], dtype=torch.float32), delta=10.0)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p_ for p_ in model.parameters() if p_.requires_grad]
                + list(head.parameters()), 1.0)
            opt.step()
            tot += float(loss); nb += 1
        m, preds = evaluate_val()
        print(f"epoch {epoch} train huber {tot/nb:.2f} val {m} "
              f"({time.time()-t0:.0f}s)", flush=True)
        log["epochs"].append({"epoch": epoch, "val": m,
                              "seconds": round(time.time() - t0)})
        np.savez_compressed(CACHE / "finetune_fold0_valpreds.npz",
                            va_idx=va_idx, preds=preds)
        torch.save({"model": model.state_dict(),
                    "head": head.state_dict(), "epoch": epoch},
                   CACHE / "finetune_fold0.pt")
    store.results["finetune-probe-fold0 (2 epochs, last2 layers)"] = {
        "cv": log["epochs"][-1]["val"],
        "cv_fold_mae": [log["epochs"][-1]["val"]["mae"]],
        "test": {"r2": None, "mae": None, "spearman": None},
        "note": "single-fold probe only (fold 0 val, no test use); "
                f"epoch log {json.dumps(log['epochs'])}; frozen r1 "
                "ensemble fold-0 MAE 19.34 for comparison; full "
                "5-fold fine-tune estimated ~3 h CPU, not run"}
    store.save()
    print(json.dumps(log, indent=2))



# -------------------------------------------------------------- teacher
def prott5_embeddings(rows):
    """UniProt precomputed ProtT5-XL-U50 per-protein embeddings.

    Source: https://ftp.uniprot.org/pub/databases/uniprot/
    current_release/knowledgebase/embeddings/UP000000625_83333/
    per-protein.h5 (E. coli reference proteome, 4,403 proteins,
    1024-d, ~10.6 MB; UniProt data CC BY 4.0). Cached in
    data/cache/ (gitignored). Covers all 3,128 eSOL proteins.
    """
    import h5py
    path = CACHE / "prott5_ecoli_per-protein.h5"
    if not path.exists():
        raise SystemExit(
            "download the ProtT5 embeddings first (see docstring) "
            f"to {path}")
    with h5py.File(path) as f:
        emb = np.array([f[r["uniprot"]][:] for r in rows],
                       dtype=np.float64)
        pool_ids = sorted(set(f.keys())
                          - {r["uniprot"] for r in rows})
        pool_emb = np.array([f[i][:] for i in pool_ids],
                            dtype=np.float64)
    return emb, pool_ids, pool_emb


def stage_teacher(store: Store, rows):
    """Is a ~3B-parameter teacher actually better on train CV?

    ProtT5-XL-U50 encoder is ~3B parameters vs ESM-2 8M student
    (~375x larger). Round 1 found ESM-2 35M gave no gain over 8M,
    so this is a hypothesis test, not an assumption.
    """
    X_phys2, X_struct, emb8 = feature_matrices(rows)
    X_seq = np.hstack([X_phys2, X_struct])
    t5, pool_ids, _ = prott5_embeddings(rows)
    print("prott5", t5.shape, "unlabelled pool candidates",
          len(pool_ids))
    for alpha in (1.0, 10.0, 100.0):
        evaluate(store, f"teacher-ridge[prott5] a={alpha:g}",
                 lambda a=alpha: make_pipeline(
                     StandardScaler(), Ridge(alpha=a)), t5,
                 note="ProtT5-XL teacher, embeddings only")
    evaluate(store, "teacher-ridge[prott5+seq138] a=10",
             lambda: make_pipeline(StandardScaler(),
                                   Ridge(alpha=10.0)),
             np.hstack([t5, X_seq]), note="ProtT5-XL teacher")
    for C, g in ((10, 0.0005), (30, 0.0005), (30, 0.001),
                 (10, 0.001)):
        evaluate(store, f"teacher-svr[prott5+seq138] C={C} g={g}",
                 make_svr(C, g), np.hstack([t5, X_seq]),
                 note="ProtT5-XL teacher")
    evaluate(store, "teacher-svr[prott5] C=30 g=0.0005",
             make_svr(30, 0.0005), t5, note="ProtT5-XL teacher")
    # Teacher + student blend (upper bound if we could ship both).
    def blend(name, parts):
        oof = sum(w * store.preds[m + "|oof"] for w, m in parts)
        test = sum(w * store.preds[m + "|test"] for w, m in parts)
        store.record(name, oof, test,
                     note="teacher+student blend (not shippable: "
                          "needs ProtT5 at inference)")
    student = "stack2-allship[svrE,svrP,hgb,svrEstruct,poolL3] blend-weights-opt"
    for w in (0.3, 0.5, 0.7):
        blend(f"teacher-student blend wT={w}",
              [(w, "teacher-svr[prott5+seq138] C=30 g=0.0005"),
               (1 - w, student)])


# -------------------------------------------------------------- distill
def _kmers(seq, k=3):
    return {seq[i:i + k] for i in range(len(seq) - k + 1)}


def pool_data(rows, store):
    """Unlabelled E. coli proteome pool for distillation.

    Pool = reference-proteome proteins with ProtT5 embeddings and
    sequences (UniProt UP000000625, CC BY 4.0) that are NOT in the
    eSOL dataset, minus any that cluster with the frozen test set
    under the split's similarity rule (3-mer Jaccard >= 0.12 and
    SequenceMatcher ratio >= 0.50 vs any test sequence). Student
    features (sequence138 + ESM-2 8M L6/L3 mean embeddings) are
    computed once and cached in data/cache/ (gitignored).
    """
    from difflib import SequenceMatcher
    cache = CACHE / "distill_pool.npz"
    if cache.exists():
        z = np.load(cache)
        return (list(z["ids"]), z["seq138"], z["phys2"], z["esm_l6"],
                z["esm_l3"], z["prott5"], int(z["n_excluded_test"]))
    _, pool_ids, pool_t5 = prott5_embeddings(rows)
    seqs = {}
    name = None
    for line in open(CACHE / "ecoli_proteome.fasta"):
        if line.startswith(">"):
            name = line.split("|")[1]
            seqs[name] = []
        else:
            seqs[name].append(line.strip())
    seqs = {k: "".join(v) for k, v in seqs.items()}
    test_seqs = [r["sequence"] for r, t in zip(rows, store.train)
                 if not t]
    test_kmers = [_kmers(s) for s in test_seqs]
    keep, excluded = [], 0
    for pid in pool_ids:
        seq = seqs.get(pid, "")
        if not seq or set(seq) - set("ACDEFGHIKLMNPQRSTVWY"):
            excluded += 1
            continue
        km = _kmers(seq)
        clash = False
        for ts, tk in zip(test_seqs, test_kmers):
            jac = len(km & tk) / max(1, len(km | tk))
            if jac >= 0.12 and SequenceMatcher(
                    None, seq, ts).ratio() >= 0.50:
                clash = True
                break
        if clash:
            excluded += 1
        else:
            keep.append(pid)
    print(f"pool: {len(pool_ids)} candidates, {excluded} excluded "
          f"(test-clustering/non-standard), {len(keep)} kept",
          flush=True)
    idx = [pool_ids.index(i) for i in keep]
    pool_t5 = pool_t5[idx]
    pseqs = [seqs[i] for i in keep]
    phys2 = np.array([physicochemical_features(s)
                      + extended_sequence_features(s) for s in pseqs])
    struct = np.array([structure_features(s) for s in pseqs])
    # ESM-2 8M embeddings for the pool (L6 + L3 mean pooling).
    import esm
    import torch
    torch.set_num_threads(2)
    model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
    model.eval()
    converter = alphabet.get_batch_converter()
    trunc = [s[:1022] for s in pseqs]
    order = sorted(range(len(trunc)), key=lambda i: len(trunc[i]))
    l6 = np.zeros((len(trunc), 320), dtype=np.float32)
    l3 = np.zeros((len(trunc), 320), dtype=np.float32)
    t0 = time.time()
    batch, btokens = [], 0

    def flush(batch):
        data = [(str(i), trunc[i]) for i in batch]
        _, _, tokens = converter(data)
        with torch.no_grad():
            out = model(tokens, repr_layers=[3, 6])["representations"]
        for k, i in enumerate(batch):
            L = len(trunc[i])
            l6[i] = out[6][k, 1:L + 1].numpy().mean(0)
            l3[i] = out[3][k, 1:L + 1].numpy().mean(0)

    for i in order:
        if batch and btokens + len(trunc[i]) > 8192:
            flush(batch)
            batch, btokens = [], 0
        batch.append(i)
        btokens += len(trunc[i]) + 2
    if batch:
        flush(batch)
    print(f"pool ESM embeddings in {time.time() - t0:.0f}s",
          flush=True)
    np.savez_compressed(cache, ids=np.array(keep),
                        seq138=np.hstack([phys2, struct]),
                        phys2=phys2, esm_l6=l6, esm_l3=l3,
                        prott5=pool_t5, n_excluded_test=excluded)
    return keep, np.hstack([phys2, struct]), phys2, l6, l3, pool_t5, excluded


def stage_distill(store: Store, rows):
    """Pseudo-label distillation: ProtT5 teacher -> shipped student.

    Clean CV: inside each GroupKFold fold the teacher (SVR on
    ProtT5+seq138, the best teacher config) is trained on fold-train
    true labels only, pseudo-labels the pool, and each student
    component trains on fold-train true labels (weight 1) + pool
    pseudo-labels (weight w). Validation fold is scored on true
    labels only. Final test model: teacher on all train, student on
    train + pseudo-labelled pool, scored once on frozen test.
    """
    y, train, groups = store.y, store.train, store.groups
    X_phys2, X_struct, emb8 = feature_matrices(rows)
    X_seq = np.hstack([X_phys2, X_struct])
    pooling = np.load(CACHE / "esm2_8m_pooling.npz")
    emb_l3 = pooling["L3-mean"]
    t5, _, _ = prott5_embeddings(rows)
    (pool_ids, p_seq, p_phys2, p_l6, p_l3, p_t5,
     n_excl) = pool_data(rows, store)
    print(f"distill pool n={len(pool_ids)} (excluded {n_excl})")
    teacher_X = np.hstack([t5, X_seq])
    pool_teacher_X = np.hstack([p_t5, p_seq])
    # Student component definitions: (key, make, X_all, X_pool)
    comps = [
        ("svrEstruct", make_svr(30, 0.0009),
         np.hstack([emb8, X_seq]), np.hstack([p_l6, p_seq])),
        ("svrL3", make_svr(30, 0.001),
         np.hstack([emb_l3, X_phys2]),
         np.hstack([p_l3, p_phys2])),
        ("hgbPhys2", make_hgb(), X_phys2, p_phys2),
        ("svrSeq", make_svr(20, 0.006), X_seq, p_seq),
        ("hgbSeq", make_hgb(), X_seq, p_seq),
    ]
    folds = list(GroupKFold(5).split(np.zeros(train.sum()),
                                     y[train], groups[train]))
    train_idx = np.where(train)[0]
    for w in (0.25, 0.5, 1.0, 2.0):
        oofs = {k: np.zeros(train.sum()) for k, *_ in comps}
        for tr_rel, va_rel in folds:
            tr, va = train_idx[tr_rel], train_idx[va_rel]
            teacher = make_svr(30, 0.0005)().fit(teacher_X[tr],
                                                 y[tr])
            pseudo = np.clip(teacher.predict(pool_teacher_X), 0, 100)
            for key, make, X, Xp in comps:
                m = make()
                Xtr = np.vstack([X[tr], Xp])
                ytr = np.concatenate([y[tr], pseudo])
                wtr = np.concatenate(
                    [np.ones(len(tr)), np.full(len(pseudo), w)])
                try:
                    m.fit(Xtr, ytr, svr__sample_weight=wtr)
                except (TypeError, ValueError):
                    m.fit(Xtr, ytr, sample_weight=wtr)
                oofs[key][va_rel] = m.predict(X[va])
        # Final models for test scoring.
        teacher = make_svr(30, 0.0005)().fit(teacher_X[train],
                                             y[train])
        pseudo = np.clip(teacher.predict(pool_teacher_X), 0, 100)
        tests = {}
        for key, make, X, Xp in comps:
            m = make()
            Xtr = np.vstack([X[train], Xp])
            ytr = np.concatenate([y[train], pseudo])
            wtr = np.concatenate(
                [np.ones(train.sum()), np.full(len(pseudo), w)])
            try:
                m.fit(Xtr, ytr, svr__sample_weight=wtr)
            except (TypeError, ValueError):
                m.fit(Xtr, ytr, sample_weight=wtr)
            tests[key] = m.predict(X[~train])
        note = (f"distilled from ProtT5-XL teacher; pool "
                f"n={len(pool_ids)} E. coli proteome, pseudo "
                f"weight {w}; teacher refit per fold")
        for key, *_ in comps:
            store.record(f"distill-{key} w={w}", oofs[key],
                         tests[key], note=note)
        store.record(
            f"distill-default w={w}",
            0.389 * oofs["svrEstruct"] + 0.368 * oofs["svrL3"]
            + 0.243 * oofs["hgbPhys2"],
            0.389 * tests["svrEstruct"] + 0.368 * tests["svrL3"]
            + 0.243 * tests["hgbPhys2"],
            note=note + "; v0.5 blend weights")
        store.record(
            f"distill-baseline w={w}",
            0.5 * oofs["svrSeq"] + 0.5 * oofs["hgbSeq"],
            0.5 * tests["svrSeq"] + 0.5 * tests["hgbSeq"],
            note=note + "; stdlib baseline form")


def stage_distill2(store: Store, rows):
    """Embedding-regression distillation.

    Student features -> ridge regression -> top-32 PCA components
    of the ProtT5 teacher embedding (fit on fold-train + pool,
    unsupervised; no test embeddings, no labels), trained on
    fold-train + unlabelled pool. Predicted teacher components are
    appended to student features for the SVR heads. At inference
    this is one small matrix multiply (458x32), no teacher needed.
    """
    y, train, groups = store.y, store.train, store.groups
    X_phys2, X_struct, emb8 = feature_matrices(rows)
    X_seq = np.hstack([X_phys2, X_struct])
    emb_l3 = np.load(CACHE / "esm2_8m_pooling.npz")["L3-mean"]
    t5, _, _ = prott5_embeddings(rows)
    (pool_ids, p_seq, p_phys2, p_l6, p_l3, p_t5,
     n_excl) = pool_data(rows, store)
    X_def = np.hstack([emb8, X_seq])
    p_def = np.hstack([p_l6, p_seq])
    folds = list(GroupKFold(5).split(np.zeros(train.sum()),
                                     y[train], groups[train]))
    train_idx = np.where(train)[0]

    def predicted_pca(tr_idx, X_all, X_pool, ncomp, alpha):
        pca = PCA(n_components=ncomp, random_state=0)
        pca.fit(np.vstack([t5[tr_idx], p_t5]))
        target_tr = pca.transform(t5[tr_idx])
        target_pool = pca.transform(p_t5)
        reg = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        reg.fit(np.vstack([X_all[tr_idx], X_pool]),
                np.vstack([target_tr, target_pool]))
        return reg.predict(X_all)

    for ncomp, alpha in ((16, 10.0), (32, 10.0), (32, 100.0),
                         (64, 10.0)):
        oof_def = np.zeros(train.sum())
        oof_base = np.zeros(train.sum())
        for tr_rel, va_rel in folds:
            tr, va = train_idx[tr_rel], train_idx[va_rel]
            pred_def = predicted_pca(tr, X_def, p_def, ncomp, alpha)
            m = make_svr(30, 0.0009)().fit(
                np.hstack([X_def[tr], pred_def[tr]]), y[tr])
            oof_def[va_rel] = m.predict(
                np.hstack([X_def[va], pred_def[va]]))
            pred_seq = predicted_pca(tr, X_seq, p_seq, ncomp, alpha)
            m2 = make_svr(20, 0.006)().fit(
                np.hstack([X_seq[tr], pred_seq[tr]]), y[tr])
            oof_base[va_rel] = m2.predict(
                np.hstack([X_seq[va], pred_seq[va]]))
        pred_def = predicted_pca(train_idx, X_def, p_def, ncomp,
                                 alpha)
        test_def = make_svr(30, 0.0009)().fit(
            np.hstack([X_def[train], pred_def[train]]),
            y[train]).predict(np.hstack([X_def[~train],
                                         pred_def[~train]]))
        pred_seq = predicted_pca(train_idx, X_seq, p_seq, ncomp,
                                 alpha)
        test_base = make_svr(20, 0.006)().fit(
            np.hstack([X_seq[train], pred_seq[train]]),
            y[train]).predict(np.hstack([X_seq[~train],
                                         pred_seq[~train]]))
        note = (f"embedding-regression distillation: predicted "
                f"ProtT5 PCA{ncomp} (ridge a={alpha:g}, fit on "
                f"train+pool n={len(pool_ids)}) appended")
        store.record(f"distill2-svrEstruct+predPCA{ncomp} a={alpha:g}",
                     oof_def, test_def, note=note)
        store.record(f"distill2-svrSeq+predPCA{ncomp} a={alpha:g}",
                     oof_base, test_base, note=note)
        # Blends with undistilled other components (cached OOF).
        def cached(name):
            return (store.preds[name + "|oof"],
                    store.preds[name + "|test"])
        l3_oof, l3_test = cached("svr[pool-L3-mean+phys2] C=30 g=0.001")             if "pool-svr[L3-mean+phys2] C=30 g=0.001|oof" in store.preds             else (None, None)
        if l3_oof is not None:
            r1 = np.load(CACHE / "experiment_preds.npz")
            hgb_oof = r1["hgb[phys2]|oof"]
            hgb_test = r1["hgb[phys2]|test"]
            store.record(
                f"distill2-default PCA{ncomp} a={alpha:g}",
                0.389 * oof_def + 0.368 * l3_oof
                + 0.243 * hgb_oof,
                0.389 * test_def + 0.368 * l3_test
                + 0.243 * hgb_test, note=note)


def big_pool_data(rows, store, n_pool=20000, n_esm=8000, seed=42):
    """Larger distillation pool: reviewed bacterial Swiss-Prot.

    Sequences: UniProt REST stream reviewed:true AND
    taxonomy_id:2 (321,101 proteins, CC BY 4.0), cached as
    data/cache/sprot_bacteria.fasta. Teacher embeddings: UniProt
    precomputed ProtT5-XL per-protein for all Swiss-Prot
    (uniprot_sprot/per-protein.h5, ~1.39 GB), cached. Sample:
    deterministic RNG, length 50-1000, standard residues, not in
    eSOL, exact-sequence deduplicated, and excluding anything
    clustering with the frozen test set (3-mer Jaccard >= 0.12
    and SequenceMatcher >= 0.50, via inverted 3-mer index).
    ESM-2 8M student embeddings computed for the first n_esm.
    """
    from collections import Counter, defaultdict
    from difflib import SequenceMatcher
    cache = CACHE / "distill_bigpool.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    seqs, name = {}, None
    for line in open(CACHE / "sprot_bacteria.fasta"):
        if line.startswith(">"):
            name = line.split("|")[1]
            seqs[name] = []
        else:
            seqs[name].append(line.strip())
    seqs = {k: "".join(v) for k, v in seqs.items()}
    esol_ids = {r["uniprot"] for r in rows}
    esol_seqs = {r["sequence"] for r in rows}
    cand = [i for i, s in seqs.items()
            if i not in esol_ids and s not in esol_seqs
            and 50 <= len(s) <= 1000
            and not set(s) - set("ACDEFGHIKLMNPQRSTVWY")]
    rng = np.random.default_rng(seed)
    rng.shuffle(cand)
    # Test-cluster exclusion via inverted 3-mer index.
    test_seqs = [r["sequence"] for r, t in zip(rows, store.train)
                 if not t]
    test_kmers = [_kmers(s) for s in test_seqs]
    index = defaultdict(list)
    for ti, tk in enumerate(test_kmers):
        for km in tk:
            index[km].append(ti)
    keep, excluded = [], 0
    seen_seqs = set()
    for pid in cand:
        if len(keep) >= n_pool:
            break
        seq = seqs[pid]
        if seq in seen_seqs:
            continue
        km = _kmers(seq)
        counts = Counter()
        for k in km:
            counts.update(index.get(k, ()))
        clash = False
        for ti, shared in counts.items():
            jac = shared / (len(km) + len(test_kmers[ti]) - shared)
            if jac >= 0.12 and SequenceMatcher(
                    None, seq, test_seqs[ti]).ratio() >= 0.50:
                clash = True
                break
        if clash:
            excluded += 1
            continue
        seen_seqs.add(seq)
        keep.append(pid)
    print(f"big pool: {len(cand)} candidates, {excluded} excluded "
          f"(test-clustering), kept {len(keep)}", flush=True)
    import h5py
    with h5py.File(CACHE / "prott5_sprot_per-protein.h5") as f:
        have = [i for i in keep if i in f]
        print(f"teacher embeddings available for {len(have)}/"
              f"{len(keep)}", flush=True)
        keep = have
        p_t5 = np.array([f[i][:] for i in keep], dtype=np.float64)
    pseqs = [seqs[i] for i in keep]
    phys2 = np.array([physicochemical_features(s)
                      + extended_sequence_features(s) for s in pseqs])
    struct = np.array([structure_features(s) for s in pseqs])
    # ESM-2 8M embeddings for first n_esm pool proteins.
    import esm
    import torch
    torch.set_num_threads(2)
    model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
    model.eval()
    converter = alphabet.get_batch_converter()
    sub = pseqs[:n_esm]
    order = sorted(range(len(sub)), key=lambda i: len(sub[i]))
    l6 = np.zeros((len(sub), 320), dtype=np.float32)
    l3 = np.zeros((len(sub), 320), dtype=np.float32)
    t0 = time.time()
    batch, btokens, done = [], 0, 0

    def flush(batch):
        data = [(str(i), sub[i]) for i in batch]
        _, _, tokens = converter(data)
        with torch.no_grad():
            out = model(tokens, repr_layers=[3, 6])["representations"]
        for k, i in enumerate(batch):
            L = len(sub[i])
            l6[i] = out[6][k, 1:L + 1].numpy().mean(0)
            l3[i] = out[3][k, 1:L + 1].numpy().mean(0)

    for i in order:
        if batch and btokens + len(sub[i]) > 8192:
            flush(batch)
            done += len(batch)
            if done % 2000 < len(batch):
                print(f"big pool ESM {done}/{len(sub)} "
                      f"({time.time() - t0:.0f}s)", flush=True)
            batch, btokens = [], 0
        batch.append(i)
        btokens += len(sub[i]) + 2
    if batch:
        flush(batch)
    print(f"big pool ESM embeddings in {time.time() - t0:.0f}s",
          flush=True)
    out = dict(ids=np.array(keep), seq138=np.hstack([phys2, struct]),
               phys2=phys2, prott5=p_t5, esm_l6=l6, esm_l3=l3,
               n_excluded_test=np.array(excluded),
               n_candidates=np.array(len(cand)))
    np.savez_compressed(cache, **out)
    return out


def stage_distill3(store: Store, rows):
    """Distillation with the 20k bacterial pool.

    (a) Pseudo-labels into seq-only student components (baseline
    form + hgbPhys2), weights 0.1/0.25/0.5 -- teacher refit per
    fold, as in stage_distill.
    (b) Embedding regression (predicted ProtT5 PCA32) trained on
    train + 8k ESM-embedded pool subset, appended to svrEstruct.
    """
    y, train, groups = store.y, store.train, store.groups
    X_phys2, X_struct, emb8 = feature_matrices(rows)
    X_seq = np.hstack([X_phys2, X_struct])
    t5, _, _ = prott5_embeddings(rows)
    pool = big_pool_data(rows, store)
    p_seq, p_phys2, p_t5 = pool["seq138"], pool["phys2"], pool["prott5"]
    print(f"big pool n={len(p_seq)} esm subset "
          f"{len(pool['esm_l6'])}")
    teacher_X = np.hstack([t5, X_seq])
    pool_teacher_X = np.hstack([p_t5, p_seq])
    comps = [("svrSeq", make_svr(20, 0.006), X_seq, p_seq),
             ("hgbSeq", make_hgb(), X_seq, p_seq),
             ("hgbPhys2", make_hgb(), X_phys2, p_phys2)]
    folds = list(GroupKFold(5).split(np.zeros(train.sum()),
                                     y[train], groups[train]))
    train_idx = np.where(train)[0]
    for w in (0.1, 0.25, 0.5):
        oofs = {k: np.zeros(train.sum()) for k, *_ in comps}
        for tr_rel, va_rel in folds:
            tr, va = train_idx[tr_rel], train_idx[va_rel]
            teacher = make_svr(30, 0.0005)().fit(teacher_X[tr],
                                                 y[tr])
            pseudo = np.clip(teacher.predict(pool_teacher_X), 0, 100)
            for key, make, X, Xp in comps:
                m = make()
                Xtr = np.vstack([X[tr], Xp])
                ytr = np.concatenate([y[tr], pseudo])
                wtr = np.concatenate(
                    [np.ones(len(tr)), np.full(len(pseudo), w)])
                try:
                    m.fit(Xtr, ytr, svr__sample_weight=wtr)
                except (TypeError, ValueError):
                    m.fit(Xtr, ytr, sample_weight=wtr)
                oofs[key][va_rel] = m.predict(X[va])
        teacher = make_svr(30, 0.0005)().fit(teacher_X[train],
                                             y[train])
        pseudo = np.clip(teacher.predict(pool_teacher_X), 0, 100)
        tests = {}
        for key, make, X, Xp in comps:
            m = make()
            Xtr = np.vstack([X[train], Xp])
            ytr = np.concatenate([y[train], pseudo])
            wtr = np.concatenate(
                [np.ones(train.sum()), np.full(len(pseudo), w)])
            try:
                m.fit(Xtr, ytr, svr__sample_weight=wtr)
            except (TypeError, ValueError):
                m.fit(Xtr, ytr, sample_weight=wtr)
            tests[key] = m.predict(X[~train])
        note = (f"big-pool distillation (20k reviewed bacterial "
                f"Swiss-Prot), pseudo weight {w}, teacher refit "
                f"per fold")
        for key, *_ in comps:
            store.record(f"distill3-{key} w={w}", oofs[key],
                         tests[key], note=note)
        store.record(f"distill3-baseline w={w}",
                     0.5 * oofs["svrSeq"] + 0.5 * oofs["hgbSeq"],
                     0.5 * tests["svrSeq"] + 0.5 * tests["hgbSeq"],
                     note=note)
    # (b) embedding regression with big pool (ESM subset).
    n_esm = len(pool["esm_l6"])
    X_def = np.hstack([emb8, X_seq])
    p_def = np.hstack([pool["esm_l6"], p_seq[:n_esm]])
    for ncomp in (32, 64):
        oof = np.zeros(train.sum())
        for tr_rel, va_rel in folds:
            tr, va = train_idx[tr_rel], train_idx[va_rel]
            pca = PCA(n_components=ncomp, random_state=0)
            pca.fit(np.vstack([t5[tr], p_t5[:n_esm]]))
            reg = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
            reg.fit(np.vstack([X_def[tr], p_def]),
                    np.vstack([pca.transform(t5[tr]),
                               pca.transform(p_t5[:n_esm])]))
            pred = reg.predict(X_def)
            m = make_svr(30, 0.0009)().fit(
                np.hstack([X_def[tr], pred[tr]]), y[tr])
            oof[va_rel] = m.predict(np.hstack([X_def[va],
                                               pred[va]]))
        pca = PCA(n_components=ncomp, random_state=0)
        pca.fit(np.vstack([t5[train], p_t5[:n_esm]]))
        reg = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        reg.fit(np.vstack([X_def[train], p_def]),
                np.vstack([pca.transform(t5[train]),
                           pca.transform(p_t5[:n_esm])]))
        pred = reg.predict(X_def)
        test = make_svr(30, 0.0009)().fit(
            np.hstack([X_def[train], pred[train]]),
            y[train]).predict(np.hstack([X_def[~train],
                                         pred[~train]]))
        note = (f"big-pool embedding-regression distillation: "
                f"predicted ProtT5 PCA{ncomp}, ridge fit on "
                f"train+{n_esm} pool")
        store.record(f"distill3-svrEstruct+predPCA{ncomp}", oof,
                     test, note=note)
        r1 = np.load(CACHE / "experiment_preds.npz")
        store.record(
            f"distill3-default PCA{ncomp}",
            0.389 * oof
            + 0.368 * store.preds["svr[pool-L3-mean+phys2] C=30 g=0.001|oof"]
            + 0.243 * r1["hgb[phys2]|oof"],
            0.389 * test
            + 0.368 * store.preds["svr[pool-L3-mean+phys2] C=30 g=0.001|test"]
            + 0.243 * r1["hgb[phys2]|test"], note=note)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["stack", "stack2", "features", "bagging", "pooling",
                             "finetune", "teacher", "distill", "distill2", "distill3"])
    args = ap.parse_args()
    rows, y, train, groups = load()
    store = Store(y, train, groups)
    t0 = time.time()
    if args.stage == "stack":
        stage_stack(store)
    elif args.stage == "stack2":
        stage_stack2(store)
    elif args.stage == "features":
        stage_features(store, rows)
    elif args.stage == "bagging":
        stage_bagging(store, rows)
    elif args.stage == "pooling":
        stage_pooling(store, rows)
    elif args.stage == "finetune":
        stage_finetune(store, rows)
    elif args.stage == "teacher":
        stage_teacher(store, rows)
    elif args.stage == "distill":
        stage_distill(store, rows)
    elif args.stage == "distill2":
        stage_distill2(store, rows)
    elif args.stage == "distill3":
        stage_distill3(store, rows)
    else:
        raise SystemExit(f"stage {args.stage} not implemented yet")
    print(f"stage {args.stage} done in {time.time()-t0:.0f}s; "
          f"reference CV MAE default {REF['default_cv_mae']} / "
          f"baseline {REF['baseline_cv_mae']}")


if __name__ == "__main__":
    main()
