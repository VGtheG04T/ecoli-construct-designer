"""Build v0.7 artefacts: uncertainty intervals + nearest index.

Uncertainty: conformal-style 80% intervals. For each shipped model,
half-widths are the 80% conformal quantile of |residual| on train
out-of-fold predictions, by predicted-value band (0-20/.../80-100).
Empirical coverage is then measured once on the frozen test set.
Default/baseline OOF+test predictions come from the cached round-2
experiment predictions; the ESM-only ridge OOF is recomputed here
from cached ESM-2 8M embeddings (GroupKFold by cluster, alpha=100,
matching scripts/train_solubility.py).

Nearest index: eSOL train proteins (gene, b-number, UniProt,
measured solubility, sequence 5-bit packed + base64). Labels:
eSOL (Niwa et al., LSDB Archive, CC BY-SA 2.1 JP); sequences via
UniProtKB (CC BY 4.0). Attribution is in the artefact and README.

Requires numpy/scikit-learn (the [solubility] extra) and data/.
Writes ecoli_construct/models/uncertainty.json,
ecoli_construct/models/nearest_index.json and
results/uncertainty_calibration.json.
"""
from __future__ import annotations

import base64
import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BANDS = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 101)]
AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"


def conformal_half_width(resid_abs: np.ndarray, level=0.8) -> float:
    n = len(resid_abs)
    q = min(1.0, math.ceil((n + 1) * level) / n)
    return float(np.quantile(resid_abs, q, method="higher"))


def calibrate(y_tr, p_tr, y_te, p_te):
    widths, bands = [], []
    for lo, hi in BANDS:
        m = (p_tr >= lo) & (p_tr < hi)
        w = conformal_half_width(np.abs(y_tr[m] - p_tr[m]))
        widths.append(round(w, 1))
        mt = (p_te >= lo) & (p_te < hi)
        bands.append({
            "predicted_band": [lo, min(hi, 100)],
            "train_n": int(m.sum()),
            "half_width_points": round(w, 1),
            "test_n": int(mt.sum()),
            "test_coverage": round(
                float(np.mean(np.abs(y_te[mt] - p_te[mt]) <= w)), 3)
            if mt.sum() else None,
        })
    w_te = np.array([widths[min(4, int(p // 20))] for p in p_te])
    return widths, {
        "bands": bands,
        "test_coverage_overall": round(
            float(np.mean(np.abs(y_te - p_te) <= w_te)), 3),
        "test_mean_interval_width_points": round(
            float(2 * w_te.mean()), 1),
    }


def pack_sequence(seq: str) -> str:
    bits = 0
    out = bytearray()
    nbits = 0
    for aa in seq:
        bits = (bits << 5) | AA_ORDER.index(aa)
        nbits += 5
        while nbits >= 8:
            nbits -= 8
            out.append((bits >> nbits) & 0xFF)
    if nbits:
        out.append((bits << (8 - nbits)) & 0xFF)
    return base64.b64encode(bytes(out)).decode()


def main():
    rows = list(csv.DictReader(
        open(ROOT / "data/processed/esol_dataset.csv")))
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    y_tr = np.array([float(r["solubility_percent"]) for r in train])
    y_te = np.array([float(r["solubility_percent"]) for r in test])
    cache = np.load(ROOT / "data/cache/experiment_preds_r2.npz")
    preds = {
        "esm+phys": (np.clip(cache["distill3-default-hgb w=0.1|oof"],
                             0, 100),
                     np.clip(cache["distill3-default-hgb w=0.1|test"],
                             0, 100)),
        "baseline": (np.clip(
            cache["distill3-baseline-hgb-only w=0.1|oof"], 0, 100),
            np.clip(cache["distill3-baseline-hgb-only w=0.1|test"],
                    0, 100)),
    }
    # ESM-only ridge OOF from cached embeddings.
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    emb = np.load(ROOT / "data/cache/esm2_8m_embeddings.npz")["emb"]
    tr_idx = [i for i, r in enumerate(rows) if r["split"] == "train"]
    te_idx = [i for i, r in enumerate(rows) if r["split"] == "test"]
    groups = np.array([int(r["cluster"]) for r in train])
    oof = np.zeros(len(train))
    for tr, va in GroupKFold(5).split(emb[tr_idx], y_tr, groups):
        m = make_pipeline(StandardScaler(), Ridge(alpha=100))
        m.fit(emb[tr_idx][tr], y_tr[tr])
        oof[va] = m.predict(emb[tr_idx][va])
    m = make_pipeline(StandardScaler(), Ridge(alpha=100))
    m.fit(emb[tr_idx], y_tr)
    preds["esm"] = (np.clip(oof, 0, 100),
                    np.clip(m.predict(emb[te_idx]), 0, 100))

    uncertainty = {
        "method": "conformal-style 80% interval: half-width = 80% "
                  "conformal quantile of |residual| on train "
                  "out-of-fold predictions, by predicted-value band",
        "level": 0.8,
        "bands": [[lo, min(hi, 100)] for lo, hi in BANDS],
        "models": {},
    }
    report = {"level": 0.8, "models": {}}
    for name, (p_tr, p_te) in preds.items():
        widths, detail = calibrate(y_tr, p_tr, y_te, p_te)
        uncertainty["models"][name] = {
            "half_widths_points": widths,
            "test_coverage": detail["test_coverage_overall"],
        }
        report["models"][name] = detail
        print(name, widths, detail["test_coverage_overall"])
    (ROOT / "ecoli_construct/models/uncertainty.json").write_text(
        json.dumps(uncertainty, indent=2) + "\n")
    (ROOT / "results/uncertainty_calibration.json").write_text(
        json.dumps(report, indent=2) + "\n")

    index = {
        "source": "eSOL train split (Niwa et al., PNAS 2009; LSDB "
                  "Archive, CC BY-SA 2.1 JP) labels; sequences via "
                  "UniProtKB (CC BY 4.0)",
        "aa_order": AA_ORDER,
        "encoding": "5 bits per residue, base64",
        "proteins": [{
            "gene": r["gene"], "b_number": r["b_number"],
            "uniprot": r["uniprot"],
            "measured_soluble_percent":
                float(r["solubility_percent"]),
            "length_aa": len(r["sequence"]),
            "sequence_packed": pack_sequence(r["sequence"]),
        } for r in train],
    }
    dest = ROOT / "ecoli_construct/models/nearest_index.json"
    dest.write_text(json.dumps(index) + "\n")
    print("nearest index", len(train), "proteins,",
          dest.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
