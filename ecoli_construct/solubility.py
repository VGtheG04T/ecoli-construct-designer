"""Solubility prediction (optional ML extra; base tool stays stdlib-only).

Trained on eSOL (Niwa et al., PNAS 2009): solubilities of E. coli K-12
proteins translated in a chaperone-free cell-free (PURE) system.
See MODEL_CARD.md for data, split, metrics and limitations.

Two ridge models are shipped as JSON weights in
``ecoli_construct/models/``:
- ``esm`` / ``esm+phys``: frozen ESM-2 8M mean-pooled embedding
  (optionally + physicochemical features) -> ridge. Needs the
  optional ``[solubility]`` extra (torch + fair-esm); weights download
  (~30 MB) on first use.
- ``baseline``: amino-acid composition + physicochemical features ->
  ridge, implemented here in pure stdlib, so it runs anywhere.

``auto`` (default) uses whichever model performed best on the held-out
test set, falling back to the baseline if torch/esm is unavailable.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from .core import clean_protein, isoelectric_point, molecular_weight

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
# Kyte-Doolittle hydropathy.
HYDROPATHY = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5,
    "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9,
    "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
    "Y": -1.3, "V": 4.2,
}
FEATURE_NAMES = (
    [f"aac_{a}" for a in AA_ORDER]
    + ["log_length", "mw_kda", "pi", "gravy", "charge_per_residue_ph7",
       "frac_charged", "frac_polar", "frac_hydrophobic", "frac_aromatic",
       "frac_proline_glycine", "abs_pi_minus_7"]
)

CAVEATS = [
    "Trained on E. coli K-12 proteins measured in a chaperone-free "
    "cell-free translation system (eSOL, Niwa et al. 2009) - not on "
    "recombinant expression in living cells.",
    "A risk indicator for triage, not a guarantee for your construct, "
    "host strain, induction conditions, tag, or fusion partner.",
    "No wet-lab validation of this predictor has been done.",
    "Proteins very unlike E. coli cytosolic proteins (e.g. membrane "
    "proteins, disulfide-rich secreted proteins) are out of scope and "
    "the score may be meaningless for them.",
]

_MODELS_DIR = Path(__file__).resolve().parent / "models"


def physicochemical_features(protein: str) -> list[float]:
    """AAC + physicochemical features, in FEATURE_NAMES order."""
    seq = clean_protein(protein)
    n = len(seq)
    counts = {a: seq.count(a) / n for a in AA_ORDER}
    # Approximate net charge at pH 7 (His partially protonated).
    charge = (seq.count("K") + seq.count("R") + 0.1 * seq.count("H")
              - seq.count("D") - seq.count("E")) / n
    pi = isoelectric_point(seq)
    feats = [counts[a] for a in AA_ORDER] + [
        math.log(n),
        molecular_weight(seq) / 1000.0,
        pi,
        sum(HYDROPATHY[a] for a in seq) / n,
        charge,
        sum(counts[a] for a in "DEKRH"),
        sum(counts[a] for a in "STNQ"),
        sum(counts[a] for a in "AILMFWV"),
        sum(counts[a] for a in "FWY"),
        counts["P"] + counts["G"],
        abs(pi - 7.0),
    ]
    assert len(feats) == len(FEATURE_NAMES)
    return feats


def risk_band(score_percent: float) -> tuple[str, str]:
    """Plain-language band for a predicted soluble percentage."""
    if score_percent >= 70:
        return "lower risk", "most of the protein predicted soluble"
    if score_percent >= 40:
        return "moderate risk", "a substantial fraction may aggregate; " \
            "consider lower induction temperature / weaker induction"
    if score_percent >= 15:
        return "high risk", "mostly insoluble predicted; consider a " \
            "solubility tag, chaperone co-expression, or refolding plan"
    return "very high risk", "almost fully insoluble predicted in this " \
        "system; redesign (truncation/tag/host) before ordering"


def _load_artefact(name: str) -> dict:
    path = _MODELS_DIR / f"solubility_{name}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"model artefact {path} missing; retrain with "
            "scripts/train_solubility.py (see MODEL_CARD.md)")
    return json.loads(path.read_text())


def _ridge_predict(artefact: dict, features: list[float]) -> float:
    mean, scale = artefact["feature_mean"], artefact["feature_scale"]
    weights, intercept = artefact["weights"], artefact["intercept"]
    if len(features) != len(weights):
        raise ValueError(f"expected {len(weights)} features, "
                         f"got {len(features)}")
    raw = intercept + sum(
        w * (x - m) / s for w, x, m, s in zip(weights, features, mean, scale))
    return max(0.0, min(100.0, raw))


def esm_embedding(protein: str) -> list[float]:
    """Mean-pooled frozen ESM-2 8M embedding (optional extra).

    Sequences longer than 1022 aa are truncated for the embedding;
    the caller is told via the result dict.
    """
    try:
        import esm
        import torch
    except ImportError as exc:
        raise ImportError(
            "ESM model needs the optional extra: "
            "pip install 'ecoli-construct-designer[solubility]' "
            "(torch + fair-esm), or use --solubility-model baseline"
        ) from exc
    seq = clean_protein(protein)[:1022]
    model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
    model.eval()
    batch = alphabet.get_batch_converter()([("query", seq)])[2]
    with torch.no_grad():
        reps = model(batch, repr_layers=[6])["representations"][6]
    # Mean over residues, excluding BOS/EOS tokens.
    return reps[0, 1:len(seq) + 1].mean(0).tolist()


def predict_solubility(protein: str, model: str = "auto",
                       embedding_fn=None) -> dict:
    """Predict soluble percentage. ``embedding_fn`` is injectable for tests."""
    seq = clean_protein(protein)
    warnings: list[str] = []
    if len(seq) > 1022:
        warnings.append("sequence >1022 aa: ESM embedding uses the first "
                        "1022 residues; training proteins were mostly "
                        "shorter, so treat the score with extra caution")
    if len(seq) < 30:
        warnings.append("very short sequence: outside the training "
                        "length range, score is unreliable")

    chosen = model
    if chosen == "auto":
        chosen = _load_artefact("default")["model"]
    if chosen in ("esm", "esm+phys"):
        try:
            emb = list((embedding_fn or esm_embedding)(seq))
            if chosen == "esm+phys":
                emb = emb + physicochemical_features(seq)
            score = _ridge_predict(_load_artefact(chosen), emb)
        except ImportError:
            if model != "auto":
                raise
            warnings.append("torch/fair-esm not installed; fell back to "
                            "the physicochemical baseline model")
            chosen = "baseline"
            score = _ridge_predict(_load_artefact("baseline"),
                                   physicochemical_features(seq))
    elif chosen == "baseline":
        score = _ridge_predict(_load_artefact("baseline"),
                               physicochemical_features(seq))
    else:
        raise ValueError("model must be auto, esm, esm+phys or baseline")

    band, advice = risk_band(score)
    return {
        "predicted_soluble_percent": round(score, 1),
        "risk_band": band,
        "advice": advice,
        "model_used": chosen,
        "length_aa": len(seq),
        "warnings": warnings,
        "caveats": CAVEATS,
    }
