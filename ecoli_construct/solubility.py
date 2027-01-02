"""Solubility prediction (optional ML extra; base tool stays stdlib-only).

Trained on eSOL (Niwa et al., PNAS 2009): solubilities of E. coli K-12
proteins translated in a chaperone-free cell-free (PURE) system.
See MODEL_CARD.md for data, split, metrics and limitations.

Shipped models are JSON artefacts in ``ecoli_construct/models/``,
selected by train-split GroupKFold CV (see
results/solubility_experiments.json for every candidate tried):
- ``esm+phys`` (default): ensemble of RBF-kernel SVR on a frozen
  ESM-2 8M mean-pooled embedding + 103 sequence/physicochemical
  features, and gradient boosting on the sequence features. Needs
  the optional ``[solubility]`` extra (torch + fair-esm) for the
  embedding; weights download (~30 MB) on first use.
- ``esm``: ridge on the ESM-2 embedding alone.
- ``baseline``: ensemble of RBF-SVR + gradient boosting on the 103
  sequence features only, implemented here in pure stdlib, so it
  runs anywhere with no ML dependencies.

``auto`` uses the default model, falling back to the baseline if
torch/fair-esm is unavailable.
"""
from __future__ import annotations

import base64
import json
import math
import struct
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

# Residue classes partitioning the 20 amino acids, for grouped
# dipeptide composition features.
AA_CLASSES = ("AILMV", "FWY", "STNQ", "KRH", "DE", "CGP")
_CLASS_OF = {a: i for i, cls in enumerate(AA_CLASSES) for a in cls}

EXTENDED_FEATURE_NAMES = (
    [f"dipep_class_{i}{j}" for i in range(6) for j in range(6)]
    + [
        "log_length_sq", "sqrt_length", "aac_entropy", "max_aac",
        "frac_beta_prone", "frac_disorder_promoting",
        "frac_order_promoting", "uversky_margin",
        "kd_window9_max", "kd_window9_frac_gt1",
        "kd_window19_max", "kd_window19_frac_gt05", "kd_window5_max",
        "log_longest_hydrophobic_run", "frac_in_hydrophobic_runs5",
        "charge_window11_max", "charge_window11_min",
        "charge_window11_frac_abs_gt03",
        "kd_autocorr_lag1", "kd_autocorr_lag4",
        "charge_autocorr_lag1", "charge_autocorr_lag4",
        "nterm10_kd", "nterm10_charge", "nterm30_kd",
        "nterm30_frac_hydrophobic", "cterm10_kd", "cterm10_charge",
        "cterm30_kd", "cterm30_frac_hydrophobic",
        "max_dipeptide_frac", "frac_in_homopolymer_runs3",
        "frac_tiny", "frac_small", "log1p_cys_count",
        "net_charge_per_sqrt_length",
    ]
)


def _window_means(values: list[float], width: int) -> list[float]:
    if len(values) <= width:
        return [sum(values) / len(values)]
    out = []
    running = sum(values[:width])
    out.append(running / width)
    for i in range(width, len(values)):
        running += values[i] - values[i - width]
        out.append(running / width)
    return out


def _autocorr(values: list[float], lag: int) -> float:
    if len(values) <= lag:
        return 0.0
    mean = sum(values) / len(values)
    denom = sum((v - mean) ** 2 for v in values)
    if denom == 0:
        return 0.0
    return (sum((values[i] - mean) * (values[i + lag] - mean)
                for i in range(len(values) - lag)) / denom)


def _longest_run(seq: str, members: str) -> int:
    best = run = 0
    for a in seq:
        run = run + 1 if a in members else 0
        best = max(best, run)
    return best


def _frac_in_runs(seq: str, members: str, min_run: int) -> float:
    total = run = 0
    for a in seq + " ":
        if a in members:
            run += 1
        else:
            if run >= min_run:
                total += run
            run = 0
    return total / len(seq)


def extended_sequence_features(protein: str) -> list[float]:
    """Richer sequence features (stdlib only), EXTENDED_FEATURE_NAMES order.

    Grouped dipeptide composition, hydropathy/charge patterning along
    the sequence, aggregation/disorder proxies and termini composition.
    These supplement (not replace) physicochemical_features().
    """
    seq = clean_protein(protein)
    n = len(seq)
    counts = {a: seq.count(a) / n for a in AA_ORDER}
    kd = [HYDROPATHY[a] for a in seq]
    charge_vals = [
        1.0 if a in "KR" else 0.1 if a == "H" else -1.0 if a in "DE"
        else 0.0 for a in seq
    ]
    # Grouped dipeptide composition.
    dipep = [0.0] * 36
    for a, b in zip(seq, seq[1:]):
        dipep[_CLASS_OF[a] * 6 + _CLASS_OF[b]] += 1.0
    if n > 1:
        dipep = [d / (n - 1) for d in dipep]
    # Full dipeptide max (low-complexity proxy).
    full_dipep: dict[str, int] = {}
    for a, b in zip(seq, seq[1:]):
        full_dipep[a + b] = full_dipep.get(a + b, 0) + 1
    max_dipep = max(full_dipep.values()) / (n - 1) if n > 1 else 0.0
    homopolymer = 0
    run = 1
    for a, b in zip(seq, seq[1:] + " "):
        if a == b:
            run += 1
        else:
            if run >= 3:
                homopolymer += run
            run = 1

    entropy = -sum(p * math.log(p) for p in counts.values() if p > 0)
    mean_kd_norm = (sum(kd) / n + 4.5) / 9.0
    net_charge = sum(charge_vals) / n
    # Uversky charge-hydropathy disorder boundary margin (>0: disordered).
    uversky = 2.785 * mean_kd_norm - abs(net_charge) - 1.151
    w9 = _window_means(kd, 9)
    w19 = _window_means(kd, 19)
    w5 = _window_means(kd, 5)
    cw11 = _window_means(charge_vals, 11)

    def term(s: str) -> tuple[float, float, float]:
        return (
            sum(HYDROPATHY[a] for a in s) / len(s),
            sum(1.0 if a in "KR" else 0.1 if a == "H"
                else -1.0 if a in "DE" else 0.0 for a in s) / len(s),
            sum(1 for a in s if a in "AILMFWV") / len(s),
        )

    n10_kd, n10_ch, _ = term(seq[:10])
    n30_kd, _, n30_h = term(seq[:30])
    c10_kd, c10_ch, _ = term(seq[-10:])
    c30_kd, _, c30_h = term(seq[-30:])

    feats = dipep + [
        math.log(n) ** 2,
        math.sqrt(n),
        entropy,
        max(counts.values()),
        sum(counts[a] for a in "VILFYWT"),
        sum(counts[a] for a in "APESQKG"),
        sum(counts[a] for a in "WCFIYVL"),
        uversky,
        max(w9),
        sum(1 for v in w9 if v > 1.0) / len(w9),
        max(w19),
        sum(1 for v in w19 if v > 0.5) / len(w19),
        max(w5),
        math.log1p(_longest_run(seq, "AILMFWV")),
        _frac_in_runs(seq, "AILMFWV", 5),
        max(cw11),
        min(cw11),
        sum(1 for v in cw11 if abs(v) > 0.3) / len(cw11),
        _autocorr(kd, 1),
        _autocorr(kd, 4),
        _autocorr(charge_vals, 1),
        _autocorr(charge_vals, 4),
        n10_kd, n10_ch, n30_kd, n30_h,
        c10_kd, c10_ch, c30_kd, c30_h,
        max_dipep,
        homopolymer / n,
        sum(counts[a] for a in "AGST"),
        sum(counts[a] for a in "AGSTCDNPV"),
        math.log1p(seq.count("C")),
        sum(charge_vals) / math.sqrt(n),
    ]
    assert len(feats) == len(EXTENDED_FEATURE_NAMES), (
        len(feats), len(EXTENDED_FEATURE_NAMES))
    return feats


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


def _clip(score: float) -> float:
    return max(0.0, min(100.0, score))


def _ridge_predict(artefact: dict, features: list[float]) -> float:
    mean, scale = artefact["feature_mean"], artefact["feature_scale"]
    weights, intercept = artefact["weights"], artefact["intercept"]
    if len(features) != len(weights):
        raise ValueError(f"expected {len(weights)} features, "
                         f"got {len(features)}")
    raw = intercept + sum(
        w * (x - m) / s for w, x, m, s in zip(weights, features, mean, scale))
    return _clip(raw)


def _hgb_predict(artefact: dict, features: list[float]) -> float:
    """Gradient-boosting trees exported to JSON; stdlib traversal.

    Each tree is a list of nodes [feature, threshold, left, right,
    value]; feature == -1 marks a leaf (value is the leaf output,
    learning rate already applied by scikit-learn).
    """
    total = float(artefact["baseline_prediction"])
    for tree in artefact["trees"]:
        node = tree[0]
        while node[0] != -1:
            node = tree[node[2] if features[node[0]] <= node[1] else node[3]]
        total += node[4]
    return _clip(total)


def _svr_predict(artefact: dict, features: list[float]) -> float:
    """RBF-kernel SVR exported to JSON; stdlib inference.

    Support vectors are stored in standardised feature space, so the
    query is standardised first, then
    sum_i dual_coef_i * exp(-gamma * ||x - sv_i||^2) + intercept.
    """
    mean, scale = artefact["feature_mean"], artefact["feature_scale"]
    if len(features) != len(mean):
        raise ValueError(f"expected {len(mean)} features, "
                         f"got {len(features)}")
    x = [(v - m) / s for v, m, s in zip(features, mean, scale)]
    gamma = float(artefact["gamma"])
    total = float(artefact["intercept"])
    if "support_vectors_b64" in artefact:
        # float16 little-endian, row-major (n_support, n_features);
        # keeps the JSON artefact ~4x smaller than plain numbers.
        n_sv, n_feat = artefact["support_vector_shape"]
        flat = struct.unpack(
            f"<{n_sv * n_feat}e",
            base64.b64decode(artefact["support_vectors_b64"]))
        support = [flat[i * n_feat:(i + 1) * n_feat]
                   for i in range(n_sv)]
    else:
        support = artefact["support_vectors"]
    for coef, sv in zip(artefact["dual_coef"], support):
        dist2 = sum((a - b) ** 2 for a, b in zip(x, sv))
        total += coef * math.exp(-gamma * dist2)
    return _clip(total)


# ESM-2 variants: artefact "esm_size" -> (fair-esm loader, layer, dim).
ESM_VARIANTS = {
    "8m": ("esm2_t6_8M_UR50D", 6, 320),
    "35m": ("esm2_t12_35M_UR50D", 12, 480),
    "150m": ("esm2_t30_150M_UR50D", 30, 640),
}


def esm_embedding(protein: str, size: str = "8m") -> list[float]:
    """Mean-pooled frozen ESM-2 embedding (optional extra).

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
    loader, layer, _dim = ESM_VARIANTS[size]
    seq = clean_protein(protein)[:1022]
    model, alphabet = getattr(esm.pretrained, loader)()
    model.eval()
    batch = alphabet.get_batch_converter()([("query", seq)])[2]
    with torch.no_grad():
        reps = model(batch, repr_layers=[layer])["representations"][layer]
    # Mean over residues, excluding BOS/EOS tokens.
    return reps[0, 1:len(seq) + 1].mean(0).tolist()


def _feature_vector(feature_set: str, seq: str, embedding_fn,
                    esm_size: str) -> list[float]:
    """Assemble one component's feature vector.

    feature_set: "phys" (31), "phys2" (31 + extended), "esm",
    "esm+phys", "esm+phys2". ESM part comes first, matching training.
    """
    if feature_set == "phys":
        return physicochemical_features(seq)
    if feature_set == "phys2":
        return (physicochemical_features(seq)
                + extended_sequence_features(seq))
    if embedding_fn is not None:
        emb = list(embedding_fn(seq))
    else:
        emb = esm_embedding(seq, size=esm_size)
    if feature_set == "esm":
        return emb
    if feature_set == "esm+phys":
        return emb + physicochemical_features(seq)
    if feature_set == "esm+phys2":
        return (emb + physicochemical_features(seq)
                + extended_sequence_features(seq))
    raise ValueError(f"unknown feature_set {feature_set!r}")


def _artefact_predict(artefact: dict, seq: str, embedding_fn=None) -> float:
    """Predict from a shipped artefact (ridge / hgb / ensemble).

    Old v0.3 artefacts (no "kind") are treated as ridge with the
    feature set implied by their model name.
    """
    kind = artefact.get("kind", "ridge")
    if kind == "ensemble":
        total_weight = sum(c.get("weight", 1.0)
                           for c in artefact["components"])
        return _clip(sum(
            c.get("weight", 1.0)
            * _artefact_predict(c, seq, embedding_fn)
            for c in artefact["components"]) / total_weight)
    feature_set = artefact.get("feature_set") or {
        "baseline": "phys", "esm": "esm", "esm+phys": "esm+phys",
    }[artefact["model"]]
    features = _feature_vector(feature_set, seq, embedding_fn,
                               artefact.get("esm_size", "8m"))
    if kind == "ridge":
        return _ridge_predict(artefact, features)
    if kind == "hgb":
        return _hgb_predict(artefact, features)
    if kind == "svr":
        return _svr_predict(artefact, features)
    raise ValueError(f"unknown artefact kind {kind!r}")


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
    if chosen not in ("esm", "esm+phys", "baseline"):
        raise ValueError("model must be auto, esm, esm+phys or baseline")
    try:
        score = _artefact_predict(_load_artefact(chosen), seq, embedding_fn)
    except ImportError:
        if model != "auto" or chosen == "baseline":
            raise
        warnings.append("torch/fair-esm not installed; fell back to "
                        "the physicochemical baseline model")
        chosen = "baseline"
        score = _artefact_predict(_load_artefact("baseline"), seq,
                                  embedding_fn)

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
