"""Solubility prediction (optional ML extra; base tool stays stdlib-only).

Trained on eSOL (Niwa et al., PNAS 2009): solubilities of E. coli K-12
proteins translated in a chaperone-free cell-free (PURE) system.
See MODEL_CARD.md for data, split, metrics and limitations.

Shipped models are JSON artefacts in ``ecoli_construct/models/``,
selected by train-split GroupKFold CV (see
results/solubility_experiments.json for every candidate tried):
- ``esm+phys`` (default, v0.5): blend of two RBF-kernel SVRs on
  frozen ESM-2 8M mean-pooled embeddings (final layer + 138 sequence
  features; layer 3 + 103 sequence features) and gradient boosting
  on the sequence features. Needs the optional ``[solubility]``
  extra (torch + fair-esm) for the embeddings; weights download
  (~30 MB) on first use.
- ``esm``: ridge on the ESM-2 embedding alone.
- ``baseline`` (v0.5): blend of RBF-SVR + two gradient-boosting
  models on sequence features only (103 + 35 structure/disorder
  features), implemented here in pure stdlib, so it runs anywhere
  with no ML dependencies.

``auto`` uses the default model, falling back to the baseline if
torch/fair-esm is unavailable.
"""
from __future__ import annotations

import base64
import json
import math
import struct
from operator import mul as _mul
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


# Published per-residue scales for structure/disorder features
# (AA_ORDER order). TOP-IDP disorder propensity (Campen et al. 2008);
# Eisenberg consensus hydrophobicity; Chou-Fasman alpha/beta
# propensities; Boman index (Radzicka & Wolfson).
_TOP_IDP = dict(zip(AA_ORDER, [.060, .007, .192, .736, .180, .000, .007,
    .180, .318, .000, .048, .007, .007, .007, .987, .060, .007, .007,
    .180, .007]))
_EISENBERG = dict(zip(AA_ORDER, [.62, .29, -.90, -.74, 1.19, -.40, -.50,
    .48, -.40, 1.38, 1.06, -.78, .64, .12, .12, -.18, -.05, 1.08, .81,
    .26]))
_CF_ALPHA = dict(zip(AA_ORDER, [1.42, .70, 1.01, 1.51, 1.13, .57, .98,
    1.00, 1.16, 1.21, 1.45, 1.14, 1.47, .98, .57, .77, .83, 1.06, 1.08,
    .69]))
_CF_BETA = dict(zip(AA_ORDER, [.83, 1.19, .54, .37, 1.38, .75, .87, 1.60,
    .74, 1.30, 1.05, .59, 1.05, .52, .55, .75, 1.19, 1.70, 1.37, 1.47]))
_BOMAN = dict(zip(AA_ORDER, [-.31, 1.42, -2.46, -3.01, 1.04, -.94, -.40,
    .94, 2.06, 1.81, 1.70, -.99, .64, -.60, .00, -.14, -.28, 1.87, 2.33,
    .02]))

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


def _mean(xs):
    return sum(xs) / len(xs)


def _pstd(xs):
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def _longest_mask(mask):
    best = run = 0
    for m in mask:
        run = run + 1 if m else 0
        best = max(best, run)
    return best


def structure_sequence_features(protein: str) -> list[float]:
    """Structure/disorder/patterning features (stdlib only).

    Charge patterning (kappa proxy), disorder propensity, secondary-
    structure propensity scales, hydrophobic moment, transmembrane /
    coiled-coil proxies and low-complexity entropy. Added in v0.5;
    supplements physicochemical + extended features.
    """
    seq = clean_protein(protein)
    n = len(seq)
    pos = [1.0 if a in "KR" else 0.0 for a in seq]
    neg = [1.0 if a in "DE" else 0.0 for a in seq]
    fcr = _mean(pos) + _mean(neg)
    ncpr = _mean(pos) - _mean(neg)
    deltas = []
    blobs = [seq[i:i + 5] for i in range(0, n - 4, 5)] or [seq]
    for b in blobs:
        fp = sum(a in "KR" for a in b) / len(b)
        fn = sum(a in "DE" for a in b) / len(b)
        if fp + fn > 0:
            deltas.append((fp - fn) ** 2 / (fp + fn))
    kappa = _mean(deltas) if deltas else 0.0

    dis = [_TOP_IDP[a] for a in seq]
    dis_w = _window_means(dis, 9)
    eis = [_EISENBERG[a] for a in seq]
    alpha = [_CF_ALPHA[a] for a in seq]
    beta = [_CF_BETA[a] for a in seq]
    kd = [HYDROPATHY[a] for a in seq]
    eis_w9 = _window_means(eis, 9)

    hmom = [0.0]
    if n >= 11:
        hmom = []
        for i in range(n - 10):
            mx = sum(eis[i + j] * math.cos(math.radians(100.0 * (i + j)))
                     for j in range(11))
            my = sum(eis[i + j] * math.sin(math.radians(100.0 * (i + j)))
                     for j in range(11))
            hmom.append(math.hypot(mx, my) / 11)

    kd19 = _window_means(kd, 19)
    tm_mask = [v > 1.6 for v in kd19]
    tm_segments = sum(1 for i, m in enumerate(tm_mask)
                      if m and (i == 0 or not tm_mask[i - 1]))

    hydro = [1.0 if a in "AILMV" else 0.0 for a in seq]
    cc_best = 0.0
    if n >= 28:
        for phase in range(7):
            vals = [hydro[i] for i in range(n) if (i + phase) % 7 in (0, 3)]
            if len(vals) >= 8:
                cc_best = max(cc_best, max(_window_means(vals, 8)))

    ent_min, ent_frac_low = 4.32, 0.0
    if n >= 12:
        ents = []
        for i in range(n - 11):
            w = seq[i:i + 12]
            ents.append(-sum((w.count(a) / 12) * math.log2(w.count(a) / 12)
                             for a in set(w)))
        ent_min = min(ents)
        ent_frac_low = sum(1 for e in ents if e < 2.2) / len(ents)

    cys_idx = [i for i, a in enumerate(seq) if a == "C"]
    cys_spacing = (_mean([b - a for a, b in zip(cys_idx, cys_idx[1:])]) / n
                   if len(cys_idx) > 1 else 0.0)
    aliphatic = (seq.count("A") / n + 2.9 * seq.count("V") / n
                 + 3.9 * (seq.count("I") + seq.count("L")) / n)

    feats = [
        fcr, ncpr, abs(ncpr), kappa,
        _mean(dis), sum(1 for v in dis_w if v > 0.5) / len(dis_w),
        math.log1p(_longest_mask([v > 0.5 for v in dis_w])),
        math.log1p(_longest_mask([v <= 0.5 for v in dis_w])),
        _mean(eis), _pstd(eis), max(eis_w9),
        sum(1 for v in eis_w9 if v > 0.5) / len(eis_w9),
        _mean(alpha), _mean(beta), max(_window_means(beta, 5)),
        sum(1 for v in beta if v > 1.2) / n,
        _mean([_BOMAN[a] for a in seq]),
        max(hmom), _mean(hmom),
        float(tm_segments), sum(tm_mask) / len(tm_mask),
        math.log1p(_longest_mask(tm_mask)),
        cc_best, ent_min, ent_frac_low,
        cys_spacing, aliphatic,
        sum(1 for v in kd if v > 2.0) / n, _pstd(kd),
        _mean(pos) + 0.5 * seq.count("H") / n - _mean(neg),
        _mean(pos) - _mean(neg) - 0.5 * seq.count("Y") / n,
        max(_window_means([1.0 if a in "FWY" else 0.0 for a in seq], 9)),
        max(_window_means([1.0 if a == "P" else 0.0 for a in seq], 9)),
        math.log1p(_longest_run(seq, "G")),
        sum(1 for v in _window_means(
            [1.0 if a in "GP" else 0.0 for a in seq], 9) if v > 0.4)
        / len(_window_means([1.0 if a in "GP" else 0.0 for a in seq], 9)),
    ]
    assert len(feats) == len(STRUCTURE_FEATURE_NAMES), (
        len(feats), len(STRUCTURE_FEATURE_NAMES))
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


_ARTEFACT_CACHE: dict = {}


def _load_artefact(name: str) -> dict:
    if name not in _ARTEFACT_CACHE:
        path = _MODELS_DIR / f"solubility_{name}.json"
        if not path.exists():
            raise FileNotFoundError(
                f"model artefact {path} missing; retrain with "
                "scripts/train_solubility.py (see MODEL_CARD.md)")
        _ARTEFACT_CACHE[name] = json.loads(path.read_text())
    return _ARTEFACT_CACHE[name]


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
    support, norms = _decoded_support(artefact)
    x_norm = sum(v * v for v in x)
    for coef, sv, sv_norm in zip(artefact["dual_coef"], support, norms):
        # ||x-sv||^2 = |x|^2 + |sv|^2 - 2 x.sv (faster in CPython)
        dist2 = x_norm + sv_norm - 2.0 * sum(map(_mul, x, sv))
        total += coef * math.exp(-gamma * max(dist2, 0.0))
    return _clip(total)


_SV_CACHE: dict = {}


def _decoded_support(artefact: dict):
    """Decode (and cache) an SVR artefact's support vectors + norms."""
    key = id(artefact)
    if key not in _SV_CACHE:
        if "support_vectors_b64" in artefact:
            # Row-major (n_support, n_features), either float16
            # little-endian or int8 with per-feature scales.
            n_sv, n_feat = artefact["support_vector_shape"]
            raw = base64.b64decode(artefact["support_vectors_b64"])
            if "support_vector_scales" in artefact:
                scales = artefact["support_vector_scales"]
                flat = [b * scales[j % n_feat] for j, b in enumerate(
                    struct.unpack(f"<{n_sv * n_feat}b", raw))]
            else:
                flat = struct.unpack(f"<{n_sv * n_feat}e", raw)
            support = [flat[i * n_feat:(i + 1) * n_feat]
                       for i in range(n_sv)]
        else:
            support = artefact["support_vectors"]
        norms = [sum(v * v for v in sv) for sv in support]
        _SV_CACHE[key] = (support, norms)
    return _SV_CACHE[key]


# ESM-2 variants: artefact "esm_size" -> (fair-esm loader, layer, dim).
ESM_VARIANTS = {
    "8m": ("esm2_t6_8M_UR50D", 6, 320),
    "35m": ("esm2_t12_35M_UR50D", 12, 480),
    "150m": ("esm2_t30_150M_UR50D", 30, 640),
}


_ESM_CACHE: dict = {}


def esm_embedding(protein: str, size: str = "8m",
                  layer: int | None = None) -> list[float]:
    """Mean-pooled frozen ESM-2 embedding (optional extra).

    Sequences longer than 1022 aa are truncated for the embedding;
    the caller is told via the result dict. ``layer`` overrides the
    default final layer (the v0.5 default ensemble also uses a
    layer-3 pooled component). The loaded model is cached so
    multi-component ensembles do not reload weights per component.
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
    loader, default_layer, _dim = ESM_VARIANTS[size]
    if layer is None:
        layer = default_layer
    seq = clean_protein(protein)[:1022]
    if size not in _ESM_CACHE:
        model, alphabet = getattr(esm.pretrained, loader)()
        model.eval()
        _ESM_CACHE[size] = (model, alphabet)
    model, alphabet = _ESM_CACHE[size]
    batch = alphabet.get_batch_converter()([("query", seq)])[2]
    with torch.no_grad():
        reps = model(batch, repr_layers=[layer])["representations"][layer]
    # Mean over residues, excluding BOS/EOS tokens.
    return reps[0, 1:len(seq) + 1].mean(0).tolist()


def _feature_vector(feature_set: str, seq: str, embedding_fn,
                    esm_size: str) -> list[float]:
    """Assemble one component's feature vector.

    feature_set: "phys" (31), "phys2" (31 + extended), "phys2s"
    (phys2 + structure), "esm", "esm+phys", "esm+phys2",
    "esm+phys2s", "esmL3+phys2" (layer-3 pooled embedding + phys2).
    ESM part comes first, matching training.
    """
    if feature_set == "phys":
        return physicochemical_features(seq)
    if feature_set == "phys2":
        return (physicochemical_features(seq)
                + extended_sequence_features(seq))
    if feature_set == "phys2s":
        return (physicochemical_features(seq)
                + extended_sequence_features(seq)
                + structure_sequence_features(seq))
    layer = 3 if feature_set.startswith("esmL3") else None
    if embedding_fn is not None:
        try:
            emb = list(embedding_fn(seq, layer=layer))
        except TypeError:
            emb = list(embedding_fn(seq))
    else:
        emb = esm_embedding(seq, size=esm_size, layer=layer)
    if feature_set == "esm":
        return emb
    if feature_set == "esm+phys":
        return emb + physicochemical_features(seq)
    if feature_set in ("esm+phys2", "esmL3+phys2"):
        return (emb + physicochemical_features(seq)
                + extended_sequence_features(seq))
    if feature_set == "esm+phys2s":
        return (emb + physicochemical_features(seq)
                + extended_sequence_features(seq)
                + structure_sequence_features(seq))
    raise ValueError(f"unknown feature_set {feature_set!r}")


def _artefact_predict(artefact: dict, seq: str, embedding_fn=None) -> float:
    """Predict from a shipped artefact (ridge / hgb / ensemble).

    Old v0.3 artefacts (no "kind") are treated as ridge with the
    feature set implied by their model name.
    """
    if "file" in artefact:
        # Ensemble component stored in its own JSON file (keeps
        # each artefact file small enough to publish individually).
        comp = json.loads((_MODELS_DIR / artefact["file"]).read_text())
        comp["weight"] = artefact.get("weight", 1.0)
        return _artefact_predict(comp, seq, embedding_fn)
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
    interval = uncertainty_interval(score, chosen)
    return {
        "predicted_soluble_percent": round(score, 1),
        "interval_80_percent": interval["interval_80_percent"],
        "interval_half_width_points":
            interval["half_width_points"],
        "risk_band": band,
        "advice": advice,
        "model_used": chosen,
        "length_aa": len(seq),
        "warnings": warnings,
        "caveats": CAVEATS,
    }


# --- Reference-protein comparison / calibration (v0.6) -----------------
# The user supplies protein(s) they have already tested, with measured
# soluble %. We predict target and reference(s) with the same model,
# show the model's error on the known protein(s), and give a
# reference-adjusted estimate. Simulation on eSOL (same assay as
# training) shows adjustment does NOT improve accuracy there -- the
# offset is mostly per-protein noise (see MODEL_CARD.md and
# results/reference_simulation.json). The intended use is calibrating
# to the user's own lab conditions (strain/temperature/assay differ
# from eSOL), which public data cannot validate. The adjustment is
# therefore shrunk: only a fraction lambda of the median offset is
# applied, lambda = min(0.3, n_refs / (n_refs + 6)), so one reference
# moves the estimate by ~14% of its offset and even many references
# move it by at most 30%. (Within-eSOL simulation favours lambda
# near 0; a pure lab-shift scenario favours larger. 0.3 cap is the
# conservative compromise; the full-offset estimate is also shown.) The unshrunk ("full offset") estimate is
# also reported so nothing is hidden.

def kmer_similarity(a: str, b: str, k: int = 3) -> float:
    """Cosine similarity of k-mer count vectors (stdlib, 0..1).

    This is a rough relatedness score, not sequence identity:
    unrelated E. coli proteins typically score ~0.1-0.2, close
    homologues much higher.
    """
    def counts(seq: str) -> dict:
        seq = clean_protein(seq)
        out: dict = {}
        for i in range(len(seq) - k + 1):
            out[seq[i:i + k]] = out.get(seq[i:i + k], 0) + 1
        return out
    ca, cb = counts(a), counts(b)
    if not ca or not cb:
        return 0.0
    dot = sum(v * cb.get(km, 0) for km, v in ca.items())
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (na * nb) if na and nb else 0.0


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else 0.5 * (s[mid - 1] + s[mid])


def reference_shrinkage(n_refs: int) -> float:
    """Fraction of the median reference offset actually applied."""
    if n_refs < 1:
        raise ValueError("need at least one reference protein")
    return min(0.3, n_refs / (n_refs + 6.0))


def compare_to_references(protein: str, references: list[dict],
                          model: str = "auto",
                          embedding_fn=None) -> dict:
    """Compare a target with user-tested reference protein(s).

    ``references``: [{"name": str, "sequence": str,
    "measured_soluble_percent": float}, ...]. Target and references
    are predicted with the same model (auto fallback resolved once,
    on the target, then reused for the references).
    """
    if not references:
        raise ValueError("need at least one reference protein")
    target = predict_solubility(protein, model=model,
                                embedding_fn=embedding_fn)
    raw = target["predicted_soluble_percent"]
    model_used = target["model_used"]
    refs_out, warnings = [], []
    for ref in references:
        measured = float(ref["measured_soluble_percent"])
        if not 0.0 <= measured <= 100.0:
            raise ValueError(
                f"reference {ref.get('name', '?')!r}: measured soluble "
                f"percent {measured} is outside 0-100")
        pred = predict_solubility(ref["sequence"], model=model_used,
                                  embedding_fn=embedding_fn)
        pred_pct = pred["predicted_soluble_percent"]
        sim = kmer_similarity(protein, ref["sequence"])
        entry = {
            "name": ref.get("name") or "reference",
            "length_aa": pred["length_aa"],
            "measured_soluble_percent": round(measured, 1),
            "predicted_soluble_percent": pred_pct,
            "model_error_points": round(measured - pred_pct, 1),
            "predicted_difference_target_minus_reference_points":
                round(raw - pred_pct, 1),
            "full_offset_estimate_percent":
                round(_clip(measured + (raw - pred_pct)), 1),
            "kmer3_similarity_to_target": round(sim, 3),
        }
        refs_out.append(entry)
        if sim < 0.10:
            warnings.append(
                f"reference {entry['name']!r} is very dissimilar to "
                f"the target (3-mer similarity {sim:.2f}); the "
                "adjustment is less trustworthy")
        if measured <= 5 or measured >= 95:
            warnings.append(
                f"reference {entry['name']!r} measured {measured:.0f}% "
                "soluble (near the floor/ceiling); offsets from "
                "extreme values transfer poorly")
        if abs(measured - pred_pct) > 40:
            warnings.append(
                f"model misses reference {entry['name']!r} by "
                f"{measured - pred_pct:+.0f} points; a miss that large "
                "may be specific to that protein, not your conditions")
    median_offset = _median([r["model_error_points"] for r in refs_out])
    lam = reference_shrinkage(len(refs_out))
    adjusted = _clip(raw + lam * median_offset)
    full = _clip(raw + median_offset)
    median_ref_pred = _median(
        [r["predicted_soluble_percent"] for r in refs_out])
    diff = raw - median_ref_pred
    if abs(diff) < 5:
        verdict = ("predicted about as soluble as your tested "
                   "protein(s) (within ~5 points)")
    elif diff > 0:
        verdict = (f"predicted more soluble than your tested "
                   f"protein(s), by roughly {diff:.0f} points")
    else:
        verdict = (f"predicted less soluble than your tested "
                   f"protein(s), by roughly {-diff:.0f} points")
    band, _advice = risk_band(adjusted)
    return {
        "target_predicted_soluble_percent": raw,
        "model_used": model_used,
        "references": refs_out,
        "median_reference_offset_points": round(median_offset, 1),
        "shrinkage_lambda": round(lam, 3),
        "reference_adjusted_percent": round(adjusted, 1),
        "reference_adjusted_risk_band": band,
        "full_offset_estimate_percent": round(full, 1),
        "verdict": verdict,
        "warnings": warnings,
        "caveats": [
            "Reference adjustment is meant to calibrate to your lab "
            "conditions (strain, temperature, assay), which differ "
            "from the eSOL training assay. That benefit cannot be "
            "validated with public data: in simulation within eSOL "
            "itself, adjustment did not improve accuracy (the "
            "offset is mostly per-protein noise), which is why only "
            f"{lam:.0%} of the median offset is applied. Treat the "
            "adjusted number as a rough guide, not a measurement.",
            "3-mer similarity is a rough relatedness score, not "
            "sequence identity; unrelated proteins score ~0.1-0.2.",
        ],
    }


def parse_reference_fasta(text: str) -> list[tuple[str, str]]:
    """Parse a (possibly multi-record) FASTA into (name, sequence)."""
    records, name, lines = [], None, []
    for ln in text.splitlines():
        ln = ln.strip()
        if ln.startswith(">"):
            if name is not None:
                records.append((name, clean_protein("\n".join(lines))))
            name = ln[1:].split()[0] if ln[1:].strip() else "reference"
            lines = []
        elif ln:
            lines.append(ln)
    if name is not None:
        records.append((name, clean_protein("\n".join(lines))))
    if not records:
        raise ValueError("no FASTA record found in reference file")
    return records


def parse_references_csv(text: str) -> list[dict]:
    """Parse references CSV: name,sequence,solubility_percent.

    ``solubility_percent`` may also be headed
    ``measured_soluble_percent``. Header row required.
    """
    import csv
    import io
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        raise ValueError("references CSV has no data rows")
    out = []
    for i, row in enumerate(rows, start=2):
        keys = {k.strip().lower(): v for k, v in row.items() if k}
        seq = keys.get("sequence")
        val = keys.get("solubility_percent",
                       keys.get("measured_soluble_percent"))
        if not seq or val in (None, ""):
            raise ValueError(
                f"references CSV line {i}: need sequence and "
                "solubility_percent columns")
        try:
            measured = float(val)
        except (TypeError, ValueError):
            raise ValueError(
                f"references CSV line {i}: solubility_percent "
                f"{val!r} is not a number") from None
        out.append({
            "name": (keys.get("name") or f"reference{i - 1}").strip(),
            "sequence": clean_protein(seq),
            "measured_soluble_percent": measured,
        })
    return out


# --- Uncertainty intervals (v0.7) --------------------------------------
# Conformal-style 80% intervals: half-widths calibrated on train
# out-of-fold residuals by predicted-value band
# (scripts/build_uncertainty_nearest.py). Frozen-test coverage was
# 0.79 (default), 0.80 (baseline), 0.82 (esm) for the 80% target.
# Intervals are wide because the model is approximate; that is the
# point of reporting them.

_UNCERTAINTY_CACHE: dict = {}


def uncertainty_interval(score_percent: float, model: str) -> dict:
    if "data" not in _UNCERTAINTY_CACHE:
        path = _MODELS_DIR / "uncertainty.json"
        _UNCERTAINTY_CACHE["data"] = (
            json.loads(path.read_text()) if path.exists() else None)
    data = _UNCERTAINTY_CACHE["data"]
    if not data or model not in data["models"]:
        return {"interval_80_percent": None, "half_width_points": None}
    band = min(4, max(0, int(score_percent // 20)))
    half = data["models"][model]["half_widths_points"][band]
    return {
        "interval_80_percent": [round(_clip(score_percent - half), 1),
                                round(_clip(score_percent + half), 1)],
        "half_width_points": half,
        "level": data["level"],
        "test_coverage": data["models"][model]["test_coverage"],
    }


# --- Nearest known proteins (v0.7) ------------------------------------
# Most similar eSOL train proteins by 3-mer cosine similarity, with
# their measured solubility. Context/evidence, not the prediction:
# a similar protein that measured insoluble is a warning sign even
# if the model score is high, and vice versa. Index artefact:
# models/nearest_index.json (eSOL labels CC BY-SA 2.1 JP, UniProt
# sequences CC BY 4.0; see script for provenance).

_NEAREST_CACHE: dict = {}


_AA_INDEX = {a: i for i, a in enumerate(AA_ORDER)}
_AA_TO_INDEX_BYTES = bytes(
    _AA_INDEX.get(chr(i), 0) for i in range(256))
_INDEX_TO_AA_BYTES = bytes(
    ord(AA_ORDER[i]) if i < len(AA_ORDER) else 63 for i in range(256))


def _unpack_indices(packed: str, length: int) -> bytes:
    """Decode 5-bit-packed residues to AA_ORDER indices (bytes).

    Processes 5 bytes (40 bits = 8 residues) per step; identical
    decoding to a per-residue bit loop, just faster.
    """
    raw = base64.b64decode(packed)
    out = bytearray()
    for i in range(0, len(raw) - 4, 5):
        chunk = int.from_bytes(raw[i:i + 5], "big")
        out += bytes(((chunk >> shift) & 0x1F)
                     for shift in (35, 30, 25, 20, 15, 10, 5, 0))
    # Tail (<5 bytes left, or padding): per-residue bit loop.
    bits, nbits = 0, 0
    for byte in raw[(len(out) // 8) * 5:]:
        bits = (bits << 8) | byte
        nbits += 8
        while nbits >= 5 and len(out) < length:
            nbits -= 5
            out.append((bits >> nbits) & 0x1F)
    return bytes(out[:length])


def _kmer3_counts(indices: bytes) -> dict:
    """3-mer counts keyed by integer code (5 bits per residue)."""
    counts: dict = {}
    if len(indices) < 3:
        return counts
    code = (indices[0] << 5) | indices[1]
    for idx in indices[2:]:
        code = ((code << 5) | idx) & 0x7FFF
        counts[code] = counts.get(code, 0) + 1
    return counts


def _nearest_index() -> list[dict]:
    if "proteins" not in _NEAREST_CACHE:
        data = json.loads(
            (_MODELS_DIR / "nearest_index.json").read_text())
        proteins = []
        for entry in data["proteins"]:
            indices = _unpack_indices(entry["sequence_packed"],
                                      entry["length_aa"])
            counts = _kmer3_counts(indices)
            norm = math.sqrt(sum(v * v for v in counts.values()))
            proteins.append({
                **entry,
                "sequence": indices.translate(
                    _INDEX_TO_AA_BYTES).decode(),
                "_counts": counts, "_norm": norm})
        _NEAREST_CACHE["proteins"] = proteins
        _NEAREST_CACHE["source"] = data["source"]
    return _NEAREST_CACHE["proteins"]


def nearest_known_proteins(protein: str, n: int = 5) -> dict:
    """Top-n most similar eSOL train proteins + measured solubility."""
    if n < 1:
        raise ValueError("nearest count must be at least 1")
    seq = clean_protein(protein)
    counts = _kmer3_counts(
        seq.encode().translate(_AA_TO_INDEX_BYTES))
    norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
    scored = []
    for entry in _nearest_index():
        dot = sum(v * entry["_counts"].get(km, 0)
                  for km, v in counts.items())
        sim = dot / (norm * entry["_norm"]) if entry["_norm"] else 0.0
        scored.append((sim, entry))
    scored.sort(key=lambda t: -t[0])
    neighbours = [{
        "gene": e["gene"], "b_number": e["b_number"],
        "uniprot": e["uniprot"], "length_aa": e["length_aa"],
        "measured_soluble_percent": e["measured_soluble_percent"],
        "kmer3_similarity": round(sim, 3),
    } for sim, e in scored[:n]]
    warnings = []
    if neighbours and neighbours[0]["kmer3_similarity"] < 0.20:
        warnings.append(
            "nearest known protein is not very similar "
            f"(3-mer similarity {neighbours[0]['kmer3_similarity']}); "
            "treat neighbours as weak context only")
    return {
        "neighbours": neighbours,
        "warnings": warnings,
        "note": "Most similar eSOL training proteins by 3-mer cosine "
                "similarity (rough relatedness, not identity; "
                "unrelated E. coli proteins score ~0.1-0.2). Their "
                "measured solubility is context/evidence, not the "
                "prediction. Source: " + _NEAREST_CACHE["source"],
    }


# --- Mutation scan (v0.7) ---------------------------------------------
# All single amino-acid substitutions scored with the gradient-
# boosting component of the baseline model (fast screening), then
# the top/bottom candidates re-scored with the full baseline.
# Model-suggested only: a substitution that raises the predicted
# score can still destroy function/folding. Effect sizes are model
# estimates, far smaller than the prediction interval for most
# single mutations, and none of this is wet-lab validated.

def _hgb_component() -> dict:
    art = _load_artefact("baseline")
    for comp in art["components"]:
        if comp.get("kind") == "hgb":
            return comp
    raise ValueError("baseline artefact has no gradient-boosting "
                     "component")


def _scan_chunk(args) -> list[tuple]:
    seq, positions = args
    comp = _hgb_component()
    out = []
    for pos in positions:
        wt = seq[pos]
        for aa in AA_ORDER:
            if aa == wt:
                continue
            mutant = seq[:pos] + aa + seq[pos + 1:]
            score = _artefact_predict(comp, mutant)
            out.append((pos + 1, wt, aa, score))
    return out


def mutation_scan(protein: str, top: int = 20,
                  positions: list[int] | None = None,
                  workers: int = 1) -> dict:
    """Rank single substitutions by predicted solubility change.

    ``positions`` are 1-based; default is every position. Screening
    uses the baseline's gradient-boosting component; the ``top``
    best and worst are re-scored with the full baseline model.
    """
    if top < 1:
        raise ValueError("mutation-scan top count must be at least 1")
    if workers < 1:
        raise ValueError("mutation-scan workers must be at least 1")
    seq = clean_protein(protein)
    if positions is None:
        positions = list(range(1, len(seq) + 1))
    if not positions:
        raise ValueError("no mutation-scan positions given")
    positions = sorted(set(positions))
    bad = [p for p in positions if not 1 <= p <= len(seq)]
    if bad:
        raise ValueError(f"positions out of range: {bad[:5]}")
    zero_based = [p - 1 for p in positions]
    if workers and workers > 1 and len(zero_based) > 8:
        from concurrent.futures import ProcessPoolExecutor
        chunks = [zero_based[i::workers] for i in range(workers)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = [r for chunk in pool.map(
                _scan_chunk, [(seq, c) for c in chunks]) for r in chunk]
    else:
        results = _scan_chunk((seq, zero_based))
    comp = _hgb_component()
    wt_screen = _artefact_predict(comp, seq)
    wt_full = predict_solubility(seq, model="baseline")
    ranked = sorted(results, key=lambda t: -t[3])

    from .hotspots import aggregation_hotspots, hotspot_positions
    try:
        hot_positions = hotspot_positions(
            aggregation_hotspots(seq))
    except ValueError:
        hot_positions = set()

    def describe(entry):
        pos, wt, aa, screen = entry
        mutant = seq[:pos - 1] + aa + seq[pos:]
        full = predict_solubility(mutant, model="baseline")
        return {
            "mutation": f"{wt}{pos}{aa}",
            "position": pos, "from": wt, "to": aa,
            "screening_delta_points": round(screen - wt_screen, 1),
            "predicted_soluble_percent":
                full["predicted_soluble_percent"],
            "delta_vs_wild_type_points": round(
                full["predicted_soluble_percent"]
                - wt_full["predicted_soluble_percent"], 1),
            "in_aggregation_hotspot": pos in hot_positions,
        }

    return {
        "wild_type_predicted_soluble_percent":
            wt_full["predicted_soluble_percent"],
        "wild_type_interval_80_percent":
            wt_full["interval_80_percent"],
        "model_used": "baseline (gradient-boosting component for "
                      "screening, full baseline for re-scoring)",
        "positions_scanned": len(positions),
        "substitutions_scored": len(results),
        "top_improvements": [describe(e) for e in ranked[:top]],
        "worst": [describe(e) for e in ranked[-top:]][::-1]
                 if len(ranked) > top else [],
        "caveats": [
            "Model-suggested only: substitutions that raise the "
            "predicted score can still destroy function or folding. "
            "Check active sites, binding interfaces and conservation "
            "before ordering anything.",
            "Single-mutation deltas are model estimates and are "
            "usually much smaller than the prediction interval; "
            "treat the ranking as a shortlist, not a measurement. "
            "No wet-lab validation.",
        ],
    }


# --- Variant comparison (v0.7) ----------------------------------------

def compare_variants(variants: list[dict], model: str = "auto",
                     embedding_fn=None) -> dict:
    """Rank construct variants by predicted solubility.

    ``variants``: [{"name": str, "sequence": str}, ...]. The first
    entry is the reference (wild type) for deltas. All variants are
    predicted with the same model (auto fallback resolved once).
    """
    if len(variants) < 2:
        raise ValueError("need at least two variants to compare")
    rows = []
    model_used = model
    for var in variants:
        pred = predict_solubility(var["sequence"], model=model_used,
                                  embedding_fn=embedding_fn)
        model_used = pred["model_used"]
        rows.append({
            "name": var.get("name") or "variant",
            "length_aa": pred["length_aa"],
            "predicted_soluble_percent":
                pred["predicted_soluble_percent"],
            "interval_80_percent": pred["interval_80_percent"],
            "risk_band": pred["risk_band"],
        })
    wt = rows[0]["predicted_soluble_percent"]
    for row in rows:
        row["delta_vs_first_points"] = round(
            row["predicted_soluble_percent"] - wt, 1)
    ranked = sorted(rows,
                    key=lambda r: -r["predicted_soluble_percent"])
    for i, row in enumerate(ranked, start=1):
        row["rank"] = i
    return {
        "model_used": model_used,
        "reference_variant": rows[0]["name"],
        "variants_ranked": ranked,
        "caveats": [
            "Ranking is by point prediction; 80% intervals usually "
            "overlap, so small deltas are not decisive. Tags and "
            "truncations also affect expression, purification and "
            "function in ways this model does not see.",
        ],
    }


# --- Batch ranking (v0.9) ----------------------------------------------
# Rank many candidate proteins from one multi-record FASTA by
# predicted solubility. Ranking is the model's relative strength
# (held-out Spearman 0.667 default / 0.649 baseline; see
# MODEL_CARD.md), so a ranked shortlist with
# intervals is the honest screening output. Invalid records become
# per-record error rows instead of aborting the batch. Model
# artefacts are loaded once (module-level cache) and the model
# choice (including the auto -> baseline fallback) is resolved on
# the first valid record and reused for the rest, so every row is
# scored by the same model. Optional reference comparison applies
# the same shrunk median-offset adjustment as
# compare_to_references(), with references predicted once.

def parse_batch_fasta(text: str) -> list[dict]:
    """Parse a multi-record FASTA tolerantly for batch ranking.

    Returns [{"name", "original_name", "sequence" (raw, unvalidated),
    "description"}], in file order. Duplicate names are made unique
    with a ``#2``/``#3`` suffix (``original_name`` keeps the header
    name). Sequence validation is deliberately left to
    batch_rank(), so one bad record cannot abort parsing.
    """
    records: list[dict] = []
    name = None
    description = ""
    lines: list[str] = []

    def flush():
        if name is not None or lines:
            records.append({
                "name": name or "unnamed",
                "description": description,
                "sequence": "".join(lines),
            })

    for ln in text.splitlines():
        ln = ln.strip()
        if ln.startswith(">"):
            flush()
            header = ln[1:].strip()
            name = header.split()[0] if header else "unnamed"
            description = header
            lines = []
        elif ln:
            lines.append(ln)
    flush()
    if not records:
        raise ValueError("no FASTA record found in batch file")
    seen: dict[str, int] = {}
    for rec in records:
        rec["original_name"] = rec["name"]
        seen[rec["name"]] = seen.get(rec["name"], 0) + 1
        if seen[rec["name"]] > 1:
            rec["name"] = f"{rec['name']}#{seen[rec['name']]}"
    return records


def batch_rank(records: list[dict], model: str = "auto",
               references: list[dict] | None = None,
               embedding_fn=None) -> dict:
    """Rank candidate records by predicted soluble percentage.

    ``records``: [{"name": str, "sequence": str}, ...] as from
    parse_batch_fasta() (raw sequences; invalid ones become error
    rows). ``references``: optional user-tested references as in
    compare_to_references(); when given, each row also gets the
    shrunk reference-adjusted estimate and the predicted
    difference vs the median reference prediction.
    """
    if not records:
        raise ValueError("batch has no records")
    rows: list[dict] = []
    errors: list[dict] = []
    model_used = model
    for rec in records:
        name = rec.get("name") or "unnamed"
        try:
            pred = predict_solubility(rec.get("sequence", ""),
                                      model=model_used,
                                      embedding_fn=embedding_fn)
        except Exception as exc:  # per-record: bad residues, empty, ...
            errors.append({"name": name,
                           "original_name": rec.get("original_name",
                                                    name),
                           "error": str(exc)})
            continue
        model_used = pred["model_used"]
        rows.append({
            "name": name,
            "original_name": rec.get("original_name", name),
            "length_aa": pred["length_aa"],
            "predicted_soluble_percent":
                pred["predicted_soluble_percent"],
            "interval_80_percent": pred["interval_80_percent"],
            "risk_band": pred["risk_band"],
            "warnings": pred["warnings"],
        })
    if not rows:
        raise ValueError(
            "no valid protein records in batch "
            f"({len(errors)} invalid; first error: "
            f"{errors[0]['name']}: {errors[0]['error']})")
    reference_summary = None
    if references:
        refs_out = []
        for ref in references:
            measured = float(ref["measured_soluble_percent"])
            if not 0.0 <= measured <= 100.0:
                raise ValueError(
                    f"reference {ref.get('name', '?')!r}: measured "
                    f"soluble percent {measured} is outside 0-100")
            pred = predict_solubility(ref["sequence"],
                                      model=model_used,
                                      embedding_fn=embedding_fn)
            refs_out.append({
                "name": ref.get("name") or "reference",
                "measured_soluble_percent": round(measured, 1),
                "predicted_soluble_percent":
                    pred["predicted_soluble_percent"],
                "model_error_points": round(
                    measured - pred["predicted_soluble_percent"], 1),
            })
        median_offset = _median(
            [r["model_error_points"] for r in refs_out])
        lam = reference_shrinkage(len(refs_out))
        median_ref_pred = _median(
            [r["predicted_soluble_percent"] for r in refs_out])
        for row in rows:
            adjusted = _clip(row["predicted_soluble_percent"]
                             + lam * median_offset)
            band, _advice = risk_band(adjusted)
            row["reference_adjusted_percent"] = round(adjusted, 1)
            row["reference_adjusted_risk_band"] = band
            row["predicted_difference_vs_reference_points"] = round(
                row["predicted_soluble_percent"] - median_ref_pred, 1)
        reference_summary = {
            "references": refs_out,
            "median_reference_offset_points": round(median_offset, 1),
            "shrinkage_lambda": round(lam, 3),
            "note": "Same shrunk median-offset adjustment as the "
                    "single-target reference comparison; within-eSOL "
                    "simulation showed no accuracy improvement, the "
                    "intended use is calibration to your lab "
                    "conditions (unvalidated). See MODEL_CARD.md.",
        }
    rows.sort(key=lambda r: -r["predicted_soluble_percent"])
    for i, row in enumerate(rows, start=1):
        row["rank"] = i
    return {
        "model_used": model_used,
        "n_records": len(records),
        "n_ranked": len(rows),
        "n_errors": len(errors),
        "ranked": rows,
        "errors": errors,
        "reference_comparison": reference_summary,
        "caveats": [
            "Ranked by point prediction; 80% intervals usually "
            "overlap, so neighbouring ranks are weak evidence. "
            "Use the ranking as a shortlist for triage, not as a "
            "measurement.",
        ] + CAVEATS,
    }
