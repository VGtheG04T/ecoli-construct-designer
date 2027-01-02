"""Expression risk panel: traffic-light heuristics, labelled as such.

Combines the eSOL solubility score (when the model artefact is
available) with sequence heuristics: hydrophobic/TM-like stretches
(Kyte-Doolittle window), N-terminal hydrophobic stretch
(signal-peptide-like heuristic — NOT SignalP), cysteine count,
rare-codon clusters in the optimised CDS, a 5' mRNA structure proxy,
extreme GC windows, and homopolymers/repeats relevant to synthesis.

Every flag states what was measured, the threshold, the implication
and a mitigation. None of these is a validated predictor on its own;
the panel is a triage checklist before ordering/induction.
"""
from __future__ import annotations

import math
import re

from .core import CODON_FRACTIONS, gc_fraction
from .hotspots import aggregation_hotspots
from .solubility import HYDROPATHY, predict_solubility

GREEN, AMBER, RED = "green", "amber", "red"


def _flag(name, level, measured, threshold, implication, mitigation):
    return {"check": name, "level": level, "measured": measured,
            "threshold": threshold, "implication": implication,
            "mitigation": mitigation}


def _max_window_mean(values: list[float], window: int) -> tuple[float, int]:
    best, best_i, run = -1e9, 0, sum(values[:window])
    for i in range(len(values) - window + 1):
        if i:
            run += values[i + window - 1] - values[i - 1]
        if run / window > best:
            best, best_i = run / window, i
    return best, best_i


def _five_prime_structure_proxy(cds: str, upstream: str = "") -> dict:
    """Crude 5' mRNA structure proxy around RBS/start.

    Counts potential base pairs in a simple self-complementarity scan:
    for the window [-30, +30] around the start codon, the longest
    reverse-complement match (stem) and GC fraction. This is NOT a
    thermodynamic folding calculation (no ViennaRNA); it only flags
    unusually GC-rich / self-complementary starts.
    """
    window = (upstream[-30:] + cds[:30]).upper()
    rc = window.translate(str.maketrans("ACGT", "TGCA"))[::-1]
    longest = 0
    for k in range(4, 16):
        kmers = {window[i:i + k] for i in range(len(window) - k + 1)}
        if any(rc[i:i + k] in kmers for i in range(len(rc) - k + 1)):
            longest = k
    return {"window": window, "gc_percent": round(100 * gc_fraction(window), 1),
            "longest_self_complementary_stem_bp": longest}


def expression_risk_panel(protein: str, cds: str | None = None,
                          upstream_dna: str = "",
                          solubility_model: str = "auto") -> dict:
    """Traffic-light panel for a construct protein (and its CDS if given)."""
    flags: list[dict] = []
    seq = protein.upper()

    # Solubility score.
    try:
        sol = predict_solubility(seq, model=solubility_model)
        score = sol["predicted_soluble_percent"]
        level = GREEN if score >= 70 else AMBER if score >= 40 else RED
        flags.append(_flag(
            "solubility (eSOL model)", level,
            f"{score}% predicted soluble (80% interval "
            f"{sol['interval_80_percent'][0]}-"
            f"{sol['interval_80_percent'][1]}%; "
            f"{sol['model_used']} model)",
            "green >=70%, amber 40-70%, red <40%",
            sol["advice"],
            "lower induction temperature/IPTG, solubility tag (MBP/SUMO), "
            "chaperone co-expression, or refolding plan"))
    except Exception as exc:  # model artefact missing etc.
        sol = None
        flags.append(_flag(
            "solubility (eSOL model)", AMBER,
            f"not available ({exc})", "model artefact present",
            "no solubility estimate", "retrain/fetch the model artefact "
            "(see MODEL_CARD.md) or use --solubility-model baseline"))

    # Hydrophobic / TM-like stretches: KD window 19.
    hydro = [HYDROPATHY[a] for a in seq]
    if len(seq) >= 19:
        mean19, pos19 = _max_window_mean(hydro, 19)
        level = RED if mean19 >= 1.6 else AMBER if mean19 >= 1.2 else GREEN
        flags.append(_flag(
            "hydrophobic/TM-like stretch (KD window 19)", level,
            f"max window mean {mean19:.2f} at residues {pos19 + 1}-"
            f"{pos19 + 19}",
            "red >=1.6, amber >=1.2 (heuristic, not a TM predictor)",
            "a strongly hydrophobic stretch can drive aggregation or "
            "membrane insertion in the cytoplasm",
            "truncate the stretch if not essential, use a membrane-"
            "protein host/detergent plan, or a solubility tag"))
    # Aggregation hotspot heuristic (window score, not TANGO etc.).
    if len(seq) >= 7:
        try:
            hot = aggregation_hotspots(seq)
            peak = hot["peak_score"]
            level = RED if peak >= 2.5 else AMBER if peak >= 1.5 \
                else GREEN
            top_region = (hot["regions"][0] if hot["regions"]
                          else None)
            where = (f"; strongest region {top_region['start']}-"
                     f"{top_region['end']} ({top_region['sequence']})"
                     if top_region else "; no region above threshold")
            flags.append(_flag(
                "aggregation hotspot heuristic (KD + beta propensity "
                "window)", level,
                f"peak window score {peak}, "
                f"{hot['n_regions_total']} region(s) >= "
                f"{hot['threshold']}{where}",
                "red peak >=2.5, amber >=1.5 (heuristic, "
                "structure-blind; buried core residues score high)",
                "hydrophobic/beta-prone stretches can nucleate "
                "aggregation if surface-exposed or during folding",
                "inspect the region (buried core vs exposed loop); "
                "consider truncation, solubility tag, or "
                "charge-introducing mutations via --mutation-scan"))
        except ValueError:
            pass
    # Signal-peptide-like N-terminal stretch (heuristic only).
    n_term = hydro[:25]
    if len(n_term) >= 15:
        mean_n, _ = _max_window_mean(n_term, 12)
        level = AMBER if mean_n >= 1.5 else GREEN
        flags.append(_flag(
            "N-terminal hydrophobic stretch (signal-peptide-like "
            "heuristic, not SignalP)", level,
            f"max 12-residue KD mean in first 25 aa: {mean_n:.2f}",
            "amber >=1.5",
            "may be a signal peptide / signal anchor; in cytoplasmic "
            "expression it often causes aggregation or toxicity",
            "consider deleting the predicted signal peptide for "
            "cytoplasmic expression, or use a secretion host/vector"))
    # Cysteines.
    cys = seq.count("C")
    level = RED if cys >= 6 else AMBER if cys >= 3 else GREEN
    flags.append(_flag(
        "cysteine count", level, f"{cys} cysteines",
        "amber >=3, red >=6 (heuristic)",
        "the E. coli cytoplasm is reducing; disulfide-dependent proteins "
        "often misfold/aggregate there",
        "SHuffle/Origami host, periplasmic export, or in-vitro refolding "
        "with redox buffer"))
    # Length.
    level = AMBER if len(seq) > 800 else GREEN
    flags.append(_flag(
        "length", level, f"{len(seq)} aa", "amber >800 aa",
        "very large proteins express/purify less reliably in E. coli",
        "consider domain truncation or a eukaryotic host"))

    if cds:
        cds = cds.upper()
        codons = [cds[i:i + 3] for i in range(0, len(cds) - 2, 3)]
        prot = seq[:len(codons)]
        rare_positions = [i for i, (c, a) in enumerate(zip(codons, prot))
                          if a in CODON_FRACTIONS
                          and CODON_FRACTIONS[a].get(c, 1) < 0.10]
        clusters = sum(
            1 for i in rare_positions
            if sum(1 for j in rare_positions if i <= j < i + 10) >= 3)
        level = RED if clusters else AMBER if rare_positions else GREEN
        flags.append(_flag(
            "rare-codon clusters in CDS", level,
            f"{len(rare_positions)} rare codons, {clusters} cluster(s) "
            "(>=3 within 10 codons)",
            "red: any cluster; amber: any rare codon",
            "rare-codon clusters can stall ribosomes / cause truncation",
            "codon-optimise (this tool does), or use a rare-tRNA host "
            "(e.g. Rosetta)"))
        # GC windows.
        windows = [gc_fraction(cds[i:i + 50])
                   for i in range(0, max(1, len(cds) - 49), 10)]
        lo, hi = min(windows), max(windows)
        level = RED if lo < 0.25 or hi > 0.75 else \
            AMBER if lo < 0.35 or hi > 0.65 else GREEN
        flags.append(_flag(
            "GC windows (50 bp)", level,
            f"min {100*lo:.0f}%, max {100*hi:.0f}%, overall "
            f"{100*gc_fraction(cds):.0f}%",
            "red <25% or >75%; amber <35% or >65%",
            "extreme GC complicates synthesis, PCR and sequencing",
            "synonymous recoding of the extreme window"))
        # Homopolymers / repeats.
        runs = [m.group() for m in re.finditer(r"(.)\1{7,}", cds)]
        repeats = [m.group() for m in
                   re.finditer(r"(.{10,30})\1", cds)]
        level = RED if runs else AMBER if repeats else GREEN
        flags.append(_flag(
            "homopolymers / direct repeats", level,
            f"{len(runs)} homopolymer run(s) >=8 nt; "
            f"{len(repeats)} direct repeat(s) >=10 bp",
            "red: homopolymer >=8; amber: repeat >=10 bp",
            "synthesis/sequencing difficulty and recombination risk",
            "synonymous recoding to break runs/repeats"))
        # 5' structure proxy.
        proxy = _five_prime_structure_proxy(cds, upstream_dna)
        level = RED if proxy["longest_self_complementary_stem_bp"] >= 10 \
            else AMBER if proxy["longest_self_complementary_stem_bp"] >= 8 \
            or proxy["gc_percent"] > 65 else GREEN
        flags.append(_flag(
            "5' mRNA structure proxy (heuristic, not folding)", level,
            f"window GC {proxy['gc_percent']}%, longest self-"
            f"complementary stem {proxy['longest_self_complementary_stem_bp']} bp",
            "red stem >=10 bp; amber stem >=8 bp or GC >65%",
            "strong structure around RBS/start can block translation "
            "initiation",
            "synonymous changes in the first codons to weaken structure; "
            "check RBS spacing in the vector"))

    levels = [f["level"] for f in flags]
    overall = RED if RED in levels else AMBER if AMBER in levels else GREEN
    return {"overall": overall, "flags": flags,
            "solubility": sol,
            "note": "Heuristic triage panel, not a validated predictor. "
                    "Thresholds are rules of thumb; see MODEL_CARD.md for "
                    "the solubility model's real held-out performance."}
