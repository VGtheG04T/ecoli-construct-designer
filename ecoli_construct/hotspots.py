"""Aggregation hotspot map: heuristic per-residue track (v1.0).

A sliding-window proxy for aggregation-prone regions, combining
published per-residue scales:

- Kyte & Doolittle (1982) hydropathy (``HYDROPATHY`` in
  solubility.py);
- Chou & Fasman (1978) beta-sheet propensity;
- a penalty for charged residues (Asp/Glu/Lys/Arg), which
  disfavour aggregation in the windows they occupy.

Window score (default window 7 aa)::

    mean hydropathy + 1.5 * (mean beta propensity - 1.0)
                    - 0.8 * charged fraction

This is a transparent heuristic in the spirit of window-based
aggregation predictors. It is NOT TANGO, AGGRESCAN, CamSol or any
other published predictor, has not been validated against
aggregation measurements, and knows nothing about structure:
hydrophobic core residues of a well-folded protein (e.g. GFP's
beta barrel) score as "hotspots" even though they are buried and
harmless in the folded state. Use it to see *where* a sequence is
hydrophobic/beta-prone and to focus mutation/truncation ideas,
not as an aggregation measurement.
"""
from __future__ import annotations

from .core import clean_protein
from .solubility import HYDROPATHY, _CF_BETA

DEFAULT_WINDOW = 7
DEFAULT_THRESHOLD = 1.5

CAVEATS = [
    "Heuristic window score (Kyte-Doolittle hydropathy + "
    "Chou-Fasman beta propensity - charged-residue penalty). "
    "Not TANGO/AGGRESCAN/CamSol, not validated against "
    "aggregation measurements, no wet-lab validation.",
    "Structure-blind: buried hydrophobic core residues score "
    "high even when harmless in the folded protein. Treat "
    "regions as places to inspect, not proven aggregation sites.",
]


def _window_score(window_seq: str) -> float:
    n = len(window_seq)
    kd = sum(HYDROPATHY[a] for a in window_seq) / n
    beta = sum(_CF_BETA[a] for a in window_seq) / n
    charged = sum(a in "DEKR" for a in window_seq) / n
    return kd + 1.5 * (beta - 1.0) - 0.8 * charged


def aggregation_hotspots(protein: str, window: int = DEFAULT_WINDOW,
                         threshold: float = DEFAULT_THRESHOLD,
                         top: int = 10) -> dict:
    """Per-residue hotspot track + merged hotspot regions.

    The per-residue track is the maximum window score covering
    each residue. Regions are maximal spans covered by windows
    scoring at or above ``threshold``, ranked by peak window
    score; at most ``top`` are reported.
    """
    if window < 3:
        raise ValueError("hotspot window must be at least 3 residues")
    if top < 1:
        raise ValueError("hotspot top count must be at least 1")
    seq = clean_protein(protein)
    if len(seq) < window:
        raise ValueError(
            f"protein is {len(seq)} aa, shorter than the "
            f"{window}-residue hotspot window")
    window_scores = [
        _window_score(seq[i:i + window])
        for i in range(len(seq) - window + 1)
    ]
    track = [max(window_scores[max(0, i - window + 1):
                               min(len(window_scores), i + 1)])
             for i in range(len(seq))]
    # Merge spans covered by above-threshold windows.
    regions = []
    start = None
    peak = None
    for i, score in enumerate(window_scores):
        if score >= threshold:
            if start is None:
                start, peak = i, score
            else:
                peak = max(peak, score)
        elif start is not None:
            regions.append((start, i - 1 + window, peak))
            start = None
    if start is not None:
        regions.append((start, len(seq), peak))
    # Adjacent above-threshold runs can still overlap in span
    # (window width); merge overlapping/adjacent spans.
    merged: list[list] = []
    for lo, hi, peak_score in regions:
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
            merged[-1][2] = max(merged[-1][2], peak_score)
        else:
            merged.append([lo, hi, peak_score])
    region_dicts = []
    for lo, hi, peak_score in merged:  # 0-based lo, exclusive hi
        span = seq[lo:hi]
        region_dicts.append({
            "start": lo + 1,
            "end": hi,
            "length_aa": hi - lo,
            "sequence": span,
            "peak_window_score": round(peak_score, 2),
            "mean_hydropathy_kd": round(
                sum(HYDROPATHY[a] for a in span) / len(span), 2),
        })
    region_dicts.sort(key=lambda r: -r["peak_window_score"])
    return {
        "length_aa": len(seq),
        "window_aa": window,
        "threshold": threshold,
        "method": "window score = mean Kyte-Doolittle hydropathy "
                  "+ 1.5*(mean Chou-Fasman beta propensity - 1) "
                  "- 0.8*charged fraction; per-residue track is "
                  "the max window score covering each residue",
        "peak_score": round(max(window_scores), 2),
        "regions": region_dicts[:top],
        "n_regions_total": len(region_dicts),
        "track": [round(v, 3) for v in track],
        "caveats": CAVEATS,
    }


def hotspot_positions(report: dict) -> set[int]:
    """1-based positions inside any reported hotspot region."""
    positions: set[int] = set()
    for region in report["regions"]:
        positions.update(range(region["start"], region["end"] + 1))
    return positions


def format_hotspot_track(protein: str, report: dict,
                         width: int = 60) -> str:
    """Text track: sequence lines with '^' under hotspot residues."""
    seq = clean_protein(protein)
    marked = hotspot_positions(report)
    lines = []
    for i in range(0, len(seq), width):
        chunk = seq[i:i + width]
        marks = "".join("^" if (i + j + 1) in marked else " "
                        for j in range(len(chunk)))
        lines.append(f"{i + 1:>5} {chunk}")
        lines.append(f"      {marks}")
    return "\n".join(lines)


def hotspots_svg(protein: str, report: dict,
                 width: int = 900, height: int = 260) -> str:
    """Standalone SVG of the per-residue track + region spans."""
    seq = clean_protein(protein)
    track = report["track"]
    threshold = report["threshold"]
    lo = min(min(track), 0.0)
    hi = max(max(track), threshold)
    pad = 0.1 * (hi - lo or 1.0)
    lo, hi = lo - pad, hi + pad
    left, right, top_m, bottom = 48, 12, 28, 36
    plot_w = width - left - right
    plot_h = height - top_m - bottom

    def x(pos: int) -> float:  # 1-based residue -> pixel
        return left + plot_w * (pos - 1) / max(1, len(seq) - 1)

    def y(score: float) -> float:
        return top_m + plot_h * (hi - score) / (hi - lo)

    points = " ".join(f"{x(i + 1):.1f},{y(v):.1f}"
                      for i, v in enumerate(track))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        "<title>Aggregation hotspot heuristic track</title>",
        f'<rect width="{width}" height="{height}" fill="white"/>',
        f'<text x="{left}" y="18" font-family="sans-serif" '
        f'font-size="14">Aggregation hotspot score by residue '
        f'(heuristic, window {report["window_aa"]} aa)</text>',
    ]
    for region in report["regions"]:
        parts.append(
            f'<rect x="{x(region["start"]):.1f}" y="{top_m}" '
            f'width="{max(2.0, x(region["end"]) - x(region["start"])):.1f}" '
            f'height="{plot_h}" fill="#f4a259" opacity="0.35"/>')
    parts += [
        f'<line x1="{left}" y1="{y(threshold):.1f}" '
        f'x2="{left + plot_w}" y2="{y(threshold):.1f}" '
        f'stroke="#c0392b" stroke-dasharray="5,4"/>',
        f'<text x="{left + 4}" y="{y(threshold) - 4:.1f}" '
        f'font-family="sans-serif" font-size="11" '
        f'fill="#c0392b">threshold {threshold}</text>',
        f'<line x1="{left}" y1="{y(0):.1f}" x2="{left + plot_w}" '
        f'y2="{y(0):.1f}" stroke="#999"/>',
        f'<polyline points="{points}" fill="none" '
        f'stroke="#2456a6" stroke-width="1.6"/>',
        f'<text x="{left}" y="{height - 12}" '
        f'font-family="sans-serif" font-size="11">residue 1</text>',
        f'<text x="{left + plot_w - 70}" y="{height - 12}" '
        f'font-family="sans-serif" font-size="11">'
        f'residue {len(seq)}</text>',
        f'<text x="4" y="{y(hi - pad) + 4:.1f}" '
        f'font-family="sans-serif" font-size="11">'
        f'{hi - pad:.1f}</text>',
        f'<text x="4" y="{y(lo + pad) + 4:.1f}" '
        f'font-family="sans-serif" font-size="11">'
        f'{lo + pad:.1f}</text>',
        "</svg>",
    ]
    return "\n".join(parts) + "\n"
