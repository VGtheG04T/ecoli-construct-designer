"""Core sequence-design logic. Standard library only.

Methods summary (see README for sources and limitations):
- Codon choice: greedy, highest synonymous-codon fraction first, using
  approximate E. coli K-12 synonymous fractions derived from the Kazusa
  Codon Usage Database (Nakamura, Gojobori & Ikemura, 2000). A codon is
  skipped if it would create a user-avoided restriction site or a
  homopolymer run of >= 6 nt, when a synonymous alternative avoids it.
- Molecular weight: average residue masses + one water (ProtParam-style).
- pI: Bjellqvist pKa values as applied by ExPASy ProtParam / Biopython,
  solved by bisection on net charge.
- Primer Tm: SantaLucia (1998) unified nearest-neighbour parameters,
  50 mM Na+, 250 nM primer, with the basic formula reported alongside.
"""
from __future__ import annotations

from dataclasses import dataclass, field

AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")

# Approximate synonymous-codon fractions for E. coli K-12 (share of that
# amino acid's codons), rounded from Kazusa Codon Usage Database values.
# They are used only to rank synonymous codons, not as exact frequencies.
CODON_FRACTIONS: dict[str, dict[str, float]] = {
    "A": {"GCT": 0.18, "GCC": 0.26, "GCA": 0.20, "GCG": 0.36},
    "R": {"CGT": 0.38, "CGC": 0.40, "CGA": 0.06, "CGG": 0.10, "AGA": 0.04, "AGG": 0.02},
    "N": {"AAT": 0.45, "AAC": 0.55},
    "D": {"GAT": 0.63, "GAC": 0.37},
    "C": {"TGT": 0.46, "TGC": 0.54},
    "Q": {"CAA": 0.35, "CAG": 0.65},
    "E": {"GAA": 0.69, "GAG": 0.31},
    "G": {"GGT": 0.34, "GGC": 0.40, "GGA": 0.11, "GGG": 0.15},
    "H": {"CAT": 0.57, "CAC": 0.43},
    "I": {"ATT": 0.51, "ATC": 0.39, "ATA": 0.10},
    "L": {"TTA": 0.13, "TTG": 0.13, "CTT": 0.10, "CTC": 0.10, "CTA": 0.04, "CTG": 0.50},
    "K": {"AAA": 0.76, "AAG": 0.24},
    "M": {"ATG": 1.00},
    "F": {"TTT": 0.57, "TTC": 0.43},
    "P": {"CCT": 0.18, "CCC": 0.13, "CCA": 0.20, "CCG": 0.49},
    "S": {"TCT": 0.17, "TCC": 0.15, "TCA": 0.14, "TCG": 0.15, "AGT": 0.16, "AGC": 0.23},
    "T": {"ACT": 0.19, "ACC": 0.40, "ACA": 0.17, "ACG": 0.24},
    "W": {"TGG": 1.00},
    "Y": {"TAT": 0.57, "TAC": 0.43},
    "V": {"GTT": 0.28, "GTC": 0.20, "GTA": 0.15, "GTG": 0.37},
}
STOP_CODON = "TAA"  # most-used stop in E. coli; also avoids amber suppression issues
RARE_FRACTION = 0.10  # synonymous fraction below this is flagged "rare"

RESTRICTION_SITES: dict[str, str] = {
    "NdeI": "CATATG", "NcoI": "CCATGG", "EcoRI": "GAATTC",
    "BamHI": "GGATCC", "HindIII": "AAGCTT", "XhoI": "CTCGAG",
    "SalI": "GTCGAC", "NotI": "GCGGCCGC", "KpnI": "GGTACC",
    "SacI": "GAGCTC", "PstI": "CTGCAG", "SpeI": "ACTAGT",
    "NheI": "GCTAGC", "XbaI": "TCTAGA",
}

# Average residue masses (Da), ProtParam-style.
RESIDUE_MASS = {
    "A": 71.0788, "R": 156.1875, "N": 114.1038, "D": 115.0886,
    "C": 103.1388, "Q": 128.1307, "E": 129.1155, "G": 57.0519,
    "H": 137.1411, "I": 113.1594, "L": 113.1594, "K": 128.1741,
    "M": 131.1926, "F": 147.1766, "P": 97.1167, "S": 87.0782,
    "T": 101.1051, "W": 186.2132, "Y": 163.1760, "V": 99.1326,
}
WATER = 18.01528

# Bjellqvist pKa values as used by ProtParam/Biopython.
PKA = {"D": 4.05, "E": 4.45, "H": 5.98, "C": 9.00, "Y": 10.00,
       "K": 10.00, "R": 12.00, "Nterm": 7.50, "Cterm": 3.55}
PKA_NTERM = {"A": 7.59, "M": 7.00, "S": 6.93, "P": 8.36, "T": 6.82,
             "V": 7.44, "E": 7.70}
PKA_CTERM = {"D": 4.55, "E": 4.75}

_COMPLEMENT = str.maketrans("ACGT", "TGCA")


def clean_protein(raw: str) -> str:
    """Extract a protein sequence from raw text or FASTA; validate it."""
    lines = [ln.strip() for ln in raw.strip().splitlines()
             if ln.strip() and not ln.startswith(">")]
    seq = "".join(lines).upper().replace(" ", "").replace("-", "")
    if seq.endswith("*"):
        seq = seq[:-1]
    if not seq:
        raise ValueError("empty protein sequence")
    bad = sorted(set(seq) - AMINO_ACIDS)
    if bad:
        raise ValueError(
            f"unsupported residue(s) {''.join(bad)}: only the 20 standard "
            "amino acids are handled (no X/B/Z/U/O, no internal stop)")
    return seq


def parse_fasta(text: str) -> tuple[str, str]:
    """Parse a single-record protein FASTA into (name, sequence).

    Multi-record files are rejected rather than silently
    concatenated; use --variants/--reference for several proteins.
    A file with no header is treated as a raw sequence.
    """
    name, seq_lines, records = "construct", [], 0
    for ln in text.splitlines():
        ln = ln.strip()
        if ln.startswith(">"):
            records += 1
            if records > 1:
                raise ValueError(
                    "FASTA file has more than one record; expected a "
                    "single target protein (use --variants or "
                    "--reference for additional proteins)")
            name = ln[1:].split()[0] if ln[1:].strip() else name
        elif ln:
            seq_lines.append(ln)
    if not seq_lines:
        raise ValueError("FASTA file contains no sequence")
    return name, clean_protein("\n".join(seq_lines))


def gc_fraction(dna: str) -> float:
    return (dna.count("G") + dna.count("C")) / len(dna) if dna else 0.0


def _creates_motif(prefix: str, codon: str, motifs: list[str]) -> bool:
    tail = prefix[-(max((len(m) for m in motifs), default=1) - 1):] + codon \
        if motifs else codon
    return any(m in tail for m in motifs)


def _homopolymer(prefix: str, codon: str, limit: int = 6) -> bool:
    s = prefix + codon
    run = 1
    for i in range(len(s) - 1, 0, -1):
        if s[i] == s[i - 1]:
            run += 1
            if run >= limit:
                return True
        else:
            break
    return False


def codon_optimise(protein: str, avoid_sites: list[str] | None = None,
                   avoid_motifs: list[str] | None = None) -> str:
    """Greedy E. coli codon optimisation; returns CDS without stop codon.

    ``avoid_motifs`` are raw DNA motifs (either strand should be listed
    explicitly) to keep out of the CDS synonymously where possible —
    used e.g. for Golden Gate domestication (BsaI/BsmBI sites).
    """
    motifs = [RESTRICTION_SITES[s] for s in (avoid_sites or [])]
    motifs += [m.upper() for m in (avoid_motifs or [])]
    dna = ""
    for aa in protein:
        def score(item: tuple[str, float]) -> float:
            codon, frac = item
            window = (dna + codon)[-30:]
            if len(window) < 15:
                return frac
            gc = gc_fraction(window)
            # Soft GC balancing: penalise codons pushing the local
            # 30 bp window outside 40-60% GC. Frequency still dominates
            # for large differences, so rare codons stay avoided.
            return frac - 0.8 * max(0.0, gc - 0.60) \
                        - 0.8 * max(0.0, 0.40 - gc)

        ranked = sorted(CODON_FRACTIONS[aa].items(), key=lambda kv: -score(kv))
        chosen = ranked[0][0]
        for codon, _frac in ranked:
            if not _creates_motif(dna, codon, motifs) \
                    and not _homopolymer(dna, codon):
                chosen = codon
                break
        dna += chosen
    return dna


def translate(dna: str) -> str:
    table = {c: aa for aa, codons in CODON_FRACTIONS.items() for c in codons}
    table.update({"TAA": "*", "TAG": "*", "TGA": "*"})
    return "".join(table[dna[i:i + 3]] for i in range(0, len(dna) - 2, 3))


def reverse_complement(dna: str) -> str:
    return dna.translate(_COMPLEMENT)[::-1]


def find_sites(dna: str, enzymes: list[str] | None = None) -> dict[str, list[int]]:
    """1-based start positions of each enzyme site present in dna."""
    names = enzymes or list(RESTRICTION_SITES)
    out: dict[str, list[int]] = {}
    for name in names:
        site, hits, start = RESTRICTION_SITES[name], [], 0
        while (i := dna.find(site, start)) != -1:
            hits.append(i + 1)
            start = i + 1
        if hits:
            out[name] = hits
    return out


def molecular_weight(protein: str) -> float:
    """Average molecular weight in Da (free termini, reduced cysteines)."""
    return sum(RESIDUE_MASS[aa] for aa in protein) + WATER


def _net_charge(protein: str, ph: float) -> float:
    pos = {"K": 0, "R": 0, "H": 0}
    neg = {"D": 0, "E": 0, "C": 0, "Y": 0}
    for aa in protein:
        if aa in pos:
            pos[aa] += 1
        elif aa in neg:
            neg[aa] += 1
    charge = 1.0 / (1.0 + 10 ** (ph - PKA_NTERM.get(protein[0], PKA["Nterm"])))
    charge -= 1.0 / (1.0 + 10 ** (PKA_CTERM.get(protein[-1], PKA["Cterm"]) - ph))
    for aa, n in pos.items():
        charge += n / (1.0 + 10 ** (ph - PKA[aa]))
    for aa, n in neg.items():
        charge -= n / (1.0 + 10 ** (PKA[aa] - ph))
    return charge


def isoelectric_point(protein: str) -> float:
    lo, hi = 0.0, 14.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if _net_charge(protein, mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def suggested_gel_percent(mw_kda: float) -> str:
    if mw_kda < 15:
        return "15% (or 4-20% gradient)"
    if mw_kda < 40:
        return "12%"
    if mw_kda < 80:
        return "10%"
    return "8% (or 4-20% gradient)"


def primer_tm(dna: str) -> float:
    """Basic Tm estimate in °C (see module docstring)."""
    gc = dna.count("G") + dna.count("C")
    if len(dna) < 14:
        return 2 * (len(dna) - gc) + 4 * gc
    return 64.9 + 41.0 * (gc - 16.4) / len(dna)


# SantaLucia (1998) unified NN parameters: (dH kcal/mol, dS cal/mol/K)
_NN = {
    "AA": (-7.9, -22.2), "TT": (-7.9, -22.2), "AT": (-7.2, -20.4),
    "TA": (-7.2, -21.3), "CA": (-8.5, -22.7), "TG": (-8.5, -22.7),
    "GT": (-8.4, -22.4), "AC": (-8.4, -22.4), "CT": (-7.8, -21.0),
    "AG": (-7.8, -21.0), "GA": (-8.2, -22.2), "TC": (-8.2, -22.2),
    "CG": (-10.6, -27.2), "GC": (-9.8, -24.4), "GG": (-8.0, -19.9),
    "CC": (-8.0, -19.9),
}


def primer_tm_nn(dna: str, na_mm: float = 50.0, mg_mm: float = 1.5,
                 dntp_mm: float = 0.2,
                 primer_nm: float = 250.0) -> float:
    """Nearest-neighbour Tm in °C (SantaLucia 1998 unified parameters).

    Initiation terms per terminal base pair, symmetry correction for
    self-complementary sequences, SantaLucia salt correction, with
    Mg2+ converted to a monovalent equivalent (von Ahsen et al. 2001:
    [Na+]eq = [Na+] + 120*sqrt([Mg2+] - [dNTP]), mM). Defaults mimic a
    typical PCR buffer. No DMSO correction.
    """
    import math
    dh = ds = 0.0
    for i in range(len(dna) - 1):
        h, s_ = _NN[dna[i:i + 2]]
        dh += h
        ds += s_
    for end in (dna[0], dna[-1]):
        if end in "GC":
            dh += 0.1
            ds += -2.8
        else:
            dh += 2.3
            ds += 4.1
    if dna == reverse_complement(dna):
        ds += -1.4
    na_eq_mm = na_mm + (120.0 * math.sqrt(mg_mm - dntp_mm)
                        if mg_mm > dntp_mm else 0.0)
    ds += 0.368 * (len(dna) - 1) * math.log(na_eq_mm / 1000.0)
    r = 1.987  # cal/mol/K
    tm_k = (1000.0 * dh) / (ds + r * math.log(primer_nm / 1e9 / 4.0))
    return tm_k - 273.15


def _three_prime_complementarity(a: str, b: str) -> int:
    """Longest run where a's 3' end is complementary to somewhere in b.

    Simple heuristic screen for primer-dimer / hairpin risk: a run of
    >= 4 at the 3' end is worth a proper check before ordering.
    """
    best = 0
    rc_b = reverse_complement(b)
    for k in range(3, min(len(a), len(b)) + 1):
        if a[-k:] in rc_b:
            best = k
    return best


def _gene_specific(template: str, target_tm: float = 60.0,
                   min_len: int = 18, max_len: int = 30) -> str:
    """Shortest prefix of template reaching target_tm (within bounds)."""
    best = template[:min_len]
    for n in range(min_len, min(max_len, len(template)) + 1):
        best = template[:n]
        if primer_tm_nn(best) >= target_tm:
            break
    return best


@dataclass
class Construct:
    name: str
    input_protein: str
    construct_protein: str
    cds: str                     # stop included unless include_stop=False
    flank5: str | None
    flank3: str | None
    his_tag: str
    internal_sites: dict[str, list[int]]
    primers: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    include_stop: bool = True

    @property
    def insert_dna(self) -> str:
        dna = self.cds
        if self.flank5:
            dna = RESTRICTION_SITES[self.flank5] + dna
        if self.flank3:
            dna = dna + RESTRICTION_SITES[self.flank3]
        return dna

    def report(self) -> dict:
        mw = molecular_weight(self.construct_protein)
        codons = [self.cds[i:i + 3] for i in range(0, 3 * len(self.construct_protein), 3)]
        rare = [c for c, aa in zip(codons, self.construct_protein)
                if CODON_FRACTIONS[aa][c] < RARE_FRACTION]
        windows = [gc_fraction(self.cds[i:i + 30])
                   for i in range(0, max(1, len(self.cds) - 29))]
        return {
            "name": self.name,
            "input_length_aa": len(self.input_protein),
            "construct_length_aa": len(self.construct_protein),
            "his_tag": self.his_tag,
            "flank5": self.flank5, "flank3": self.flank3,
            "construct_protein": self.construct_protein,
            "cds_with_stop": self.cds,
            "include_stop": self.include_stop,
            "insert_dna_with_flanks": self.insert_dna,
            "cds_length_bp": len(self.cds),
            "gc_percent": round(100 * gc_fraction(self.cds), 1),
            "gc_30bp_window_min_percent": round(100 * min(windows), 1),
            "gc_30bp_window_max_percent": round(100 * max(windows), 1),
            "rare_codons_in_optimised_cds": len(rare),
            "internal_restriction_sites_in_cds": self.internal_sites,
            "molecular_weight_da": round(mw, 1),
            "molecular_weight_kda": round(mw / 1000, 2),
            "theoretical_pi": round(isoelectric_point(self.construct_protein), 2),
            "expected_sds_page_band_kda": round(mw / 1000, 1),
            "suggested_gel": suggested_gel_percent(mw / 1000),
            "primers": self.primers,
            "warnings": self.warnings,
        }


def design(name: str, protein: str, his_tag: str = "c",
           flank5: str | None = None, flank3: str | None = None,
           avoid_sites: list[str] | None = None,
           linker: str = "GGS", clamp: str = "GCGC",
           include_stop: bool = True) -> Construct:
    for enz in [flank5, flank3, *(avoid_sites or [])]:
        if enz is not None and enz not in RESTRICTION_SITES:
            raise ValueError(f"unknown enzyme {enz!r}; choose from "
                             + ", ".join(sorted(RESTRICTION_SITES)))
    if his_tag not in ("n", "c", "both", "none"):
        raise ValueError("his_tag must be n, c, both or none")

    warnings: list[str] = []
    construct = protein
    if his_tag in ("n", "both"):
        # Extra initiator Met, His6, short linker; input sequence kept whole.
        construct = "MHHHHHH" + linker + construct
    elif not construct.startswith("M"):
        construct = "M" + construct
        warnings.append("input did not start with M; an initiator Met was added")
    if his_tag in ("c", "both"):
        construct = construct + linker + "HHHHHH"

    avoid = list(avoid_sites or [])
    for enz in (flank5, flank3):
        if enz and enz not in avoid:
            avoid.append(enz)  # flanking enzymes must not cut internally
    cds = codon_optimise(construct, avoid) + (STOP_CODON if include_stop else "")
    internal = find_sites(cds)

    if flank5 in ("NdeI", "NcoI"):
        warnings.append(
            f"{flank5} site contains its own ATG; check the vector frame — "
            "the insert as written also carries the CDS start codon")
    for enz in (flank5, flank3):
        if enz and enz in internal:
            warnings.append(f"{enz} still occurs inside the CDS at "
                            f"{internal[enz]} (unavoidable synonymously?)")

    fwd_gene = _gene_specific(cds)
    rev_gene = _gene_specific(reverse_complement(cds))
    fwd = clamp + (RESTRICTION_SITES[flank5] if flank5 else "") + fwd_gene
    rev = clamp + (RESTRICTION_SITES[flank3] if flank3 else "") + rev_gene
    primers = {
        "forward": {"sequence": fwd, "length_nt": len(fwd),
                    "gc_percent": round(100 * gc_fraction(fwd), 1),
                    "tm_full_c": round(primer_tm(fwd), 1),
                    "tm_gene_specific_c": round(primer_tm(fwd_gene), 1),
                    "tm_gene_specific_nn_c": round(primer_tm_nn(fwd_gene), 1)},
        "reverse": {"sequence": rev, "length_nt": len(rev),
                    "gc_percent": round(100 * gc_fraction(rev), 1),
                    "tm_full_c": round(primer_tm(rev), 1),
                    "tm_gene_specific_c": round(primer_tm(rev_gene), 1),
                    "tm_gene_specific_nn_c": round(primer_tm_nn(rev_gene), 1)},
        "amplicon_length_bp": len(clamp) * 2
            + (len(RESTRICTION_SITES[flank5]) if flank5 else 0)
            + (len(RESTRICTION_SITES[flank3]) if flank3 else 0) + len(cds),
        "three_prime_complementarity": {
            "forward_vs_reverse": _three_prime_complementarity(fwd, rev),
            "reverse_vs_forward": _three_prime_complementarity(rev, fwd),
            "forward_self": _three_prime_complementarity(fwd, fwd),
            "reverse_self": _three_prime_complementarity(rev, rev),
            "note": "heuristic screen; >=4 nt at a 3' end warrants a "
                    "proper hairpin/dimer check before ordering",
        },
        "note": "tm_gene_specific_nn_c is the SantaLucia nearest-"
                "neighbour estimate (50 mM Na+, 1.5 mM Mg2+, 250 nM primer, no "
                "correction) used to size the gene-specific part; "
                "tm_gene_specific_c is the basic formula for comparison.",
    }
    return Construct(name, protein, construct, cds, flank5, flank3,
                     his_tag, internal, primers, warnings, include_stop)
