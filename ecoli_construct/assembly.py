"""Gibson and Golden Gate assembly design (stdlib only).

Gibson: linearise the vector at a chosen position or single-cutter
enzyme site, design insert primers carrying overlaps identical to the
backbone ends (overlap length extended until its NN Tm reaches ~60 C),
and simulate the assembled circular plasmid.

Golden Gate: BsaI (GGTCTC 1/5) / BsmBI (CGTCTC 1/5). Primers add
clamp + Type IIS site + spacer + 4 nt overhang. If the destination
vector carries the usual inward-facing pair of sites flanking a
stuffer, the overhangs are read from the vector and the assembled
plasmid is simulated; otherwise overhangs are user-supplied/default
and only the insert fragment is designed. Internal Type IIS sites in
the CDS are flagged and removed synonymously where possible
(domestication) by re-optimising codons with those motifs avoided.

Honest limits: overhang fidelity checks are basic heuristics
(palindromic / repeated / reverse-complement overhangs, GC extremes).
No ligation-fidelity matrix (e.g. Potapov et al.) is modelled, no
multi-fragment assembly, and primer hairpin/dimer analysis is the
same 3'-complementarity heuristic as elsewhere. Verify the final
plasmid in an editor and by sequencing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .core import (Construct, RESTRICTION_SITES, _gene_specific,
                   _three_prime_complementarity, codon_optimise,
                   gc_fraction, primer_tm_nn, reverse_complement,
                   translate)
from .vector import _circular_find

TYPE_IIS = {"BsaI": "GGTCTC", "BsmBI": "CGTCTC"}


@dataclass
class AssemblyResult:
    method: str
    plasmid_name: str
    plasmid_dna: str | None
    insert_start: int | None      # 0-based in plasmid_dna
    insert_end: int | None
    primers: dict
    checks: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def report(self) -> dict:
        return {
            "method": self.method,
            "plasmid_name": self.plasmid_name,
            "plasmid_length_bp": len(self.plasmid_dna) if self.plasmid_dna else None,
            "insert_position_1based": (
                [self.insert_start + 1, self.insert_end]
                if self.insert_start is not None else None),
            "primers": self.primers,
            "checks": self.checks,
            "warnings": self.warnings,
        }

    def to_fasta(self) -> str:
        if not self.plasmid_dna:
            raise ValueError("no assembled plasmid simulated")
        lines = [self.plasmid_dna[i:i + 60]
                 for i in range(0, len(self.plasmid_dna), 60)]
        return f">{self.plasmid_name}\n" + "\n".join(lines) + "\n"

    def to_genbank(self, construct: Construct) -> str:
        if not self.plasmid_dna:
            raise ValueError("no assembled plasmid simulated")
        n = len(self.plasmid_dna)
        cds_start = self.insert_start
        # CDS may be offset by scar bases; locate it exactly.
        idx = (self.plasmid_dna + self.plasmid_dna).find(construct.cds)
        if idx != -1 and idx < n:
            cds_start = idx
        cds_end = cds_start + len(construct.cds)
        out = [f"LOCUS       {self.plasmid_name[:16]:<16} {n} bp    DNA     "
               f"circular SYN 01-JAN-2027",
               f"DEFINITION  {self.plasmid_name}: {construct.name} insert "
               f"({self.method} assembly simulation, verify by sequencing)",
               "ACCESSION   .", "FEATURES             Location/Qualifiers",
               f"     {'source':<16}1..{n}",
               '                     /organism="synthetic construct"',
               '                     /mol_type="other DNA"',
               f"     {'CDS':<16}{cds_start + 1}..{cds_end}",
               f'                     /label="{construct.name}"',
               f'                     /note="{self.method} insert; '
               f'His-tag: {construct.his_tag}"',
               "ORIGIN"]
        for i in range(0, n, 60):
            chunk = self.plasmid_dna[i:i + 60].lower()
            grouped = " ".join(chunk[j:j + 10]
                               for j in range(0, len(chunk), 10))
            out.append(f"{i + 1:>9} {grouped}")
        out.append("//")
        return "\n".join(out) + "\n"


def _primer_entry(seq: str, gene_specific: str, extra: dict) -> dict:
    return {"sequence": seq, "length_nt": len(seq),
            "gc_percent": round(100 * gc_fraction(seq), 1),
            "tm_gene_specific_nn_c": round(primer_tm_nn(gene_specific), 1),
            **extra}


def _frame_checks(plasmid: str, cds_start: int, construct: Construct,
                  checks: dict, warnings: list[str]) -> None:
    cds = plasmid[cds_start:cds_start + len(construct.cds)]
    checks["cds_intact_in_plasmid"] = cds == construct.cds
    prot = translate(cds)
    checks["cds_translates_to_construct"] = (
        prot.rstrip("*") == construct.construct_protein)
    doubled = plasmid + plasmid
    upstream = doubled[cds_start + len(plasmid) - 40:cds_start + len(plasmid)]
    checks["junction_upstream_40bp"] = upstream
    down = cds_start + len(construct.cds)
    checks["junction_downstream_40bp"] = doubled[down:down + 40]
    if not any(m in upstream for m in ("AGGAGG", "GGAGG", "AAGGAG", "AGGAG")):
        warnings.append("no Shine-Dalgarno motif in the 40 bp upstream of "
                        "the insert ATG in the assembled plasmid; check "
                        "the vector RBS / insertion point")


# ---------------------------------------------------------------- Gibson
def gibson_assembly(construct: Construct, vector_name: str,
                    vector_dna: str, enzyme: str | None = None,
                    position: int | None = None,
                    overlap_min: int = 20, overlap_max: int = 40
                    ) -> AssemblyResult:
    """Simulate Gibson insertion of construct.cds into a linearised vector.

    Exactly one of ``enzyme`` (single cutter; insertion point at the
    start of its recognition site, site retained downstream of the
    insert) or ``position`` (1-based insertion point: insert goes
    between position-1 and position) must be given.
    """
    if bool(enzyme) == bool(position):
        raise ValueError("give exactly one of enzyme / position")
    warnings: list[str] = []
    if enzyme:
        if enzyme not in RESTRICTION_SITES:
            raise ValueError(f"unknown enzyme {enzyme!r}")
        cuts = _circular_find(vector_dna, RESTRICTION_SITES[enzyme])
        if len(cuts) != 1:
            raise ValueError(f"{enzyme} cuts {vector_name} {len(cuts)} "
                             "times; Gibson linearisation needs exactly 1")
        cut = cuts[0]
        lin = f"{enzyme} site at {cut + 1}"
    else:
        if not 1 <= position <= len(vector_dna):
            raise ValueError("position out of range")
        cut = position - 1
        lin = f"position {position}"
    backbone = vector_dna[cut:] + vector_dna[:cut]
    plasmid = backbone + construct.cds
    insert_start = len(backbone)

    def overlap(seq_end: str) -> str:
        # Shortest suffix/prefix reaching Tm ~60, within bounds.
        best = seq_end[-overlap_min:] if len(seq_end) >= overlap_min else seq_end
        for n in range(overlap_min, overlap_max + 1):
            cand = seq_end[-n:]
            best = cand
            if primer_tm_nn(cand) >= 60.0:
                break
        return best

    ov_left = overlap(backbone)                 # upstream backbone end
    ov_right_full = backbone[:overlap_max]
    ov_right = ov_right_full[:overlap_min]
    for n in range(overlap_min, overlap_max + 1):
        ov_right = backbone[:n]
        if primer_tm_nn(ov_right) >= 60.0:
            break

    fwd_gene = _gene_specific(construct.cds)
    rev_gene = _gene_specific(reverse_complement(construct.cds))
    fwd = ov_left + fwd_gene
    rev = reverse_complement(ov_right) + rev_gene
    primers = {
        "forward": _primer_entry(fwd, fwd_gene, {
            "overlap_bp": len(ov_left),
            "overlap_tm_nn_c": round(primer_tm_nn(ov_left), 1)}),
        "reverse": _primer_entry(rev, rev_gene, {
            "overlap_bp": len(ov_right),
            "overlap_tm_nn_c": round(primer_tm_nn(ov_right), 1)}),
        "amplicon_length_bp": len(ov_left) + len(construct.cds) + len(ov_right),
        "three_prime_complementarity": {
            "forward_vs_reverse": _three_prime_complementarity(fwd, rev),
            "reverse_vs_forward": _three_prime_complementarity(rev, fwd)},
        "note": "order these to PCR the insert with backbone overlaps; "
                "linearise the vector separately (digest or PCR)",
    }
    if primer_tm_nn(ov_left) < 55 or primer_tm_nn(ov_right) < 55:
        warnings.append("an overlap Tm is <55 C even at maximum length; "
                        "Gibson efficiency may suffer — consider a "
                        "different insertion point")
    checks = {"linearisation": lin, "backbone_length_bp": len(backbone)}
    _frame_checks(plasmid, insert_start, construct, checks, warnings)
    return AssemblyResult(
        method="Gibson", plasmid_name=f"{vector_name}-{construct.name}",
        plasmid_dna=plasmid, insert_start=insert_start,
        insert_end=insert_start + len(construct.cds),
        primers=primers, checks=checks, warnings=warnings)


# ------------------------------------------------------------ Golden Gate
def _type_iis_sites(dna: str, enzyme: str) -> list[tuple[int, str]]:
    """(0-based start, '+'/'-') for recognition sites, circular."""
    site = TYPE_IIS[enzyme]
    return ([(i, "+") for i in _circular_find(dna, site)]
            + [(i, "-") for i in _circular_find(dna, reverse_complement(site))])


def overhang_warnings(overhangs: list[str]) -> list[str]:
    """Basic fidelity heuristics for a set of 4 nt overhangs."""
    out = []
    for oh in overhangs:
        if oh == reverse_complement(oh):
            out.append(f"overhang {oh} is palindromic — it can ligate to "
                       "itself / in either orientation; avoid if possible")
        if oh in ("AAAA", "TTTT", "GGGG", "CCCC"):
            out.append(f"overhang {oh} is a homopolymer — poor fidelity")
        gc = gc_fraction(oh)
        if gc == 0 or gc == 1:
            out.append(f"overhang {oh} is {'0%' if gc == 0 else '100%'} GC "
                       "— ligation fidelity/efficiency may suffer")
    if len(set(overhangs)) != len(overhangs):
        out.append("repeated overhang in the set — fragments can "
                   "misassemble")
    for i, a in enumerate(overhangs):
        for b in overhangs[i + 1:]:
            if a == reverse_complement(b):
                out.append(f"overhangs {a} and {b} are reverse complements "
                           "— they will cross-ligate")
            mismatches = sum(x != y for x, y in zip(a, reverse_complement(b)))
            if mismatches == 1:
                out.append(f"overhangs {a} and {b} differ by one base from "
                           "being reverse complements — cross-ligation risk")
    return out


def domesticate(construct: Construct, enzyme: str) -> tuple[str, dict]:
    """Return CDS with internal Type IIS sites removed synonymously.

    Re-optimises the construct protein avoiding both strands' motifs.
    Reports sites before/after; any that remain (e.g. spanning the stop
    or unavoidable) are flagged by the caller.
    """
    site = TYPE_IIS[enzyme]
    motifs = [site, reverse_complement(site)]

    def find(cds: str) -> list[dict]:
        hits = []
        for motif, strand in ((site, "+"), (reverse_complement(site), "-")):
            start = 0
            while (i := cds.find(motif, start)) != -1:
                hits.append({"position_1based": i + 1, "strand": strand})
                start = i + 1
        return sorted(hits, key=lambda h: h["position_1based"])

    before = find(construct.cds)
    if not before:
        return construct.cds, {"internal_sites_before": [],
                               "internal_sites_after": [],
                               "domesticated": False}
    cds = codon_optimise(construct.construct_protein,
                         avoid_motifs=motifs)
    cds += "TAA" if construct.include_stop else ""
    after = find(cds)
    return cds, {"internal_sites_before": before,
                 "internal_sites_after": after,
                 "domesticated": True,
                 "protein_unchanged": translate(cds).rstrip("*")
                 == construct.construct_protein}


def golden_gate_assembly(construct: Construct, enzyme: str = "BsaI",
                         vector_name: str | None = None,
                         vector_dna: str | None = None,
                         overhang5: str | None = None,
                         overhang3: str | None = None,
                         clamp: str = "GCGC", spacer: str = "A"
                         ) -> AssemblyResult:
    """Design Golden Gate primers; simulate assembly if vector given.

    Destination-vector geometry assumed: backbone - overhang5 - spacer -
    reverse site - stuffer - forward site - spacer - overhang3 - backbone
    (sites leave with the stuffer). Overhangs are read from the vector
    in that case. Without a vector, overhangs default to the CDS ends
    (scarless) unless supplied.
    """
    if enzyme not in TYPE_IIS:
        raise ValueError(f"enzyme must be one of {sorted(TYPE_IIS)}")
    site = TYPE_IIS[enzyme]
    warnings: list[str] = []
    cds, dom = domesticate(construct, enzyme)
    if dom["internal_sites_after"]:
        warnings.append(f"internal {enzyme} site(s) remain after synonymous "
                        f"domestication: {dom['internal_sites_after']} — "
                        "this insert cannot be Golden-Gate cloned with "
                        f"{enzyme} without further changes")
    elif dom["domesticated"]:
        warnings.append(f"internal {enzyme} site(s) at "
                        f"{[h['position_1based'] for h in dom['internal_sites_before']]} "
                        "removed synonymously (protein unchanged); the "
                        "domesticated CDS differs from the standard design")

    plasmid = None
    insert_start = insert_end = None
    checks: dict = {"domestication": dom}
    scar5 = scar3 = ""
    if vector_dna:
        sites = sorted(_type_iis_sites(vector_dna, enzyme))
        if len(sites) != 2:
            raise ValueError(
                f"expected exactly 2 {enzyme} sites in {vector_name}, "
                f"found {len(sites)}: {sites}")
        # Rotate so the reverse site (left, stuffer side) comes first.
        doubled = vector_dna + vector_dna
        rev_sites = [i for i, s in sites if s == "-"]
        fwd_sites = [i for i, s in sites if s == "+"]
        if len(rev_sites) != 1 or len(fwd_sites) != 1:
            raise ValueError(
                f"destination vector should carry one forward and one "
                f"reverse {enzyme} site flanking the stuffer; found {sites}")
        r = rev_sites[0]
        # Left overhang: 4 nt upstream of spacer+reverse site.
        left_oh = doubled[r - 5:r - 1] if r >= 5 else \
            (vector_dna + vector_dna)[len(vector_dna) + r - 5:
                                     len(vector_dna) + r - 1]
        f = fwd_sites[0]
        # Right overhang: 4 nt downstream of forward site + spacer.
        right_oh = doubled[f + 7:f + 11]
        overhang5, overhang3 = left_oh, right_oh
        # Backbone: from right overhang end, wrapping, to left overhang start.
        backbone = (doubled[f + 11:f + 11 + len(vector_dna)]
                    )
        # Trim backbone to end just before left overhang.
        backbone_len = (r - 5 - (f + 11)) % len(vector_dna)
        backbone = backbone[:backbone_len]
        scar5 = "" if cds.startswith(left_oh) else left_oh
        scar3 = "" if cds.endswith(right_oh) else right_oh
        insert_seq = scar5 + cds + scar3
        plasmid = backbone + insert_seq
        insert_start = len(backbone)
        insert_end = insert_start + len(insert_seq)
        checks["vector_overhangs"] = {"left": left_oh, "right": right_oh}
        checks["stuffer_and_sites_removed_bp"] = len(vector_dna) - backbone_len
        if scar5 or scar3:
            warnings.append(
                f"vector overhangs ({left_oh}/{right_oh}) do not match the "
                "CDS ends, so scar bases are added at the junction(s) "
                f"(5': {scar5 or 'none'}, 3': {scar3 or 'none'}) — check "
                "frame/tag consequences")
        _frame_checks(plasmid, insert_start + len(scar5),
                      Construct(**{**construct.__dict__, "cds": cds}),
                      checks, warnings)
    else:
        overhang5 = overhang5 or cds[:4]
        overhang3 = overhang3 or cds[-4:]
        warnings.append("no destination vector supplied: primers designed "
                        "for the stated overhangs only; assembly not "
                        "simulated and backbone compatibility unchecked")

    for oh in (overhang5, overhang3):
        if len(oh) != 4 or set(oh) - set("ACGT"):
            raise ValueError(f"overhang {oh!r} must be 4 nt of ACGT")
    warnings += overhang_warnings([overhang5, overhang3])

    # Primers: clamp + site + spacer + overhang + gene-specific.
    # If the overhang equals the CDS end, it is not duplicated.
    fwd_gene = _gene_specific(cds)
    fwd_prefix = clamp + site + spacer + ("" if cds.startswith(overhang5)
                                          else overhang5)
    fwd = fwd_prefix + fwd_gene
    rev_gene = _gene_specific(reverse_complement(cds))
    rev_prefix = clamp + site + spacer + (
        "" if cds.endswith(overhang3)
        else reverse_complement(overhang3))
    rev = rev_prefix + rev_gene
    primers = {
        "forward": _primer_entry(fwd, fwd_gene,
                                 {"overhang": overhang5,
                                  "prefix": fwd_prefix}),
        "reverse": _primer_entry(rev, rev_gene,
                                 {"overhang": overhang3,
                                  "prefix": rev_prefix}),
        "enzyme": enzyme, "recognition_site": site,
        "amplicon_length_bp": len(fwd_prefix) + len(cds) + len(rev_prefix)
        + (0 if cds.startswith(overhang5) else 0),
        "note": "digest the PCR product and destination vector with "
                f"{enzyme}; sites/spacers/clamps are cut away, leaving "
                "the 4 nt overhangs",
    }
    checks["overhangs"] = {"left": overhang5, "right": overhang3}
    return AssemblyResult(
        method=f"Golden Gate ({enzyme})",
        plasmid_name=f"{vector_name or 'vector'}-{construct.name}",
        plasmid_dna=plasmid, insert_start=insert_start,
        insert_end=insert_end, primers=primers, checks=checks,
        warnings=warnings)
