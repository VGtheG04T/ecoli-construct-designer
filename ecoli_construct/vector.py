"""Vector-aware cloning simulation.

Given a user-supplied circular vector sequence (FASTA or GenBank) and a
designed insert flanked by two restriction sites, this:
- checks both enzymes cut the vector exactly once (circular search),
- auto-detects cassette orientation (many pET files are numbered on the
  opposite strand, so the MCS reads backwards; the vector is then
  reverse-complemented and this is reported),
- simulates double-digest + ligation and builds the recombinant plasmid,
- checks the reading frame at both junctions, including translation
  into a vector-encoded C-terminal His-tag when the insert has no stop,
- looks for a Shine-Dalgarno motif upstream of the insert start and for
  an upstream in-frame ORF (e.g. a vector N-terminal His/thrombin/T7 tag
  that would be translated as an N-terminal fusion),
- locates common T7 promoter/terminator sequencing-primer sites and
  their distance to the insert,
- predicts diagnostic digest fragment sizes,
- writes the recombinant plasmid as GenBank (with insert features) and
  FASTA for opening in SnapGene/Benchling/etc.

It does not verify the vector sequence itself: garbage in, garbage out.
Always confirm the recombinant in a plasmid editor and by sequencing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .core import (Construct, RESTRICTION_SITES, find_sites,
                   molecular_weight, reverse_complement, translate)

SEQUENCING_PRIMERS = {
    "T7 promoter primer": "TAATACGACTCACTATAGGG",
    "T7 terminator primer": "GCTAGTTATTGCTCAGCGG",
}
SD_MOTIFS = ["AGGAGG", "GGAGG", "AAGGAG", "AGGAG"]


def parse_vector(text: str) -> tuple[str, str]:
    """Return (name, DNA) from FASTA or GenBank text."""
    if "ORIGIN" in text:
        name = "vector"
        m = re.search(r"^LOCUS\s+(\S+)", text, re.M)
        if m:
            name = m.group(1)
        seq_part = text.split("ORIGIN", 1)[1]
        dna = re.sub(r"[^A-Za-z]", "", seq_part).upper()
    else:
        name, lines = "vector", []
        for ln in text.splitlines():
            ln = ln.strip()
            if ln.startswith(">"):
                name = ln[1:].split()[0] if ln[1:].strip() else name
            elif ln:
                lines.append(ln)
        dna = "".join(lines).upper().replace(" ", "")
    bad = sorted(set(dna) - set("ACGT"))
    if bad:
        raise ValueError(f"vector sequence contains non-ACGT character(s): "
                         f"{''.join(bad)} (ambiguous bases not supported)")
    if len(dna) < 200:
        raise ValueError("vector sequence suspiciously short (<200 bp)")
    return name, dna


def _circular_find(dna: str, site: str) -> list[int]:
    """0-based start positions of site in circular dna."""
    doubled = dna + dna[:len(site) - 1]
    return [i for i in range(len(dna)) if doubled.startswith(site, i)]


@dataclass
class CloningResult:
    vector_name: str
    vector_length_bp: int
    orientation_flipped: bool
    stuffer_length_bp: int
    plasmid_name: str
    plasmid_dna: str
    insert_start: int          # 0-based, in plasmid_dna
    insert_end: int            # 0-based exclusive
    checks: dict
    warnings: list[str]

    def report(self) -> dict:
        return {
            "vector_name": self.vector_name,
            "vector_length_bp": self.vector_length_bp,
            "orientation_flipped": self.orientation_flipped,
            "stuffer_removed_bp": self.stuffer_length_bp,
            "plasmid_name": self.plasmid_name,
            "plasmid_length_bp": len(self.plasmid_dna),
            "insert_position_1based": [self.insert_start + 1, self.insert_end],
            "checks": self.checks,
            "warnings": self.warnings,
        }

    def to_fasta(self) -> str:
        lines = [self.plasmid_dna[i:i + 60]
                 for i in range(0, len(self.plasmid_dna), 60)]
        return f">{self.plasmid_name}\n" + "\n".join(lines) + "\n"

    def to_genbank(self, construct: Construct) -> str:
        n = len(self.plasmid_dna)
        cds_start = self.insert_start + (
            len(RESTRICTION_SITES[construct.flank5]) if construct.flank5 else 0)
        cds_end = cds_start + len(construct.cds)
        feats = [
            ("source", f"1..{n}", [("organism", "synthetic construct"),
                                    ("mol_type", "other DNA")]),
        ]
        if construct.flank5:
            feats.append(("misc_feature",
                          f"{self.insert_start + 1}..{cds_start}",
                          [("label", construct.flank5)]))
        feats.append(("CDS", f"{cds_start + 1}..{cds_end}",
                      [("label", construct.name),
                       ("note", "codon-optimised insert; His-tag: "
                                + construct.his_tag)]))
        if construct.flank3:
            feats.append(("misc_feature", f"{cds_end + 1}..{self.insert_end}",
                          [("label", construct.flank3)]))
        out = [f"LOCUS       {self.plasmid_name[:16]:<16} {n} bp    DNA     "
               f"circular SYN 01-JAN-2027",
               f"DEFINITION  {self.plasmid_name}: {construct.name} insert in "
               f"{self.vector_name} (simulated ligation, verify by sequencing)",
               "ACCESSION   .", "FEATURES             Location/Qualifiers"]
        for kind, loc, quals in feats:
            out.append(f"     {kind:<16}{loc}")
            for k, v in quals:
                out.append(f"                     /{k}=\"{v}\"")
        out.append("ORIGIN")
        for i in range(0, n, 60):
            chunk = self.plasmid_dna[i:i + 60].lower()
            grouped = " ".join(chunk[j:j + 10] for j in range(0, len(chunk), 10))
            out.append(f"{i + 1:>9} {grouped}")
        out.append("//")
        return "\n".join(out) + "\n"


def _stuffer_len(dna: str, pos5: int, len5: int, pos3: int) -> int:
    """bp between end of 5' site and start of 3' site, going forward."""
    return (pos3 - (pos5 + len5)) % len(dna)


def clone_into_vector(construct: Construct, vector_name: str,
                      vector_dna: str) -> CloningResult:
    if not construct.flank5 or not construct.flank3:
        raise ValueError("vector cloning needs both --flank5 and --flank3")
    site5 = RESTRICTION_SITES[construct.flank5]
    site3 = RESTRICTION_SITES[construct.flank3]
    warnings: list[str] = []

    # Orientation: choose the strand where flank5 -> flank3 stuffer is the
    # short MCS segment rather than nearly the whole plasmid.
    def assess(dna: str):
        p5, p3 = _circular_find(dna, site5), _circular_find(dna, site3)
        if len(p5) != 1 or len(p3) != 1:
            return None
        return p5[0], p3[0], _stuffer_len(dna, p5[0], len(site5), p3[0])

    fwd, rev = assess(vector_dna), assess(reverse_complement(vector_dna))
    if fwd is None and rev is None:
        counts = {e: len(_circular_find(vector_dna, RESTRICTION_SITES[e]))
                  for e in (construct.flank5, construct.flank3)}
        raise ValueError(
            f"flanking enzymes must each cut the vector exactly once; "
            f"found {counts} in {vector_name} ({len(vector_dna)} bp). "
            "Pick different flanks or check the vector sequence.")
    flipped = rev is not None and (fwd is None or rev[2] < fwd[2])
    dna = reverse_complement(vector_dna) if flipped else vector_dna
    pos5, pos3, stuffer = rev if flipped else fwd
    if flipped:
        warnings.append("vector file is numbered on the opposite strand "
                        "to the expression cassette; reverse-complemented "
                        "for simulation (plasmid output is in cassette "
                        "orientation)")
    if stuffer > 2000:
        warnings.append(f"segment between {construct.flank5} and "
                        f"{construct.flank3} is {stuffer} bp — unusually "
                        "large for an MCS stuffer; check orientation/sites")

    # Backbone: from end of 3' site, wrapping around, to start of 5' site.
    backbone = (dna[pos3 + len(site3):] + dna[:pos5])
    insert = construct.insert_dna
    plasmid = backbone + insert
    insert_start = len(backbone)
    cds_start = insert_start + len(site5)
    cds_end = cds_start + len(construct.cds)

    checks: dict = {}

    # --- Junction frame / downstream translation -------------------------
    downstream = plasmid[cds_end:] + plasmid[:200]
    if construct.include_stop:
        checks["downstream"] = ("insert carries its own stop codon; any "
                                "vector-encoded C-terminal tag is NOT "
                                "translated")
    else:
        prot = translate(downstream[:3 * 60])
        stop_at = prot.find("*")
        added = prot[:stop_at] if stop_at != -1 else prot
        his_run = max((len(m.group()) for m in re.finditer(r"H+", added)),
                      default=0)
        checks["downstream_translation_after_insert"] = added
        checks["vector_his_tag_in_frame"] = his_run >= 6
        if his_run >= 6:
            full = construct.construct_protein + added
            checks["full_length_protein_with_vector_tag_aa"] = len(full)
            checks["full_length_mw_kda"] = round(
                molecular_weight(full) / 1000, 2)
        else:
            warnings.append("insert has no stop codon but no in-frame "
                            "His6 was found downstream in the vector — "
                            "translation reads through to: " + added[:30])

    # --- Upstream ORF (vector N-terminal fusion?) ------------------------
    upstream = plasmid[max(0, cds_start - 600):cds_start]
    fusion = None
    for m in re.finditer("ATG", upstream):
        start = cds_start - len(upstream) + m.start()
        if (cds_start - start) % 3:
            continue
        prot = translate(plasmid[start:cds_start])
        if "*" not in prot:
            fusion = prot  # keep the longest (earliest) in-frame ORF
            break
    if fusion:
        checks["upstream_in_frame_orf_aa"] = fusion
        checks["upstream_orf_has_his6"] = "HHHHHH" in fusion
        warnings.append(
            f"an upstream ATG is in frame with the insert ({len(fusion)} aa "
            f"before it: {fusion}); if that is the vector's start, the "
            "product is an N-terminal fusion and the insert ATG is an "
            "internal Met — check this is what you want")
    else:
        checks["upstream_in_frame_orf_aa"] = None

    # --- Shine-Dalgarno ---------------------------------------------------
    window = plasmid[max(0, cds_start - 40):cds_start]
    sd = None
    for motif in SD_MOTIFS:
        idx = window.rfind(motif)
        if idx != -1:
            sd = {"motif": motif,
                  "spacing_nt_to_atg": len(window) - (idx + len(motif))}
            break
    checks["shine_dalgarno"] = sd
    if sd is None and not fusion:
        warnings.append("no Shine-Dalgarno motif (AGGAGG-like) in the "
                        "40 bp upstream of the insert ATG and no upstream "
                        "in-frame ORF — translation initiation may be poor; "
                        "check the vector RBS")
    elif sd and not (4 <= sd["spacing_nt_to_atg"] <= 13):
        warnings.append(f"Shine-Dalgarno spacing is "
                        f"{sd['spacing_nt_to_atg']} nt (typical optimum "
                        "5-10 nt)")

    # --- Sequencing primer sites -----------------------------------------
    primers_found = {}
    doubled = plasmid + plasmid
    for pname, pseq in SEQUENCING_PRIMERS.items():
        idx = doubled.find(pseq)
        if idx != -1 and idx < len(plasmid):
            primers_found[pname] = {
                "position_1based": idx + 1,
                "distance_to_insert_start_bp":
                    (insert_start - (idx + len(pseq))) % len(plasmid)}
        rc_idx = doubled.find(reverse_complement(pseq))
        if rc_idx != -1 and rc_idx < len(plasmid):
            primers_found[pname + " (reverse strand)"] = {
                "position_1based": rc_idx + 1,
                "distance_from_insert_end_bp":
                    (rc_idx - (insert_start + len(insert))) % len(plasmid)}
    checks["sequencing_primer_sites"] = primers_found or \
        "none of the T7 promoter/terminator primer sites found"

    # --- Diagnostic digest -------------------------------------------------
    cuts = sorted(_circular_find(plasmid, site5)
                  + _circular_find(plasmid, site3))
    if len(cuts) >= 2:
        frags = [cuts[i + 1] - cuts[i] for i in range(len(cuts) - 1)]
        frags.append(len(plasmid) - cuts[-1] + cuts[0])
        checks[f"digest_{construct.flank5}_{construct.flank3}_fragments_bp"] \
            = sorted(frags, reverse=True)
    internal = find_sites(construct.cds,
                          [construct.flank5, construct.flank3])
    if internal:
        warnings.append(f"insert CDS itself contains flanking-enzyme "
                        f"site(s): {internal}")

    return CloningResult(
        vector_name=vector_name, vector_length_bp=len(vector_dna),
        orientation_flipped=flipped, stuffer_length_bp=stuffer,
        plasmid_name=f"{vector_name}-{construct.name}",
        plasmid_dna=plasmid, insert_start=insert_start,
        insert_end=insert_start + len(insert),
        checks=checks, warnings=warnings)
