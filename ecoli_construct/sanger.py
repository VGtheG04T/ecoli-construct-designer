"""Sanger sequencing verification against an expected plasmid.

Aligns each read (FASTA, or .ab1/ABIF with basecalls + qualities) to
the circular expected sequence on both strands, reports coverage of
the insert/junctions, mismatches/indels with plasmid positions,
synonymous vs nonsynonymous effect inside a CDS feature, and a plain
verdict.

Method, honestly: seed-and-extend. Exact 15-mer matches vote for the
read's offset on the doubled (circular) plasmid; the candidate segment
is then aligned with a banded edit-distance DP. That is a
heuristic alignment, adequate for verifying a clone against its
expected sequence (near-identical), not a general aligner and not a
basecaller. Mixed/heterozygous traces, dye blobs etc. are out of
scope. FASTA reads carry no qualities, so no quality trimming is done
for them; .ab1 reads are trimmed where Phred quality < 20 at the ends.
"""
from __future__ import annotations

import re
import struct
from collections import Counter

from .core import reverse_complement, translate
from .vector import parse_vector


def parse_plasmid(text: str) -> dict:
    """Name, DNA and CDS features (1-based inclusive) from FASTA/GenBank."""
    name, dna = parse_vector(text)
    features = []
    if "FEATURES" in text:
        feat_text = text.split("FEATURES", 1)[1].split("ORIGIN", 1)[0]
        for m in re.finditer(
                r"^ {5}(\S+)\s+(?:join\()?<?(\d+)\.\.>?(\d+)", feat_text, re.M):
            label = ""
            tail = feat_text[m.end():m.end() + 400].split("\n     ")[0]
            lm = re.search(r'/label="([^"]+)"', tail)
            if lm:
                label = lm.group(1)
            features.append({"type": m.group(1), "start": int(m.group(2)),
                             "end": int(m.group(3)), "label": label})
    return {"name": name, "dna": dna, "features": features}


def parse_reads_fasta(text: str) -> list[dict]:
    reads, name, seq = [], None, []
    for ln in text.splitlines():
        ln = ln.strip()
        if ln.startswith(">"):
            if name is not None:
                reads.append({"name": name, "sequence": "".join(seq).upper(),
                              "qualities": None})
            name, seq = ln[1:].split()[0], []
        elif ln:
            seq.append(ln)
    if name is not None:
        reads.append({"name": name, "sequence": "".join(seq).upper(),
                      "qualities": None})
    if not reads:
        raise ValueError("no reads found in FASTA")
    return reads


def parse_ab1(data: bytes, name: str = "read.ab1") -> dict:
    """Minimal ABIF parser: PBAS2 basecalls + PCON2 qualities.

    Only the directory walk needed for those two tags; no trace data.
    """
    if data[:4] != b"ABIF":
        raise ValueError("not an ABIF (.ab1) file")

    def entry(offset: int) -> dict:
        tag = data[offset:offset + 4].decode("ascii", "replace")
        number, _etype, esize, count, dsize, doffset = struct.unpack(
            ">i h h i i i", data[offset + 4:offset + 24].replace(b" ", b"")
            if False else data[offset + 4:offset + 24])
        return {"tag": tag, "number": number, "element_size": esize,
                "count": count, "data_size": dsize, "data_offset": doffset}

    root = entry(6)
    tags: dict[tuple[str, int], dict] = {}
    for i in range(root["count"]):
        e = entry(root["data_offset"] + i * 28)
        tags[(e["tag"], e["number"])] = e

    def tag_bytes(tag: str, number: int = 2) -> bytes | None:
        e = tags.get((tag, number)) or tags.get((tag, 1))
        if e is None:
            return None
        if e["data_size"] <= 4:  # stored inline in the offset field
            return struct.pack(">i", e["data_offset"])[:e["data_size"]]
        return data[e["data_offset"]:e["data_offset"] + e["data_size"]]

    bases = tag_bytes("PBAS")
    if bases is None:
        raise ValueError("no PBAS basecalls in .ab1 file")
    quals = tag_bytes("PCON")
    return {"name": name,
            "sequence": bases.decode("ascii", "replace").upper(),
            "qualities": list(quals) if quals else None}


def trim_by_quality(read: dict, min_q: int = 20) -> dict:
    """Trim low-quality ends (only when qualities are present)."""
    seq, quals = read["sequence"], read.get("qualities")
    if not quals:
        return {**read, "trimmed_bp": 0}
    lo, hi = 0, len(seq)
    while lo < hi and quals[lo] < min_q:
        lo += 1
    while hi > lo and quals[hi - 1] < min_q:
        hi -= 1
    return {**read, "sequence": seq[lo:hi], "qualities": quals[lo:hi],
            "trimmed_bp": lo + (len(seq) - hi)}


def _best_offset(read_seq: str, plasmid: str, k: int = 15) -> tuple[int, int]:
    """Vote for read offset (0-based on plasmid) via exact k-mer matches."""
    doubled = plasmid + plasmid
    index: dict[str, list[int]] = {}
    for i in range(len(plasmid)):
        index.setdefault(doubled[i:i + k], []).append(i)
    votes: Counter = Counter()
    for j in range(0, len(read_seq) - k + 1, 5):
        hits = index.get(read_seq[j:j + k], [])
        for i in hits:  # weight by inverse k-mer frequency (repeats)
            votes[(i - j) % len(plasmid)] += 1.0 / len(hits)
    if not votes:
        return -1, 0
    offset, count = votes.most_common(1)[0]
    return offset, count


def _top_offsets(read_seq: str, plasmid: str, k: int = 15,
                 n_top: int = 5) -> list[int]:
    doubled = plasmid + plasmid
    index: dict[str, list[int]] = {}
    for i in range(len(plasmid)):
        index.setdefault(doubled[i:i + k], []).append(i)
    votes: Counter = Counter()
    for j in range(0, len(read_seq) - k + 1, 5):
        hits = index.get(read_seq[j:j + k], [])
        for i in hits:
            votes[(i - j) % len(plasmid)] += 1.0 / len(hits)
    return [o for o, _ in votes.most_common(n_top)]


def _align_read(read_seq: str, plasmid: str, offset: int) -> dict:
    """Banded semi-global alignment of read to plasmid segment at offset.

    Edit-distance DP with band +-30 around the expected diagonal;
    free end gaps on the reference segment. Adequate for near-identical
    verification reads; not a general-purpose aligner.
    """
    n = len(plasmid)
    doubled = plasmid + plasmid + plasmid
    seg_start = offset + n - 30
    segment = doubled[seg_start:seg_start + len(read_seq) + 60]
    L, M, BAND = len(read_seq), len(segment), 30
    INF = 10 ** 9
    # dp[j] for current read row i; j = segment index. Diagonal centre
    # is j = i + 30 (30 bp reference padding before the read start).
    prev = {j: 0.01 * abs(j - 30) for j in range(0, min(M, 61))}  # free-ish ref prefix, anchored to expected offset
    back: list[dict[int, str]] = []
    for i in range(1, L + 1):
        cur: dict[int, int] = {}
        back_row: dict[int, str] = {}
        lo = max(1, i + 30 - BAND)
        hi = min(M, i + 30 + BAND)
        for j in range(lo, hi + 1):
            options = []
            if j - 1 in prev:
                cost = prev[j - 1] + (segment[j - 1] != read_seq[i - 1])
                options.append((cost, "M" if segment[j - 1] == read_seq[i - 1]
                                else "X"))
            if j in prev:
                options.append((prev[j] + 1, "I"))   # insertion in read
            if j - 1 in cur:
                options.append((cur[j - 1] + 1, "D"))  # deletion in read
            if options:
                best_cost, op = min(options)
                cur[j], back_row[j] = best_cost, op
        back.append(back_row)
        prev = cur
        if not prev:
            break
    if not prev:
        return {"variants": [], "identity": 0.0,
                "coverage_start_1based": None,
                "coverage_end_1based": None, "aligned_bp": 0}
    end_j = min(prev, key=lambda j: prev[j] + 0.01 * abs(j - (L + 30)))
    # Traceback.
    ops = []
    i, j = L, end_j
    while i > 0:
        op = back[i - 1].get(j)
        if op is None:
            break
        ops.append((op, i, j))
        if op in ("M", "X"):
            i, j = i - 1, j - 1
        elif op == "I":
            i -= 1
        else:
            j -= 1
    ops.reverse()
    variants, matched = [], 0
    cov_start = cov_end = None
    # Coalesce consecutive non-match ops into variant blocks.
    block: list[tuple[str, int, int]] = []

    def flush(block):
        if not block:
            return
        ref = "".join(segment[j - 1] for op, i, j in block if op in ("X", "D"))
        obs = "".join(read_seq[i - 1] for op, i, j in block if op in ("X", "I"))
        first = block[0]
        ref_index = first[2] - 1 if first[0] in ("X", "D") else first[2]
        variants.append({
            "type": ("substitution" if ref and obs and len(ref) == len(obs)
                     else "deletion" if ref and not obs
                     else "insertion" if obs and not ref else "complex"),
            "plasmid_position_1based": (seg_start + ref_index - n) % n + 1,
            "expected": ref, "observed": obs,
            "read_position_1based": first[1],
        })

    for op, i, j in ops:
        if op == "M":
            flush(block); block = []
            matched += 1
            if cov_start is None:
                cov_start = seg_start + j - 1
            cov_end = seg_start + j
        else:
            block.append((op, i, j))
    flush(block)
    return {"variants": variants,
            "identity": matched / max(L, 1),
            "coverage_start_1based": (cov_start - n) % n + 1
            if cov_start is not None else None,
            "coverage_end_1based": (cov_end - n) % n
            if cov_end is not None else None,
            "aligned_bp": matched}


def _annotate_variants(variants: list[dict], plasmid: dict) -> None:
    cds_feats = [f for f in plasmid["features"] if f["type"] == "CDS"]
    dna = plasmid["dna"]
    for v in variants:
        pos = v["plasmid_position_1based"]
        v["effect"] = "outside annotated CDS"
        for f in cds_feats:
            if f["start"] <= pos <= f["end"]:
                codon_idx = (pos - f["start"]) // 3
                codon_start = f["start"] - 1 + codon_idx * 3
                ref_codon = dna[codon_start:codon_start + 3]
                if v["type"] == "substitution" and len(v["expected"]) == 1:
                    off = pos - 1 - codon_start
                    alt_codon = (ref_codon[:off] + v["observed"]
                                 + ref_codon[off + 1:])
                    ref_aa, alt_aa = translate(ref_codon), translate(alt_codon)
                    v["effect"] = (
                        f"synonymous ({ref_codon}->{alt_codon}, {ref_aa})"
                        if ref_aa == alt_aa else
                        f"nonsynonymous ({ref_codon}->{alt_codon}, "
                        f"{ref_aa}->{alt_aa})")
                elif v["type"] in ("insertion", "deletion"):
                    frameshift = (len(v["observed"]) - len(v["expected"])) % 3
                    v["effect"] = ("frameshift indel in CDS" if frameshift
                                   else "in-frame indel in CDS")
                v["cds_label"] = f["label"]
                break


def verify_read(read: dict, plasmid: dict) -> dict:
    read = trim_by_quality(read)
    seq = re.sub(r"[^ACGTN]", "", read["sequence"].upper())
    best = None
    for strand, s in (("+", seq), ("-", reverse_complement(seq))):
        for offset in _top_offsets(s, plasmid["dna"]):
            result = _align_read(s, plasmid["dna"], offset)
            result.update({"strand": strand})
            if best is None or result["identity"] > best["identity"]:
                best = result
    base = {"read_name": read["name"], "read_length_bp": len(seq),
            "trimmed_bp": read.get("trimmed_bp", 0),
            "quality_trimming": ("Phred<20 ends trimmed"
                                 if read.get("qualities")
                                 else "none (FASTA has no qualities)")}
    if best is None or best["identity"] < 0.85:
        return {**base, "verdict": "wrong insert or no match",
                "identity_percent": round(100 * best["identity"], 1)
                if best else 0.0,
                "variants": [],
                "note": "read does not align convincingly to the expected "
                        "plasmid on either strand"}
    _annotate_variants(best["variants"], plasmid)
    # Insert/junction coverage from CDS features, if annotated.
    coverage = {}
    for f in plasmid["features"]:
        if f["type"] == "CDS":
            cs, ce = best["coverage_start_1based"], best["coverage_end_1based"]
            covered = cs is not None and cs <= f["start"] and ce >= f["end"] \
                if cs is not None and ce is not None and cs <= ce else False
            coverage[f["label"] or "CDS"] = {
                "cds_1based": [f["start"], f["end"]],
                "fully_covered_by_this_read": covered,
                "junctions_covered": bool(
                    cs is not None and ce is not None
                    and cs <= f["start"] and ce >= f["end"])}
    verdict = ("matches expected plasmid" if not best["variants"]
               else f"variant(s) found: {len(best['variants'])}")
    return {**base, "verdict": verdict, "strand": best["strand"],
            "identity_percent": round(100 * best["identity"], 2),
            "coverage_1based": [best["coverage_start_1based"],
                                best["coverage_end_1based"]],
            "insert_coverage": coverage,
            "variants": best["variants"]}


def verify_reads(reads: list[dict], plasmid: dict) -> dict:
    results = [verify_read(r, plasmid) for r in reads]
    verdicts = [r["verdict"] for r in results]
    if all(v == "matches expected plasmid" for v in verdicts):
        overall = "matches expected plasmid (all reads)"
    elif any("no match" in v for v in verdicts):
        overall = "wrong insert or no match (at least one read)"
    else:
        overall = "variant(s) found — inspect positions/effects"
    return {"plasmid": plasmid["name"],
            "plasmid_length_bp": len(plasmid["dna"]),
            "overall_verdict": overall, "reads": results}
