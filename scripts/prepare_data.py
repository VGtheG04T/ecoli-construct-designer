#!/usr/bin/env python3
"""Download eSOL + UniProt sequences, clean, and make a cluster-aware split.

Data sources (public):
- eSOL solubility labels: Niwa et al., PNAS 2009; Niwa et al., PNAS 2012.
  Archive: https://dbarchive.biosciencedbc.jp/data/esol/LATEST/esol.zip
  Licence: CC BY-SA 2.1 Japan (per LSDB Archive eSOL page).
  The archive contains labels/metadata but NO sequences.
- Sequences: UniProtKB reviewed E. coli K-12 (organism_id 83333, CC BY 4.0),
  joined to eSOL on the b-number (ordered locus name).

Cleaning: keep rows with a solubility value and a matched sequence of the
20 standard amino acids; drop exact duplicate sequences (keep first);
clip solubility to [0, 100] (the assay ratio can exceed 100%).

Split: sequence-similarity clusters must not straddle train/test.
MMseqs2/CD-HIT are not assumed available, so clusters are built with a
documented approximation: candidate pairs with 3-mer-set Jaccard >=0.12
and length ratio >=0.5 are compared with difflib.SequenceMatcher ratio
(a longest-matching-block similarity, NOT a true alignment identity);
pairs with ratio >=0.50 are unioned into one cluster. This catches
near-duplicates/paralogues; distant homologues below that similarity
can still straddle the split, which is a stated limitation. Whole
clusters are assigned to test until ~20% of proteins are held out
(seed 42). Requires numpy (solubility extra).

Outputs (gitignored, regenerable): data/processed/esol_dataset.csv and
data/processed/split_summary.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import difflib
import itertools
import json
import random
import re
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
ESOL_URL = "https://dbarchive.biosciencedbc.jp/data/esol/LATEST/esol.zip"
UNIPROT_URL = (
    "https://rest.uniprot.org/uniprotkb/stream?query="
    "%28organism_id%3A83333%29%20AND%20%28reviewed%3Atrue%29"
    "&format=tsv&fields=accession,id,gene_primary,gene_oln,gene_names,"
    "length,sequence"
)
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
RATIO_THRESHOLD = 0.50
TEST_FRACTION = 0.20
SEED = 42


def download() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    if not (RAW / "esol.csv").exists():
        zip_path = RAW / "esol.zip"
        urllib.request.urlretrieve(ESOL_URL, zip_path)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(RAW)
    if not (RAW / "uniprot_ecoli_k12.tsv").exists():
        urllib.request.urlretrieve(UNIPROT_URL,
                                   RAW / "uniprot_ecoli_k12.tsv")


def load_rows() -> tuple[list[dict], dict]:
    esol = list(csv.DictReader(open(RAW / "esol.csv", encoding="utf-8-sig")))
    uni = list(csv.DictReader(open(RAW / "uniprot_ecoli_k12.tsv"),
                               delimiter="\t"))
    by_b: dict[str, dict] = {}
    for u in uni:
        for tok in u["Gene Names (ordered locus)"].split():
            if re.fullmatch(r"b\d{4}", tok):
                by_b.setdefault(tok, u)

    stats = {"esol_entries": len(esol),
             "with_solubility": 0, "matched_sequence": 0,
             "dropped_nonstandard_aa": 0, "dropped_duplicate_sequence": 0,
             "clipped_over_100": 0}
    rows, seen_seq = [], set()
    for r in esol:
        if not r["Solubility (%)"].strip():
            continue
        stats["with_solubility"] += 1
        u = by_b.get(r["B number"])
        if u is None:
            continue
        stats["matched_sequence"] += 1
        seq = u["Sequence"].strip().upper()
        if set(seq) - STANDARD_AA:
            stats["dropped_nonstandard_aa"] += 1
            continue
        if seq in seen_seq:
            stats["dropped_duplicate_sequence"] += 1
            continue
        seen_seq.add(seq)
        sol = float(r["Solubility (%)"])
        if sol > 100:
            stats["clipped_over_100"] += 1
        rows.append({
            "b_number": r["B number"], "gene": r["Gene name K-12"],
            "uniprot": u["Entry"], "sequence": seq,
            "length": len(seq),
            "solubility_raw_percent": sol,
            "solubility_percent": max(0.0, min(100.0, sol)),
            "cell_location": r["Cell location"],
        })
    stats["final_n"] = len(rows)
    return rows, stats


def cluster(rows: list[dict]) -> list[int]:
    """Union-find clusters of similar sequences (see module docstring)."""
    import numpy as np

    parent = list(range(len(rows)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    aa = "ACDEFGHIKLMNPQRSTVWY"
    code = {a: i for i, a in enumerate(aa)}
    mat = np.zeros((len(rows), 8000), dtype=np.float32)
    for i, r in enumerate(rows):
        s = r["sequence"]
        mat[i, list({code[s[j]] * 400 + code[s[j + 1]] * 20 + code[s[j + 2]]
                     for j in range(len(s) - 2)})] = 1
    sizes = mat.sum(1)
    shared = mat @ mat.T
    jac = shared / np.maximum(sizes[:, None] + sizes[None, :] - shared, 1)
    np.fill_diagonal(jac, 0)
    candidates = np.argwhere(np.triu(jac >= 0.12, 1))

    n_compared = n_unioned = 0
    for a, b in candidates:
        la, lb = rows[a]["length"], rows[b]["length"]
        if min(la, lb) / max(la, lb) < 0.5:
            continue
        matcher = difflib.SequenceMatcher(
            None, rows[a]["sequence"], rows[b]["sequence"], autojunk=False)
        if matcher.quick_ratio() < RATIO_THRESHOLD:
            continue
        n_compared += 1
        if matcher.ratio() >= RATIO_THRESHOLD:
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                parent[rb] = ra
                n_unioned += 1
    print(f"candidate pairs (3-mer Jaccard>=0.12): {len(candidates)}, "
          f"fully compared: {n_compared}, "
          f"unioned at ratio>={RATIO_THRESHOLD}: {n_unioned}")
    return [find(i) for i in range(len(rows))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true",
                    help="download eSOL/UniProt if not already present")
    args = ap.parse_args()
    if args.download:
        download()

    rows, stats = load_rows()
    print(stats)
    roots = cluster(rows)
    clusters: dict[int, list[int]] = collections.defaultdict(list)
    for i, root in enumerate(roots):
        clusters[root].append(i)
    sizes = sorted((len(v) for v in clusters.values()), reverse=True)
    print(f"clusters: {len(clusters)}, largest: {sizes[:10]}, "
          f"singletons: {sum(s == 1 for s in sizes)}")

    rng = random.Random(SEED)
    cluster_ids = list(clusters)
    rng.shuffle(cluster_ids)
    test_idx: set[int] = set()
    target = TEST_FRACTION * len(rows)
    for cid in cluster_ids:
        if len(test_idx) >= target:
            break
        test_idx.update(clusters[cid])

    PROCESSED.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED / "esol_dataset.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) + ["cluster", "split"])
        w.writeheader()
        for i, r in enumerate(rows):
            w.writerow({**r, "cluster": roots[i],
                        "split": "test" if i in test_idx else "train"})

    def mean_sol(idxs):
        return round(sum(rows[i]["solubility_percent"] for i in idxs)
                     / len(idxs), 2)

    summary = {
        **stats,
        "n_clusters": len(clusters),
        "largest_cluster": sizes[0],
        "singleton_clusters": sum(s == 1 for s in sizes),
        "cluster_method": "3-mer Jaccard >=0.12 + length ratio >=0.5 "
                          "candidates; difflib SequenceMatcher "
                          f"ratio >= {RATIO_THRESHOLD} unioned "
                          "(approximation, not MMseqs2/CD-HIT identity)",
        "train_n": len(rows) - len(test_idx), "test_n": len(test_idx),
        "train_mean_solubility": mean_sol(
            [i for i in range(len(rows)) if i not in test_idx]),
        "test_mean_solubility": mean_sol(sorted(test_idx)),
        "seed": SEED,
    }
    (PROCESSED / "split_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
