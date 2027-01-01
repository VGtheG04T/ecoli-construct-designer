"""Command-line interface: python -m ecoli_construct [options]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core import RESTRICTION_SITES, clean_protein, design, parse_fasta
from .vector import clone_into_vector, parse_vector


def _wrap(s: str, width: int = 60) -> str:
    return "\n".join(s[i:i + width] for i in range(0, len(s), width))


def format_report(r: dict) -> str:
    p = r["primers"]
    sites = r["internal_restriction_sites_in_cds"]
    lines = [
        f"Construct: {r['name']}",
        f"Input protein: {r['input_length_aa']} aa -> construct "
        f"{r['construct_length_aa']} aa (His-tag: {r['his_tag']}, "
        f"flanks: {r['flank5'] or '-'} / {r['flank3'] or '-'})",
        f"CDS: {r['cds_length_bp']} bp" + (" incl. stop" if r["include_stop"] else ", no stop (reads into vector)") + f", GC {r['gc_percent']}% "
        f"(30 bp windows {r['gc_30bp_window_min_percent']}-"
        f"{r['gc_30bp_window_max_percent']}%), "
        f"rare codons: {r['rare_codons_in_optimised_cds']}",
        f"MW: {r['molecular_weight_kda']} kDa "
        f"({r['molecular_weight_da']} Da), theoretical pI "
        f"{r['theoretical_pi']}",
        f"Expected SDS-PAGE band: ~{r['expected_sds_page_band_kda']} kDa; "
        f"suggested gel: {r['suggested_gel']}",
        "Internal restriction sites in CDS: "
        + (", ".join(f"{k}@{v}" for k, v in sites.items()) or "none of the "
           "14 enzymes checked"),
        f"Forward primer ({p['forward']['length_nt']} nt, GC "
        f"{p['forward']['gc_percent']}%, Tm NN "
        f"{p['forward']['tm_gene_specific_nn_c']} C): {p['forward']['sequence']}",
        f"Reverse primer ({p['reverse']['length_nt']} nt, GC "
        f"{p['reverse']['gc_percent']}%, Tm NN "
        f"{p['reverse']['tm_gene_specific_nn_c']} C): {p['reverse']['sequence']}",
        f"Amplicon: {p['amplicon_length_bp']} bp",
    ]
    lines += [f"WARNING: {w}" for w in r["warnings"]]
    lines += ["", ">construct_protein", _wrap(r["construct_protein"]),
              "", ">insert_dna (flanks + CDS + stop)",
              _wrap(r["insert_dna_with_flanks"])]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="ecoli-construct",
        description="Design an E. coli expression construct from a protein "
                    "sequence: codon optimisation, His-tag, restriction "
                    "sites, primers, MW/pI/SDS-PAGE prediction.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--sequence", help="protein sequence (raw or FASTA text)")
    src.add_argument("--fasta", type=Path, help="FASTA file with the protein")
    ap.add_argument("--name", help="construct name (default: FASTA header)")
    ap.add_argument("--his-tag", choices=["n", "c", "both", "none"],
                    default="c")
    ap.add_argument("--flank5", choices=sorted(RESTRICTION_SITES),
                    help="5' flanking restriction site")
    ap.add_argument("--flank3", choices=sorted(RESTRICTION_SITES),
                    help="3' flanking restriction site")
    ap.add_argument("--avoid", action="append", default=[],
                    choices=sorted(RESTRICTION_SITES),
                    help="enzyme site to avoid inside the CDS (repeatable)")
    ap.add_argument("--vector", type=Path,
                    help="circular vector FASTA/GenBank to clone into "
                         "(needs --flank5 and --flank3)")
    ap.add_argument("--vector-his-tag", action="store_true",
                    help="omit the stop codon to translate into a "
                         "vector-encoded C-terminal His-tag "
                         "(use with --his-tag n or none)")
    ap.add_argument("--json", action="store_true", help="output JSON")
    ap.add_argument("--out-prefix", type=Path,
                    help="also write <prefix>.txt/.json/.fasta files")
    args = ap.parse_args(argv)

    try:
        if args.fasta:
            name, protein = parse_fasta(args.fasta.read_text())
        else:
            name, protein = "construct", clean_protein(args.sequence)
        if args.vector_his_tag and args.his_tag in ("c", "both"):
            raise ValueError("--vector-his-tag replaces the C-terminal "
                             "tag; use --his-tag n or none")
        result = design(args.name or name, protein, his_tag=args.his_tag,
                        flank5=args.flank5, flank3=args.flank3,
                        avoid_sites=args.avoid,
                        include_stop=not args.vector_his_tag)
        cloning = None
        if args.vector:
            vname, vdna = parse_vector(args.vector.read_text())
            cloning = clone_into_vector(result, vname, vdna)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report = result.report()
    text = format_report(report)
    if cloning:
        report["cloning"] = cloning.report()
        c = report["cloning"]
        text += "\n\n" + "\n".join([
            f"Cloning into {c['vector_name']} ({c['vector_length_bp']} bp"
            + (", orientation flipped" if c["orientation_flipped"] else "")
            + f"): stuffer removed {c['stuffer_removed_bp']} bp, "
            f"recombinant plasmid {c['plasmid_length_bp']} bp, insert at "
            f"{c['insert_position_1based'][0]}-{c['insert_position_1based'][1]}",
            "Checks: " + json.dumps(c["checks"], indent=2),
        ] + [f"WARNING: {w}" for w in c["warnings"]])
    print(json.dumps(report, indent=2) if args.json else text)
    if args.out_prefix:
        args.out_prefix.with_suffix(".txt").write_text(text + "\n")
        args.out_prefix.with_suffix(".json").write_text(
            json.dumps(report, indent=2) + "\n")
        args.out_prefix.with_suffix(".fasta").write_text(
            f">{report['name']}_insert\n"
            + _wrap(report["insert_dna_with_flanks"]) + "\n")
        if cloning:
            Path(str(args.out_prefix) + "_plasmid.gb").write_text(
                cloning.to_genbank(result))
            Path(str(args.out_prefix) + "_plasmid.fasta").write_text(
                cloning.to_fasta())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
