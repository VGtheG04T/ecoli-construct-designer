"""Command-line interface: python -m ecoli_construct [options]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core import RESTRICTION_SITES, clean_protein, design, parse_fasta
from .vector import clone_into_vector, parse_vector
from .solubility import (compare_to_references, parse_reference_fasta,
                         parse_references_csv, predict_solubility)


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
    src = ap.add_mutually_exclusive_group()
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
    ap.add_argument("--solubility", action="store_true",
                    help="also predict soluble fraction (eSOL-trained; "
                         "see MODEL_CARD.md)")
    ap.add_argument("--solubility-model", choices=["auto", "esm", "esm+phys", "baseline"],
                    default="auto",
                    help="auto = best held-out model (ESM needs the "
                         "[solubility] extra; baseline is stdlib-only)")
    ap.add_argument("--reference", type=Path, action="append", default=[],
                    help="FASTA of a protein you have already tested "
                         "(repeatable; may contain several records). "
                         "Implies --solubility")
    ap.add_argument("--reference-solubility", type=float, action="append",
                    default=[],
                    help="measured soluble %% for each --reference "
                         "record, in order (repeatable)")
    ap.add_argument("--references-csv", type=Path,
                    help="CSV of tested references with columns "
                         "name,sequence,solubility_percent. "
                         "Implies --solubility")
    ap.add_argument("--assembly", choices=["gibson", "golden-gate"],
                    help="assembly design (Gibson needs --vector plus "
                         "--gibson-enzyme or --gibson-position; Golden "
                         "Gate optionally uses --vector as destination)")
    ap.add_argument("--gibson-enzyme", choices=sorted(RESTRICTION_SITES),
                    help="single-cutter enzyme to linearise the vector")
    ap.add_argument("--gibson-position", type=int,
                    help="1-based insertion point in the vector")
    ap.add_argument("--gg-enzyme", choices=["BsaI", "BsmBI"], default="BsaI")
    ap.add_argument("--overhang5", help="Golden Gate 5' overhang (4 nt)")
    ap.add_argument("--overhang3", help="Golden Gate 3' overhang (4 nt)")
    ap.add_argument("--risk-panel", action="store_true",
                    help="expression risk traffic-light panel (heuristics)")
    ap.add_argument("--verify-reads", type=Path,
                    help="Sanger read file (.fasta/.fa or .ab1) to verify "
                         "against --expected-plasmid (standalone mode)")
    ap.add_argument("--expected-plasmid", type=Path,
                    help="expected plasmid FASTA/GenBank for --verify-reads")
    ap.add_argument("--json", action="store_true", help="output JSON")
    ap.add_argument("--out-prefix", type=Path,
                    help="also write <prefix>.txt/.json/.fasta files")
    args = ap.parse_args(argv)

    try:
        if args.verify_reads:
            if not args.expected_plasmid:
                raise ValueError("--verify-reads needs --expected-plasmid")
            from .sanger import (parse_ab1, parse_plasmid,
                                 parse_reads_fasta, verify_reads)
            plasmid = parse_plasmid(args.expected_plasmid.read_text())
            if args.verify_reads.suffix.lower() in (".ab1", ".abi"):
                reads = [parse_ab1(args.verify_reads.read_bytes(),
                                   args.verify_reads.name)]
            else:
                reads = parse_reads_fasta(args.verify_reads.read_text())
            report = verify_reads(reads, plasmid)
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                print(f"Plasmid: {report['plasmid']} "
                      f"({report['plasmid_length_bp']} bp)")
                print(f"Overall: {report['overall_verdict']}")
                for r in report["reads"]:
                    print(f"- {r['read_name']}: {r['verdict']} "
                          f"(identity {r['identity_percent']}%, "
                          f"coverage {r.get('coverage_1based')}, "
                          f"strand {r.get('strand', '-')})")
                    for v in r["variants"]:
                        print(f"    {v['type']} at plasmid "
                              f"{v['plasmid_position_1based']}: "
                              f"{v['expected'] or '-'} -> "
                              f"{v['observed'] or '-'} ({v['effect']})")
            if args.out_prefix:
                args.out_prefix.with_suffix(".json").write_text(
                    json.dumps(report, indent=2) + "\n")
            return 0
        if not args.fasta and not args.sequence:
            raise ValueError("give --sequence/--fasta, or --verify-reads "
                             "with --expected-plasmid")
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
        references = []
        for ref_path in args.reference:
            for rname, rseq in parse_reference_fasta(
                    ref_path.read_text()):
                references.append({"name": rname, "sequence": rseq})
        if references:
            if len(args.reference_solubility) != len(references):
                raise ValueError(
                    f"got {len(references)} reference record(s) but "
                    f"{len(args.reference_solubility)} "
                    "--reference-solubility value(s); give one "
                    "measured soluble % per reference, in order")
            for ref, val in zip(references,
                                args.reference_solubility):
                ref["measured_soluble_percent"] = val
        elif args.reference_solubility:
            raise ValueError("--reference-solubility needs --reference")
        if args.references_csv:
            references += parse_references_csv(
                args.references_csv.read_text())
        solubility = None
        reference_comparison = None
        if args.solubility or references:
            solubility = predict_solubility(protein,
                                            model=args.solubility_model)
        if references:
            reference_comparison = compare_to_references(
                protein, references, model=solubility["model_used"])
        cloning = None
        if args.vector and not args.assembly:
            vname, vdna = parse_vector(args.vector.read_text())
            cloning = clone_into_vector(result, vname, vdna)
        assembly = None
        if args.assembly:
            from .assembly import gibson_assembly, golden_gate_assembly
        if args.assembly == "gibson":
            if not args.vector:
                raise ValueError("Gibson assembly needs --vector")
            vname, vdna = parse_vector(args.vector.read_text())
            assembly = gibson_assembly(
                result, vname, vdna, enzyme=args.gibson_enzyme,
                position=args.gibson_position)
        elif args.assembly == "golden-gate":
            vname = vdna = None
            if args.vector:
                vname, vdna = parse_vector(args.vector.read_text())
            assembly = golden_gate_assembly(
                result, enzyme=args.gg_enzyme, vector_name=vname,
                vector_dna=vdna, overhang5=args.overhang5,
                overhang3=args.overhang3)
        risk = None
        if args.risk_panel:
            from .risk import expression_risk_panel
            risk = expression_risk_panel(
                result.construct_protein, cds=result.cds,
                solubility_model=args.solubility_model)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report = result.report()
    text = format_report(report)
    if solubility:
        report["solubility"] = solubility
        s = solubility
        text += "\n\n" + "\n".join([
            f"Solubility prediction: {s['predicted_soluble_percent']}% "
            f"soluble ({s['risk_band']}; model: {s['model_used']})",
            f"  {s['advice']}",
        ] + [f"  WARNING: {w}" for w in s["warnings"]]
          + [f"  Caveat: {c}" for c in s["caveats"]])
    if reference_comparison:
        report["reference_comparison"] = reference_comparison
        rc = reference_comparison
        lines = ["", "Comparison with your tested protein(s):",
                 f"  Target predicted: "
                 f"{rc['target_predicted_soluble_percent']}% soluble "
                 f"(model: {rc['model_used']})"]
        for r in rc["references"]:
            lines.append(
                f"  Reference {r['name']}: you measured "
                f"{r['measured_soluble_percent']}%, model predicts "
                f"{r['predicted_soluble_percent']}% "
                f"(model error {r['model_error_points']:+} points; "
                f"similarity to target "
                f"{r['kmer3_similarity_to_target']})")
            lines.append(
                f"    Predicted difference (target - reference): "
                f"{r['predicted_difference_target_minus_reference_points']:+} points")
        lines += [
            f"  Verdict: {rc['verdict']}.",
            f"  Reference-adjusted estimate: "
            f"{rc['reference_adjusted_percent']}% soluble "
            f"({rc['reference_adjusted_risk_band']}; applied "
            f"{rc['shrinkage_lambda']:.0%} of the median offset "
            f"{rc['median_reference_offset_points']:+} points; "
            f"full-offset estimate "
            f"{rc['full_offset_estimate_percent']}%)",
        ]
        lines += [f"  WARNING: {w}" for w in rc["warnings"]]
        lines += [f"  Caveat: {c}" for c in rc["caveats"]]
        text += "\n" + "\n".join(lines)
    if reference_comparison:
        report["reference_comparison"] = reference_comparison
        rc = reference_comparison
        lines = ["", "Comparison with your tested protein(s):",
                 f"  Target predicted: "
                 f"{rc['target_predicted_soluble_percent']}% soluble "
                 f"(model: {rc['model_used']})"]
        for r in rc["references"]:
            lines.append(
                f"  Reference {r['name']}: you measured "
                f"{r['measured_soluble_percent']}%, model predicts "
                f"{r['predicted_soluble_percent']}% "
                f"(model error {r['model_error_points']:+} points; "
                f"similarity to target "
                f"{r['kmer3_similarity_to_target']})")
            lines.append(
                f"    Predicted difference (target - reference): "
                f"{r['predicted_difference_target_minus_reference_points']:+} points")
        lines += [
            f"  Verdict: {rc['verdict']}.",
            f"  Reference-adjusted estimate: "
            f"{rc['reference_adjusted_percent']}% soluble "
            f"({rc['reference_adjusted_risk_band']}; applied "
            f"{rc['shrinkage_lambda']:.0%} of the median offset "
            f"{rc['median_reference_offset_points']:+} points; "
            f"full-offset estimate "
            f"{rc['full_offset_estimate_percent']}%)",
        ]
        lines += [f"  WARNING: {w}" for w in rc["warnings"]]
        lines += [f"  Caveat: {c}" for c in rc["caveats"]]
        text += "\n" + "\n".join(lines)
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
    if assembly:
        report["assembly"] = assembly.report()
        a = report["assembly"]
        text += "\n\n" + "\n".join([
            f"Assembly: {a['method']}"
            + (f", plasmid {a['plasmid_length_bp']} bp, insert at "
               f"{a['insert_position_1based']}"
               if a["plasmid_length_bp"] else " (no plasmid simulated)"),
            f"Forward primer: {a['primers']['forward']['sequence']}",
            f"Reverse primer: {a['primers']['reverse']['sequence']}",
            "Checks: " + json.dumps(a["checks"], indent=2),
        ] + [f"WARNING: {w}" for w in a["warnings"]])
    if risk:
        report["risk_panel"] = risk
        text += f"\n\nExpression risk panel: overall {risk['overall'].upper()}"
        for f in risk["flags"]:
            text += (f"\n  [{f['level'].upper()}] {f['check']}: "
                     f"{f['measured']} (threshold: {f['threshold']})"
                     f"\n      {f['implication']}"
                     f"\n      Mitigation: {f['mitigation']}")
        text += f"\n  Note: {risk['note']}"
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
        if assembly and assembly.plasmid_dna:
            Path(str(args.out_prefix) + "_plasmid.gb").write_text(
                assembly.to_genbank(result))
            Path(str(args.out_prefix) + "_plasmid.fasta").write_text(
                assembly.to_fasta())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
