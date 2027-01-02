"""Command-line interface: python -m ecoli_construct [options]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core import RESTRICTION_SITES, clean_protein, design, parse_fasta
from .hotspots import (aggregation_hotspots, format_hotspot_track,
                       hotspots_svg)
from .vector import clone_into_vector, parse_vector
from .solubility import (batch_rank, compare_to_references,
                         compare_variants, mutation_scan,
                         nearest_known_proteins, parse_batch_fasta,
                         parse_reference_fasta, parse_references_csv,
                         predict_solubility)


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


def _positive_int(value: str) -> int:
    """argparse type: integer >= 1, with a plain error message."""
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{value!r} is not a whole number") from None
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def _parse_positions(spec: str, length: int) -> list[int]:
    """Parse '1-50' / '10,25,40-60' into sorted unique 1-based positions."""
    positions: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            if "-" in part:
                lo_s, hi_s = part.split("-", 1)
                lo, hi = int(lo_s), int(hi_s)
                if lo > hi:
                    raise ValueError
                positions += range(lo, hi + 1)
            else:
                positions.append(int(part))
        except ValueError:
            raise ValueError(
                f"invalid --mutation-scan-positions {spec!r}: use "
                "e.g. '1-50' or '10,25,40-60' (1-based)") from None
    if not positions:
        raise ValueError("--mutation-scan-positions is empty")
    bad = [p for p in positions if not 1 <= p <= length]
    if bad:
        raise ValueError(
            f"mutation-scan position(s) {bad[:5]} outside "
            f"1-{length} for this protein")
    return sorted(set(positions))


def _parse_truncation(spec: str, length: int) -> tuple[str, int, int]:
    """Parse 'NAME:START-END' truncation spec with a plain error."""
    name, sep, rng = spec.partition(":")
    lo_s, dash, hi_s = rng.partition("-")
    try:
        if not sep or not dash:
            raise ValueError
        lo, hi = int(lo_s), int(hi_s)
    except ValueError:
        raise ValueError(
            f"invalid --variant-truncation {spec!r}: use "
            "NAME:START-END, e.g. 'core:10-200'") from None
    if not 1 <= lo <= hi <= length:
        raise ValueError(
            f"truncation {spec!r} outside 1-{length} "
            "(need 1 <= START <= END <= protein length)")
    return name, lo, hi


def _load_references(args) -> list[dict]:
    """Reference proteins from --reference/--references-csv args."""
    references = []
    for ref_path in args.reference:
        for rname, rseq in parse_reference_fasta(ref_path.read_text()):
            references.append({"name": rname, "sequence": rseq})
    if references:
        if len(args.reference_solubility) != len(references):
            raise ValueError(
                f"got {len(references)} reference record(s) but "
                f"{len(args.reference_solubility)} "
                "--reference-solubility value(s); give one measured "
                "soluble % per reference, in order")
        for ref, val in zip(references, args.reference_solubility):
            ref["measured_soluble_percent"] = val
    elif args.reference_solubility:
        raise ValueError("--reference-solubility needs --reference")
    if args.references_csv:
        references += parse_references_csv(
            args.references_csv.read_text())
    return references


def format_batch(report: dict) -> str:
    lines = [f"Batch ranking: {report['n_ranked']} candidate(s) "
             f"ranked, {report['n_errors']} invalid record(s) "
             f"(model: {report['model_used']})",
             f"{'rank':>4}  {'name':<28} {'aa':>5}  {'soluble %':>9}  "
             f"{'80% interval':>13}  risk"]
    for r in report["ranked"]:
        lo, hi = r["interval_80_percent"]
        line = (f"{r['rank']:>4}  {r['name'][:28]:<28} "
                f"{r['length_aa']:>5}  "
                f"{r['predicted_soluble_percent']:>9}  "
                f"{lo:>5}-{hi:<7}  {r['risk_band']}")
        if "reference_adjusted_percent" in r:
            line += (f"  | reference-adjusted "
                     f"{r['reference_adjusted_percent']}% "
                     f"({r['reference_adjusted_risk_band']}; "
                     f"{r['predicted_difference_vs_reference_points']:+} "
                     f"vs reference)")
        lines.append(line)
        lines += [f"      WARNING ({r['name']}): {w}"
                  for w in r["warnings"]]
    for e in report["errors"]:
        lines.append(f"  ERROR {e['name']}: {e['error']}")
    if report["reference_comparison"]:
        rc = report["reference_comparison"]
        for r in rc["references"]:
            lines.append(
                f"  Reference {r['name']}: you measured "
                f"{r['measured_soluble_percent']}%, model predicts "
                f"{r['predicted_soluble_percent']}% (model error "
                f"{r['model_error_points']:+} points)")
        lines.append(f"  Note: {rc['note']}")
    lines += [f"Caveat: {c}" for c in report["caveats"]]
    return "\n".join(lines)


def write_batch_csv(report: dict, path: Path) -> None:
    import csv as _csv
    with open(path, "w", newline="") as fh:
        writer = _csv.writer(fh)
        writer.writerow([
            "rank", "name", "original_name", "length_aa",
            "predicted_soluble_percent", "interval_80_low_percent",
            "interval_80_high_percent", "risk_band",
            "reference_adjusted_percent",
            "reference_adjusted_risk_band",
            "predicted_difference_vs_reference_points", "error"])
        for r in report["ranked"]:
            writer.writerow([
                r["rank"], r["name"], r["original_name"],
                r["length_aa"], r["predicted_soluble_percent"],
                r["interval_80_percent"][0],
                r["interval_80_percent"][1], r["risk_band"],
                r.get("reference_adjusted_percent", ""),
                r.get("reference_adjusted_risk_band", ""),
                r.get("predicted_difference_vs_reference_points",
                      ""), ""])
        for e in report["errors"]:
            writer.writerow(["", e["name"], e["original_name"],
                             "", "", "", "", "", "", "", "",
                             e["error"]])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="ecoli-construct",
        description="Design an E. coli expression construct from a protein "
                    "sequence: codon optimisation, His-tag, restriction "
                    "sites, primers, MW/pI/SDS-PAGE, cloning/assembly "
                    "simulation, solubility prediction and Sanger "
                    "verification. Examples: --fasta protein.fasta "
                    "--solubility --nearest 5 --risk-panel")
    src = ap.add_argument_group(
        "input").add_mutually_exclusive_group()
    src.add_argument("--sequence", help="protein sequence (raw amino-acid letters)")
    src.add_argument("--fasta", type=Path, help="FASTA file with one protein record")
    src.add_argument("--batch", type=Path, metavar="FASTA",
                    help="multi-record FASTA of candidate proteins to "
                         "rank by predicted solubility (standalone "
                         "mode; combine with --reference, --json, "
                         "--batch-csv, --out-prefix)")
    design_g = ap.add_argument_group("construct design")
    design_g.add_argument("--name", help="construct name (default: FASTA header)")
    design_g.add_argument("--his-tag", choices=["n", "c", "both", "none"],
                    default="c")
    design_g.add_argument("--flank5", choices=sorted(RESTRICTION_SITES),
                    help="5' flanking restriction site")
    design_g.add_argument("--flank3", choices=sorted(RESTRICTION_SITES),
                    help="3' flanking restriction site")
    design_g.add_argument("--avoid", action="append", default=[],
                    choices=sorted(RESTRICTION_SITES),
                    help="enzyme site to avoid inside the CDS (repeatable)")
    design_g.add_argument("--vector", type=Path,
                    help="circular vector FASTA/GenBank to clone into "
                         "(needs --flank5 and --flank3)")
    design_g.add_argument("--vector-his-tag", action="store_true",
                    help="omit the stop codon to translate into a "
                         "vector-encoded C-terminal His-tag "
                         "(use with --his-tag n or none)")
    sol_g = ap.add_argument_group(
        "solubility prediction and comparison")
    sol_g.add_argument("--solubility", action="store_true",
                    help="also predict soluble fraction (eSOL-trained; "
                         "see MODEL_CARD.md)")
    sol_g.add_argument("--solubility-model", choices=["auto", "esm", "esm+phys", "baseline"],
                    default="auto",
                    help="auto = best held-out model (ESM needs the "
                         "[solubility] extra; baseline is stdlib-only)")
    sol_g.add_argument("--reference", type=Path, action="append", default=[],
                    help="FASTA of a protein you have already tested "
                         "(repeatable; may contain several records). "
                         "Implies --solubility")
    sol_g.add_argument("--reference-solubility", type=float, action="append",
                    default=[],
                    help="measured soluble %% for each --reference "
                         "record, in order (repeatable)")
    sol_g.add_argument("--references-csv", type=Path,
                    help="CSV of tested references with columns "
                         "name,sequence,solubility_percent. "
                         "Implies --solubility")
    sol_g.add_argument("--nearest", type=_positive_int, nargs="?", const=5,
                    metavar="N",
                    help="show N most similar eSOL training proteins "
                         "with measured solubility (default 5). "
                         "Implies --solubility")
    sol_g.add_argument("--mutation-scan", action="store_true",
                    help="score all single amino-acid substitutions "
                         "with the baseline model and rank them "
                         "(slow for long proteins; see "
                         "--mutation-scan-positions)")
    sol_g.add_argument("--mutation-scan-top", type=_positive_int, default=20,
                    help="mutations to list at each end (default 20)")
    sol_g.add_argument("--mutation-scan-positions",
                    help="restrict scan to positions, e.g. '1-50' "
                         "or '10,25,40-60' (1-based)")
    sol_g.add_argument("--mutation-scan-workers", type=_positive_int, default=4,
                    help="parallel workers for the scan (default 4; "
                         "1 = single process)")
    sol_g.add_argument("--mutation-scan-csv", type=Path,
                    help="also write top/worst mutations to this CSV")
    sol_g.add_argument("--variants", type=Path,
                    help="multi-record FASTA of extra construct "
                         "variants to rank by predicted solubility; "
                         "the target (--fasta/--sequence) is the "
                         "first/wild-type variant")
    sol_g.add_argument("--variant-tags", action="store_true",
                    help="also compare target with no tag, N-terminal "
                         "His6 and C-terminal His6 variants")
    sol_g.add_argument("--variant-truncation", action="append",
                    default=[], metavar="NAME:START-END",
                    help="add a truncation variant of the target, "
                         "e.g. 'core:10-200' (repeatable, 1-based "
                         "inclusive)")
    asm_g = ap.add_argument_group("assembly and risk panel")
    asm_g.add_argument("--assembly", choices=["gibson", "golden-gate"],
                    help="assembly design (Gibson needs --vector plus "
                         "--gibson-enzyme or --gibson-position; Golden "
                         "Gate optionally uses --vector as destination)")
    asm_g.add_argument("--gibson-enzyme", choices=sorted(RESTRICTION_SITES),
                    help="single-cutter enzyme to linearise the vector")
    asm_g.add_argument("--gibson-position", type=_positive_int,
                    help="1-based insertion point in the vector")
    asm_g.add_argument("--gg-enzyme", choices=["BsaI", "BsmBI"], default="BsaI")
    asm_g.add_argument("--overhang5", help="Golden Gate 5' overhang (4 nt)")
    asm_g.add_argument("--overhang3", help="Golden Gate 3' overhang (4 nt)")
    asm_g.add_argument("--hotspots", action="store_true",
                    help="aggregation hotspot heuristic track "
                         "(per-residue window score + regions; "
                         "not TANGO/AGGRESCAN)")
    asm_g.add_argument("--hotspots-top", type=_positive_int,
                    default=10,
                    help="hotspot regions to list (default 10)")
    asm_g.add_argument("--hotspots-csv", type=Path,
                    help="also write per-residue hotspot track "
                         "to this CSV")
    asm_g.add_argument("--hotspots-svg", type=Path,
                    help="also write hotspot track plot to this SVG")
    asm_g.add_argument("--risk-panel", action="store_true",
                    help="expression risk traffic-light panel (heuristics)")
    sanger_g = ap.add_argument_group(
        "Sanger verification (standalone mode)")
    sanger_g.add_argument("--verify-reads", type=Path,
                    help="Sanger read file (.fasta/.fa or .ab1) to verify "
                         "against --expected-plasmid (standalone mode)")
    sanger_g.add_argument("--expected-plasmid", type=Path,
                    help="expected plasmid FASTA/GenBank for --verify-reads")
    out_g = ap.add_argument_group("output")
    out_g.add_argument("--json", action="store_true", help="output JSON")
    out_g.add_argument("--out-prefix", type=Path,
                    help="also write <prefix>.txt/.json/.fasta files "
                         "(batch mode: .txt/.json/.csv)")
    out_g.add_argument("--batch-csv", type=Path,
                    help="batch mode: also write ranked results to "
                         "this CSV")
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
        if args.batch:
            incompatible = [flag for flag, on in [
                ("--vector", args.vector),
                ("--assembly", args.assembly),
                ("--nearest", args.nearest),
                ("--mutation-scan", args.mutation_scan),
                ("--variants", args.variants),
                ("--variant-tags", args.variant_tags),
                ("--variant-truncation", args.variant_truncation),
                ("--risk-panel", args.risk_panel),
                ("--hotspots", args.hotspots),
                ("--name", args.name),
                ("--flank5", args.flank5), ("--flank3", args.flank3),
            ] if on]
            if incompatible:
                raise ValueError(
                    "--batch ranks candidates by solubility only; "
                    "it cannot combine with "
                    + ", ".join(incompatible))
            references = _load_references(args)
            report = batch_rank(
                parse_batch_fasta(args.batch.read_text()),
                model=args.solubility_model,
                references=references or None)
            text = format_batch(report)
            print(json.dumps(report, indent=2) if args.json else text)
            try:
                if args.batch_csv:
                    write_batch_csv(report, args.batch_csv)
                if args.out_prefix:
                    args.out_prefix.with_suffix(".txt").write_text(
                        text + "\n")
                    args.out_prefix.with_suffix(".json").write_text(
                        json.dumps(report, indent=2) + "\n")
                    write_batch_csv(
                        report, args.out_prefix.with_suffix(".csv"))
            except OSError as exc:
                print(f"error: cannot write output files: {exc}",
                      file=sys.stderr)
                return 2
            return 0
        if not args.fasta and not args.sequence:
            raise ValueError("give --sequence/--fasta, --batch "
                             "candidates.fasta, or --verify-reads "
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
        references = _load_references(args)
        solubility = None
        reference_comparison = None
        if args.solubility or references or args.nearest:
            solubility = predict_solubility(protein,
                                            model=args.solubility_model)
        if references:
            reference_comparison = compare_to_references(
                protein, references, model=solubility["model_used"])
        nearest = None
        if args.nearest:
            nearest = nearest_known_proteins(protein, n=args.nearest)
        scan = None
        if args.mutation_scan:
            scan_positions = None
            if args.mutation_scan_positions:
                scan_positions = _parse_positions(
                    args.mutation_scan_positions, len(protein))
            scan = mutation_scan(
                protein, top=args.mutation_scan_top,
                positions=scan_positions,
                workers=args.mutation_scan_workers)
        variant_comparison = None
        variant_list = []
        if args.variants or args.variant_tags or args.variant_truncation:
            variant_list.append({
                "name": (args.name or name)
                + (" (no tag)" if args.variant_tags else ""),
                "sequence": protein})
            if args.variant_tags:
                variant_list += [
                    {"name": "N-His6",
                     "sequence": "MHHHHHHGGS" + protein},
                    {"name": "C-His6",
                     "sequence": protein + "GGSHHHHHH"},
                ]
            for spec in args.variant_truncation:
                vname, lo_i, hi_i = _parse_truncation(
                    spec, len(protein))
                variant_list.append({
                    "name": vname or f"{lo_i}-{hi_i}",
                    "sequence": protein[lo_i - 1:hi_i]})
            if args.variants:
                for vname, vseq in parse_reference_fasta(
                        args.variants.read_text()):
                    variant_list.append({"name": vname,
                                         "sequence": vseq})
            variant_comparison = compare_variants(
                variant_list, model=args.solubility_model)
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
        hotspots = None
        if args.hotspots:
            hotspots = aggregation_hotspots(
                protein, top=args.hotspots_top)
        risk = None
        if args.risk_panel:
            from .risk import expression_risk_panel
            risk = expression_risk_panel(
                result.construct_protein, cds=result.cds,
                solubility_model=args.solubility_model)
    except FileNotFoundError as exc:
        print(f"error: file not found: {exc.filename}",
              file=sys.stderr)
        return 2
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
            f"soluble (80% interval "
            f"{s['interval_80_percent'][0]}-"
            f"{s['interval_80_percent'][1]}%; {s['risk_band']}; "
            f"model: {s['model_used']})",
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
    if nearest:
        report["nearest_known_proteins"] = nearest
        lines = ["", "Nearest known proteins (eSOL training data):"]
        for nb in nearest["neighbours"]:
            lines.append(
                f"  {nb['gene']} ({nb['uniprot']}, "
                f"{nb['length_aa']} aa): measured "
                f"{nb['measured_soluble_percent']}% soluble, "
                f"similarity {nb['kmer3_similarity']}")
        lines += [f"  WARNING: {w}" for w in nearest["warnings"]]
        lines.append(f"  Note: {nearest['note']}")
        text += "\n" + "\n".join(lines)
    if scan:
        report["mutation_scan"] = scan
        lines = ["", f"Mutation scan: {scan['substitutions_scored']} "
                 f"substitutions at {scan['positions_scanned']} "
                 f"positions; wild type predicted "
                 f"{scan['wild_type_predicted_soluble_percent']}% "
                 f"(80% interval "
                 f"{scan['wild_type_interval_80_percent'][0]}-"
                 f"{scan['wild_type_interval_80_percent'][1]}%)",
                 "  Top predicted improvements:"]
        for m in scan["top_improvements"]:
            lines.append(
                f"    {m['mutation']}: "
                f"{m['predicted_soluble_percent']}% "
                f"({m['delta_vs_wild_type_points']:+} points)"
                + (" [in hotspot]" if m.get(
                    "in_aggregation_hotspot") else ""))
        lines.append("  Worst predicted:")
        for m in scan["worst"]:
            lines.append(
                f"    {m['mutation']}: "
                f"{m['predicted_soluble_percent']}% "
                f"({m['delta_vs_wild_type_points']:+} points)"
                + (" [in hotspot]" if m.get(
                    "in_aggregation_hotspot") else ""))
        lines += [f"  Caveat: {c}" for c in scan["caveats"]]
        text += "\n" + "\n".join(lines)
        if args.mutation_scan_csv:
            import csv as _csv
            try:
                fh = open(args.mutation_scan_csv, "w", newline="")
            except OSError as exc:
                print(f"error: cannot write "
                      f"{args.mutation_scan_csv}: {exc.strerror}",
                      file=sys.stderr)
                return 2
            with fh:
                writer = _csv.writer(fh)
                writer.writerow(["mutation", "position", "from", "to",
                                 "predicted_soluble_percent",
                                 "delta_vs_wild_type_points",
                                 "screening_delta_points", "end"])
                for end, entries in (
                        ("top", scan["top_improvements"]),
                        ("worst", scan["worst"])):
                    for m in entries:
                        writer.writerow([
                            m["mutation"], m["position"], m["from"],
                            m["to"], m["predicted_soluble_percent"],
                            m["delta_vs_wild_type_points"],
                            m["screening_delta_points"], end])
    if variant_comparison:
        report["variant_comparison"] = variant_comparison
        lines = ["", "Variant comparison (ranked by predicted "
                 f"solubility, model: "
                 f"{variant_comparison['model_used']}):"]
        for v in variant_comparison["variants_ranked"]:
            lines.append(
                f"  {v['rank']}. {v['name']} ({v['length_aa']} aa): "
                f"{v['predicted_soluble_percent']}% (80% interval "
                f"{v['interval_80_percent'][0]}-"
                f"{v['interval_80_percent'][1]}%; {v['risk_band']}; "
                f"{v['delta_vs_first_points']:+} vs "
                f"{variant_comparison['reference_variant']})")
        lines += [f"  Caveat: {c}"
                  for c in variant_comparison["caveats"]]
        text += "\n" + "\n".join(lines)
    if hotspots:
        report["aggregation_hotspots"] = hotspots
        lines = ["", f"Aggregation hotspots (heuristic window "
                 f"score, threshold {hotspots['threshold']}; "
                 f"peak {hotspots['peak_score']}; "
                 f"{hotspots['n_regions_total']} region(s)):",
                 format_hotspot_track(protein, hotspots)]
        for r in hotspots["regions"]:
            lines.append(
                f"  {r['start']}-{r['end']} {r['sequence']} "
                f"(peak {r['peak_window_score']}, mean KD "
                f"{r['mean_hydropathy_kd']})")
        if not hotspots["regions"]:
            lines.append("  no region above threshold")
        lines += [f"  Caveat: {c}" for c in hotspots["caveats"]]
        text += "\n" + "\n".join(lines)
        try:
            if args.hotspots_csv:
                import csv as _csv
                with open(args.hotspots_csv, "w", newline="") as fh:
                    writer = _csv.writer(fh)
                    writer.writerow(["position", "residue",
                                     "hotspot_score",
                                     "in_hotspot_region"])
                    marked = set()
                    for r in hotspots["regions"]:
                        marked.update(range(r["start"],
                                            r["end"] + 1))
                    for i, (aa, score) in enumerate(
                            zip(protein, hotspots["track"]),
                            start=1):
                        writer.writerow([i, aa, score,
                                         i in marked])
            if args.hotspots_svg:
                args.hotspots_svg.write_text(
                    hotspots_svg(protein, hotspots))
        except OSError as exc:
            print(f"error: cannot write hotspot output: {exc}",
                  file=sys.stderr)
            return 2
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
    try:
        _write_outputs(args, report, text, result, cloning, assembly)
    except OSError as exc:
        print(f"error: cannot write output files: {exc}",
              file=sys.stderr)
        return 2
    return 0


def _write_outputs(args, report, text, result, cloning, assembly):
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


if __name__ == "__main__":
    raise SystemExit(main())
