# E. coli Expression Construct Designer

A small, dependency-free Python tool (v0.2) that turns a protein sequence
into a first-draft *E. coli* expression construct: codon-optimised coding
sequence, optional His6 tag, flanking restriction sites, PCR primers, and
the numbers you check after IPTG induction and purification — predicted
molecular weight, theoretical pI, and the expected SDS-PAGE band.

Built as a learning/portfolio project connecting bench experience
(*E. coli* cultivation, IPTG-induced expression, His-tag purification,
SDS-PAGE, Bradford assay) with the in-silico design step that comes
before it. **It has not been wet-lab validated** — see Limitations.

## Quick start

Requires Python 3.10+. No third-party packages.

```bash
# From a FASTA file, C-terminal His6, EcoRI/XhoI flanks
python3 -m ecoli_construct --fasta examples/gfp_P42212.fasta \
    --his-tag c --flank5 EcoRI --flank3 XhoI

# From a raw sequence, N-terminal His6, JSON output
python3 -m ecoli_construct --sequence MSKGEELFTGVVPILVELDGDVNGHK \
    --his-tag n --json

# Also write report files (.txt / .json / .fasta)
python3 -m ecoli_construct --fasta examples/gfp_P42212.fasta \
    --his-tag c --flank5 EcoRI --flank3 XhoI \
    --out-prefix examples/gfp_construct
```

Options: `--his-tag n|c|both|none` (default `c`), `--flank5/--flank3`
(one of NdeI, NcoI, EcoRI, BamHI, HindIII, XhoI, SalI, NotI, KpnI, SacI,
PstI, SpeI, NheI, XbaI), `--avoid ENZYME` (repeatable; flanking enzymes
are avoided internally automatically).

## Vector-aware cloning (v0.2)

Give it your actual plasmid sequence and it simulates the cloning
instead of just designing an insert in isolation:

```bash
# Clone GFP into a vector (FASTA or GenBank), using the vector's own
# C-terminal His-tag (stop codon omitted, frame verified)
python3 -m ecoli_construct --fasta examples/gfp_P42212.fasta \
    --his-tag none --vector-his-tag --flank5 EcoRI --flank3 XhoI \
    --vector examples/synthetic_vector.fasta \
    --out-prefix examples/gfp_in_synthetic_vector
# writes ..._plasmid.gb / ..._plasmid.fasta for SnapGene/Benchling
```

Checks performed against the supplied vector:
- both flanking enzymes cut the vector **exactly once** (circular search);
- **orientation auto-detection** — many pET files are numbered on the
  opposite strand to the expression cassette; the vector is flipped for
  simulation and this is reported;
- double-digest + ligation simulated; stuffer size and recombinant
  plasmid size/sequence produced (GenBank with insert features);
- **junction frame**: translation into a vector C-terminal His6 when
  `--vector-his-tag` is used (added residues + full-length MW reported),
  or a warning that your own stop blocks the vector tag;
- **upstream in-frame ORF** detection (e.g. a vector N-terminal
  His/thrombin/T7 tag that would make your product an N-terminal fusion);
- Shine–Dalgarno motif + spacing upstream of the insert ATG;
- T7 promoter/terminator sequencing-primer sites and distance to insert;
- diagnostic digest fragment sizes for checking clones on a gel.

`examples/synthetic_vector.fasta` is a **synthetic demo sequence, not a
real plasmid** — use your own vector's verified sequence file.

## Example output (GFP, UniProt P42212)

```
Construct: P42212
Input protein: 238 aa -> construct 247 aa (His-tag: c, flanks: EcoRI / XhoI)
CDS: 744 bp incl. stop, GC 48.7% (30 bp windows 23.3-76.7%), rare codons: 0
MW: 27.91 kDa (27910.3 Da), theoretical pI 6.03
Expected SDS-PAGE band: ~27.9 kDa; suggested gel: 12%
Internal restriction sites in CDS: NdeI@[229, 649], NcoI@[690]
Forward primer (30 nt, GC 50.0%, Tm NN 60.8 C): GCGCGAATTCATGAGCAAAGGCGAAGAACT
Reverse primer (35 nt, GC 48.6%, Tm NN 60.1 C): GCGCCTCGAGTTAATGATGATGATGATGATGGCTG
Amplicon: 764 bp
```

Full saved example: `examples/gfp_construct.txt` (+ `.json`, `.fasta`).

## Methods

- **Codon optimisation** — greedy, one codon at a time. Synonymous codons
  are ranked by approximate *E. coli* K-12 synonymous-codon fractions
  (share of that amino acid's codons), rounded from the Kazusa Codon
  Usage Database (Nakamura, Gojobori & Ikemura, *Nucleic Acids Res*
  2000). A codon is skipped if it would create a restriction site the
  user asked to avoid (or a flanking-enzyme site) or a homopolymer run
  of ≥ 6 nt, when a synonymous alternative avoids it. A soft penalty
  discourages codons that push the local 30 bp GC window outside
  40–60%; overall and window GC are reported. Codons with synonymous
  fraction < 0.10 (e.g. AGA/AGG Arg, CTA Leu) count as "rare" and are
  reported — the optimiser avoids them by construction. Stop codon is
  TAA.
- **His-tag** — His6 with a short GGS linker. N-terminal:
  `M-HHHHHH-GGS-<protein>` (input kept whole, including its own Met if
  present). C-terminal: `<protein>-GGS-HHHHHH` before the stop. If the
  input has no initiator Met and no N-terminal tag, one is added and
  flagged.
- **Restriction sites** — the CDS is scanned for 14 common cloning
  enzymes; internal sites are reported with 1-based positions.
  Flanking sites are added outside the CDS and into the primers, with a
  4 nt GCGC clamp for efficient cutting near the fragment end.
- **Primers** — gene-specific part lengthened (18–30 nt) until its
  nearest-neighbour Tm reaches ~60 °C (SantaLucia 1998 unified
  parameters; 50 mM Na+, 1.5 mM Mg2+ via von Ahsen monovalent
  equivalent, 250 nM primer). The basic-formula Tm is reported
  alongside. A heuristic 3′-complementarity screen flags primer-dimer/
  hairpin risk (≥4 nt), but there is no full hairpin/dimer or
  mispriming analysis — verify before ordering.
- **MW** — average residue masses + one water (ExPASy ProtParam style),
  free termini, reduced cysteines (disulfides not subtracted).
- **pI** — Bjellqvist pKa values (Bjellqvist et al., *Electrophoresis*
  1993/1994) as applied by ProtParam/Biopython, including
  terminal-residue adjustments; solved by bisection on net charge.
- **SDS-PAGE** — expected band ≈ MW in kDa; gel % suggested by size
  (<15 kDa: 15%, 15–40: 12%, 40–80: 10%, >80: 8%). Real migration can
  differ (charge, hydrophobicity, incomplete denaturation, PTMs).

## Validation

`tests/` (15 tests, `python3 -m unittest discover -s tests`)
checks, among other things, MW/pI of two public sequences against
published ProtParam values — see `VALIDATION.md`:

| Protein | Accession | Length | MW (published → tool) | pI (published → tool) |
|---|---|---|---|---|
| GFP, *Aequorea victoria* | UniProt P42212 | 238 aa | 26,886.3 Da → 26,886.3 Da | 5.67 → 5.67 |
| Lysozyme C, *Gallus gallus* (mature, 19–147) | UniProt P00698 | 129 aa | 14,313.1 Da → 14,313.1 Da | 9.32 → 9.32 |

Sequences are from UniProtKB (CC BY 4.0) and kept in `examples/`.

## Limitations — what is NOT claimed

- **No wet-lab validation.** No construct from this tool has been
  cloned, expressed, or purified. It is a design aid, not evidence that
  any protein will express solubly (or at all) in *E. coli*.
- Codon fractions are rounded approximations used for ranking, not an
  exact host table; the optimiser is greedy and local — it does not
  model mRNA secondary structure (especially at the 5′ end / RBS
  spacing), codon-pair bias, tRNA abundance dynamics, or repeat
  avoidance beyond homopolymers. Local GC windows can still be extreme
  where the amino-acid composition forces it (see GFP example).
- No signal-peptide, solubility, toxicity, disulfide, or PTM prediction.
  Vector checks are only as good as the vector file you supply — the
  tool cannot verify that file matches the plasmid in your freezer.
  NdeI/NcoI flanks contain their own ATG — the tool warns, and the
  upstream-ORF check catches most frame surprises, but confirm the
  recombinant in a plasmid editor and by sequencing.
- Primer Tm is a nearest-neighbour estimate under assumed buffer
  conditions; hairpin/dimer screening is a simple 3′-complementarity
  heuristic, with no specificity/mispriming analysis.
- MW/pI ignore PTMs, proteolytic processing, and disulfide formation.

## Project layout

```
ecoli_construct/   core.py (design) + vector.py (cloning simulation) + cli.py
examples/          GFP / lysozyme FASTA, synthetic demo vector,
                   saved construct + recombinant plasmid reports
tests/             unittest suite
VALIDATION.md      validation details and sources
```

## Licence

MIT (see `LICENSE`). Example sequences: UniProtKB, CC BY 4.0.
