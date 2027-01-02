# E. coli Expression Construct Designer

[![tests](https://github.com/VGtheG04T/ecoli-construct-designer/actions/workflows/tests.yml/badge.svg)](https://github.com/VGtheG04T/ecoli-construct-designer/actions/workflows/tests.yml)

**What it does:** give it a protein sequence and it designs a
first-draft *E. coli* expression construct — codon-optimised DNA,
His-tag, primers, cloning/assembly checks against your vector.
**It also predicts** soluble fraction (eSOL-trained ML model with
uncertainty intervals, comparison against proteins you have already
tested, mutation scan and variant ranking) and verifies Sanger reads
against the expected plasmid.
**Honest limits:** in-silico design aid only, **not wet-lab
validated**; solubility R²=0.449 on held-out proteins (see
MODEL_CARD.md), so treat scores as triage, not guarantees.

v1.1; core dependency-free (Python 3.10+, stdlib only), solubility
ML is an optional extra. Built as a learning/portfolio project
connecting bench experience (*E. coli* cultivation, IPTG-induced
expression, His-tag purification, SDS-PAGE, Bradford assay) with
the in-silico design step that comes before it.

## Quick start

Requires Python 3.10+. No third-party packages for the core tool
and the baseline solubility model. Run from the repo root as
below, or `pip install .` for the `ecoli-construct` command
(same flags). `--help` lists flags grouped by task; user errors
print `error: ...` and exit 2, never a traceback.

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

## Solubility prediction

`--solubility` predicts the soluble fraction from sequence, trained on
the public **eSOL** dataset (Niwa et al., *PNAS* 2009: solubilities of
*E. coli* K-12 proteins in a chaperone-free cell-free system), with a
similarity-cluster-aware held-out test set. The default model blends
two RBF-kernel SVRs on frozen **ESM-2 8M** embeddings (final layer
and layer 3, each plus sequence/physicochemical features including
structure/disorder features) with gradient boosting distilled
from a much larger teacher (ProtT5-XL, ~3B parameters, via
UniProt's precomputed embeddings; see MODEL_CARD.md) (optional
`[solubility]` extra: torch + fair-esm, ~30 MB weights on first
use). The baseline is the same idea without ESM — SVR + gradient
boosting on 138 sequence features only, pure stdlib, no ML
dependencies. `--solubility-model auto|esm|esm+phys|baseline`;
auto uses the default and falls back to the baseline if torch is
absent. Models were selected by train-split cross-validation, never
by test score (full candidate tables in
`results/solubility_experiments.json` and
`results/solubility_experiments_r2.json`).

```bash
python3 -m ecoli_construct --fasta examples/gfp_P42212.fasta --solubility
python3 -m ecoli_construct --fasta examples/gfp_P42212.fasta \
    --solubility --solubility-model baseline   # no ML deps needed
```

Held-out test (n=626, similarity-cluster split): default blend
R²=0.449, MAE 17.9 points, Spearman 0.667 (v0.4: R²=0.434;
original ridge: R²=0.395); stdlib baseline R²=0.434; ESM alone
R²=0.365. GFP example: 67.0% predicted soluble (moderate risk);
lysozyme: 49.5% (moderate risk) — examples only, both out of
training distribution. Round-2 experiments (stacking, bagging,
pooling variants, structure features, fine-tuning probe, and
distillation from a ~3B-parameter ProtT5-XL teacher) are
documented in MODEL_CARD.md; gains are getting small, suggesting
we are near this dataset's ceiling.
Full data/split/metrics/limitations/retraining: **MODEL_CARD.md**.
It is a triage risk indicator, not a guarantee for your construct,
host or conditions, and it has no wet-lab validation.

### Compare with a protein you have already tested (v0.6)

If you have measured the soluble fraction of a protein in your own
lab, you can use it as a reference. The tool predicts both proteins
with the same model, shows how far off the model was on your known
protein, and gives a reference-adjusted estimate for the target:

```bash
python3 -m ecoli_construct --fasta examples/gfp_P42212.fasta \
    --solubility-model baseline \
    --reference examples/lysozyme_P00698_mature.fasta \
    --reference-solubility 80
```

(Illustration only: the 80% is made up for the example, and GFP and
lysozyme are both out of training distribution and dissimilar to
each other — the tool warns about exactly that. Output: target
predicted 64.6%, reference predicted 54.4% vs "measured" 80%, so
the target is predicted ~10 points more soluble than the reference;
adjusted estimate 68.3%, full-offset estimate 90.2%.)

Several references: repeat `--reference`/`--reference-solubility`
pairs (a multi-record FASTA also works, one value per record, in
order), or give a CSV with columns `name,sequence,solubility_percent`
via `--references-csv refs.csv`. With several references the median
model error (offset) is used, so one odd protein cannot dominate.

Only part of the offset is applied — a shrinkage factor
`lambda = min(0.3, n_refs/(n_refs+6))` (one reference: ~14% of its
offset; many: at most 30%) — and the unshrunk full-offset estimate
(`measured_ref + predicted_target - predicted_ref`) is shown too.
Why so cautious? We simulated this on eSOL itself (frozen test
targets, train references, out-of-fold predictions;
`scripts/simulate_reference.py`, `results/reference_simulation.json`):
within the same assay, adjustment did **not** help — default-model
test MAE went from 17.88 raw to 18.04 (1 random reference), 18.20
(3 random), 17.81 (5 most-similar references). The offset is mostly
per-protein noise, not a shared bias. The real intended use is
calibrating to *your* conditions (strain, temperature, assay),
which differ from eSOL — and that benefit cannot be validated with
public data, so no improvement is claimed. The most defensible
outputs are the comparison itself ("predicted ~10 points more
soluble than the protein you tested") and the model's error on a
protein you know. Similarity to each reference (3-mer cosine, not
identity) is reported, with warnings for very dissimilar or
extreme-valued references. Works with `--json` (structured
`reference_comparison` block) and with the stdlib baseline.

### Uncertainty, nearest proteins, mutation scan, variants (v0.7)

**Uncertainty interval.** Every solubility prediction now comes
with an 80% interval, e.g. GFP `64.6% soluble (80% interval
34.2-95.0%)` with the baseline. Half-widths are conformal-style:
the 80% quantile of train out-of-fold residuals, by predicted-value
band (mid-range predictions are the least certain, half-width
~36 points; extremes ~14-18). Measured coverage on the frozen test
set: 79% (default), 80% (baseline), 82% (ESM-only) against the 80%
target (`results/uncertainty_calibration.json`). The intervals are
wide because the model is approximate — that is the point.

**Nearest known proteins.** `--nearest 5` lists the most similar
eSOL training proteins (3-mer cosine similarity, not identity)
with their measured solubility, as context/evidence next to the
prediction. For GFP the nearest are only ~0.11 similar (it is not
an *E. coli* protein) and the tool warns accordingly. Index:
2,502 train proteins, ~1 MB packed artefact; labels eSOL (Niwa et
al., LSDB Archive, CC BY-SA 2.1 JP), sequences UniProtKB
(CC BY 4.0).

**Mutation scan.** `--mutation-scan` scores every single
amino-acid substitution (19 x length) with the baseline model's
gradient-boosting component, re-scores the top/worst 20
(`--mutation-scan-top`) with the full baseline, and ranks them.
Options: `--mutation-scan-positions 1-50` to restrict,
`--mutation-scan-csv out.csv`, `--mutation-scan-workers N`
(default 4). Runtime on this machine: GFP (238 aa, 4,522
substitutions) ~40 s; lysozyme (129 aa) ~14 s; a 500 aa protein is
roughly 3 minutes. Example top suggestions: GFP F223E/F130E/F165E
(+6 to +8 points predicted — hydrophobic-to-glutamate, plausible
direction for solubility, but several are inside the beta barrel
and could kill fluorescence); lysozyme W62K/W63K (+4). Worst:
lysozyme K96/K97 to hydrophobic (-7 to -8). Model-suggested only:
deltas are estimates well inside the prediction interval, function
and folding are not modelled, nothing is wet-lab validated. Check
active sites/conservation before ordering.

**Variant comparison.** Rank construct variants side by side:
`--variant-tags` (no tag vs N-His6 vs C-His6), `--variant-truncation
core:10-200` (repeatable), and/or `--variants variants.fasta`
(multi-record FASTA of your own variants, e.g. fusion constructs —
no fusion sequences are bundled, supply your own verified
sequence). Output is a ranked table with predicted %, 80%
interval, risk band and delta vs the first (wild-type) variant.
Example (GFP, baseline): core 10-200 67.4%, no tag 64.6%, C-His6
61.5%, N-His6 58.9% — intervals overlap heavily, so treat small
deltas as weak evidence. Combines with `--reference` in one run.

### Batch ranking (v0.9)

Rank many candidates from one multi-record FASTA — the screening
workflow ranking is actually good at (held-out Spearman 0.667 for the
default model, 0.649 baseline):

```bash
python3 -m ecoli_construct --batch examples/batch_candidates.fasta \
    --solubility-model baseline --batch-csv ranked.csv
```

Output is a ranked table (name, length, predicted %, 80%
interval, risk band); `--json` and `--out-prefix` (writes
`.txt`/`.json`/`.csv`) work too. Invalid records become error
rows instead of aborting the batch, duplicate names are made
unique (`name#2`), and `--reference` applies the same shrunk
reference adjustment to every candidate. Example (baseline):
GFP core 10-200 67.4% > GFP 64.6% > lysozyme 54.4% — intervals
overlap heavily, so neighbouring ranks are weak evidence; use it
as a shortlist, not a measurement. The example candidates are
labelled examples, out of training distribution.

### Aggregation hotspot map (v1.0)

`--hotspots` shows *where* a sequence is hydrophobic/beta-prone:
a per-residue heuristic track (7-residue window score = mean
Kyte-Doolittle hydropathy + 1.5 x (mean Chou-Fasman beta
propensity - 1) - 0.8 x charged fraction; Kyte & Doolittle,
*J Mol Biol* 1982; Chou & Fasman, *Adv Enzymol* 1978), merged
regions above threshold 1.5, a text track with `^` markers, and
optional `--hotspots-csv` / `--hotspots-svg` output. It also
feeds the risk panel and flags mutation-scan suggestions inside
hotspots (`[in hotspot]`).

```bash
python3 -m ecoli_construct --fasta examples/gfp_P42212.fasta \
    --hotspots --hotspots-svg gfp_hotspots.svg
```

Example: GFP has 4 regions (strongest 6-18 `ELFTGVVPILVEL`, peak
3.3); lysozyme has 1 (78-84 `IPCSALL`, peak 2.2). Honest limits:
this is a transparent heuristic, **not** TANGO/AGGRESCAN/CamSol,
not validated against aggregation measurements, and
structure-blind — GFP's regions are largely its buried beta
barrel, harmless when folded. Use it to focus inspection,
truncation and mutation ideas, not as an aggregation
measurement.

## Web version (v1.1)

`docs/index.html` is a static page for GitHub Pages: paste a
protein sequence and get predicted solubility, 80% interval,
risk band and the hotspot track, computed **entirely in the
browser** (Pyodide running the same stdlib baseline code and
model artefact as the CLI — identical predictions, verified
against the CLI for GFP/lysozyme). No server; the sequence never
leaves the device. Plainly: the web version uses the baseline
model (held-out R²=0.434), not the CLI's ESM-2 default blend
(R²=0.449), because the default needs torch. The bundled copies
in `docs/app/` are generated by `scripts/build_web.py` and a
test fails if they drift from the source. Once GitHub Pages is
enabled for the `docs/` folder on `main`, it lives at
https://vgtheg04t.github.io/ecoli-construct-designer/ .

## Gibson & Golden Gate assembly

```bash
# Gibson: linearise vector at a single-cutter site (or --gibson-position N),
# overlap primers designed + assembled plasmid simulated
python3 -m ecoli_construct --fasta examples/gfp_P42212.fasta --his-tag c \
    --assembly gibson --vector examples/synthetic_vector.fasta \
    --gibson-enzyme EcoRI --out-prefix examples/gfp_gibson

# Golden Gate: BsaI/BsmBI primer sites, domestication check,
# overhangs read from a destination vector if supplied
python3 -m ecoli_construct --fasta examples/gfp_P42212.fasta --his-tag c \
    --assembly golden-gate --gg-enzyme BsaI
```

Gibson overlaps are extended until their NN Tm reaches ~60 °C;
junctions/frame/SD motif are checked on the simulated plasmid
(GenBank/FASTA written with `--out-prefix`). Golden Gate checks for
internal BsaI/BsmBI sites and removes them synonymously where
possible, and warns on palindromic/repeated/reverse-complement
overhangs. No ligation-fidelity matrix is modelled and
multi-fragment assembly is not supported — see `assembly.py` docstring.

## Sanger verification

```bash
python3 -m ecoli_construct \
    --expected-plasmid examples/gfp_in_synthetic_vector_plasmid.gb \
    --verify-reads examples/synthetic_sanger_read.fasta
# (synthetic demo read; use your own .fasta reads or a single .ab1)
```

Reads are aligned to the circular expected plasmid on both strands
(seed-and-extend + banded DP); mismatches/indels are reported with
plasmid positions and synonymous/nonsynonymous effect inside the CDS,
with a plain verdict (matches / variant(s) found / wrong insert or no
match). `.ab1` basecalls+qualities are parsed directly (Phred<20 ends
trimmed); FASTA reads have no qualities, so no trimming. Heuristic
alignment for near-identical verification, not a basecaller.

## Expression risk panel

`--risk-panel` gives a traffic-light checklist: solubility score,
hydrophobic/TM-like stretch (Kyte-Doolittle window), N-terminal
hydrophobic stretch (signal-peptide-like heuristic, **not SignalP**),
cysteine count, rare-codon clusters, GC windows,
homopolymers/repeats, and a 5′ mRNA structure proxy (heuristic, not
folding). Each flag shows the measured value, threshold, implication
and mitigation. Rules of thumb for triage, not validated predictors.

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

`tests/` (97 tests; `python3 -m unittest discover -s tests`)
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
- No signal-peptide (only a labelled hydrophobic-stretch heuristic),
  toxicity, disulfide, or PTM prediction. Solubility prediction is
  eSOL-trained and in-silico only — see MODEL_CARD.md for held-out
  performance and scope.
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
ecoli_construct/   core.py (design), vector.py (cloning), solubility.py,
                   assembly.py (Gibson/Golden Gate), sanger.py, risk.py,
                   cli.py, models/ (shipped solubility weights, JSON)
scripts/           prepare_data.py + train_solubility.py (retraining)
results/           solubility metrics, test predictions, scatter figure
MODEL_CARD.md      solubility data/split/metrics/limitations
examples/          GFP / lysozyme FASTA, synthetic demo vector,
                   saved construct + recombinant plasmid reports
tests/             unittest suite
VALIDATION.md      validation details and sources
```

## Licence

MIT (see `LICENSE`). Example sequences: UniProtKB, CC BY 4.0.
