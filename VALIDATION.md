# Validation

In-silico validation only. Nothing here is wet-lab evidence.

## Reference proteins

| Protein | Source | Length | Published MW | Tool MW | Published pI | Tool pI |
|---|---|---|---|---|---|---|
| Green fluorescent protein, *Aequorea victoria* | UniProtKB P42212 (CC BY 4.0) | 238 aa | 26,886.3 Da | 26,886.3 Da | 5.67 | 5.67 |
| Lysozyme C, *Gallus gallus*, mature chain (residues 19–147 of the precursor) | UniProtKB P00698 (CC BY 4.0) | 129 aa | 14,313.1 Da | 14,313.1 Da | 9.32 | 9.32 |

Published MW/pI are ExPASy ProtParam values for the untagged sequences
(ProtParam: Gasteiger et al., *Nucleic Acids Res* 2005; pI method:
Bjellqvist et al., *Electrophoresis* 1993, 14:1023–1031 and 1994,
15:529–539). Sequences are stored verbatim in `examples/`.

Note the lysozyme value is for the mature 129 aa chain, not the 147 aa
precursor, and MW assumes reduced cysteines (native lysozyme has 4
disulfides, ~8 Da lighter).

## Checks run by the test suite

`python3 -m unittest discover -s tests` — 97 tests, all passing at v1.1 (94 at v1.0, 86 at v0.9, 75 at v0.8, 59 at v0.7, 42 at v0.5, 35 at v0.3, 15 at v0.2):

- MW and pI of both reference proteins within 1 Da / 0.05 pH of the
  published values above.
- Codon-optimised GFP DNA translates back to exactly the input protein.
- C-terminal His6 construct ends `GGSHHHHHH`, ends with TAA stop, and
  contains zero rare codons (synonymous fraction < 0.10).
- N-terminal His6 starts `MHHHHHHGGS…`; a protein without an initiator
  Met gets one added plus a warning.
- EcoRI/XhoI flanks appear at the insert ends and in the primers, and
  neither enzyme cuts inside the optimised CDS.
- Restriction-site positions are 1-based and correct on a synthetic
  sequence; reverse complement and Tm ordering sanity checks.
- Invalid residues (e.g. X) and empty input are rejected.
- Vector simulation on a synthetic demo vector: EcoRI/XhoI stuffer
  removal, in-frame translation into vector His6 (`LEHHHHHH`),
  Shine–Dalgarno spacing, digest fragments summing to plasmid size,
  GenBank output; same result when the vector file is supplied
  reverse-complemented (orientation auto-flip); missing/non-unique
  flanking enzyme rejected; upstream in-frame His6 ORF detected as a
  fusion warning; nearest-neighbour Tm ordering sanity check.

## Solubility predictor

Validated on a held-out, similarity-cluster-aware test split of eSOL
— see MODEL_CARD.md for the full table (shipped SVR/gradient-boosting
ensembles vs the v0.3 ridge models), calibration bins, scatter
figure and the full candidate-experiment table (`results/`). Model
selection was by train-split GroupKFold CV only. GFP/lysozyme scores in the model card are
examples only, not validation (neither is an eSOL training protein,
and no wet-lab solubility was measured for them here).

## CLI behaviour

`tests/test_cli.py` checks grouped `--help`, plain `error: ...`
messages with exit code 2 and no tracebacks for bad inputs
(missing/empty/multi-record FASTA, invalid residues, mismatched
reference values, out-of-range truncations/positions, unwritable
output paths), and the JSON block schema.

## Gibson / Golden Gate / Sanger / risk panel

Unit tests (`tests/test_assembly.py`, `test_sanger.py`, `test_risk.py`)
use the synthetic demo vector and synthetic reads derived from the
example plasmid, labelled synthetic in the test files:

- Gibson by enzyme and by position: CDS intact/in-frame in the
  simulated plasmid, overlap primers match backbone ends.
- Golden Gate: primer site/spacer/overhang construction, synonymous
  domestication of an internal BsaI site (protein unchanged),
  overhang fidelity warnings, assembly into a synthetic destination
  vector (stuffer removed, CDS in frame).
- Sanger: exact and reverse-strand synthetic reads match; a synthetic
  point mutation is located with synonymous/nonsynonymous effect; a
  synthetic 1 bp insertion is detected; an unrelated read is called
  no-match; minimal .ab1 parser tested on a synthetic ABIF blob.
- Risk panel: GFP panel structure; hydrophobic/cysteine red flags on
  a synthetic sequence.

These are software correctness checks on synthetic data, not
evidence that assemblies will work at the bench.

## Sources

- UniProtKB P42212, P00698 — https://www.uniprot.org (CC BY 4.0)
- Nakamura, Gojobori & Ikemura (2000), Codon Usage Database, Kazusa
  DNA Research Institute — codon fractions approximated from the
  *E. coli* K-12 table
- Bjellqvist et al. (1993/1994) — pKa values for theoretical pI
- Gasteiger et al. (2005), ExPASy ProtParam — MW/pI reference values
- SantaLucia (1998), *Proc Natl Acad Sci USA* 95:1460–1465 — NN Tm
  parameters; von Ahsen et al. (2001), *Clin Chem* 47:1956–1961 — Mg2+
  monovalent-equivalent correction
- Niwa, Kanamori, Ueda & Taguchi (2009), *Proc Natl Acad Sci USA*
  106:4201–4206; Niwa et al. (2012), *PNAS* 109:8937–8942 — eSOL
  solubility data (CC BY-SA 2.1 Japan via LSDB Archive)
- Lin et al. (2023), *Science* 379:1123–1130 — ESM-2 protein language
  model (8M variant used for frozen embeddings)
