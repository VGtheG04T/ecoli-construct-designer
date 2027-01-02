# Model Card — Solubility Predictor

## What it predicts

Predicted soluble percentage (0–100) of a protein sequence, as a
triage risk indicator before ordering a construct / inducing
expression. Output includes a plain-language risk band and caveats.

## Training data (public, real measurements)

- **Labels:** eSOL database — solubilities of *E. coli* K-12 proteins
  translated in a chaperone-free reconstituted cell-free system (PURE),
  measured by centrifugation + SDS-PAGE/autoradiography.
  Niwa, Kanamori, Ueda & Taguchi, *PNAS* 2009, 106:4201–4206;
  chaperone dataset Niwa et al., *PNAS* 2012, 109:8937–8942.
  Downloaded from the LSDB Archive
  (`https://dbarchive.biosciencedbc.jp/data/esol/LATEST/esol.zip`,
  193 KB), licence **CC BY-SA 2.1 Japan**. The archive has labels and
  metadata but no sequences.
- **Sequences:** UniProtKB reviewed *E. coli* K-12 (organism_id 83333,
  CC BY 4.0), joined to eSOL on b-number (ordered locus name).
- **Cleaning:** 4,132 eSOL entries → 3,173 with a solubility value →
  3,133 matched to a UniProt sequence → dropped 3 with non-standard
  residues and 2 exact duplicate sequences → **n = 3,128**.
  Solubility clipped to [0, 100] (226 values exceeded 100%, an assay
  ratio artefact; raw values retained in the processed dataset).
  No synthetic or fabricated labels anywhere.

## Train/test split (similarity-aware, frozen)

MMseqs2/CD-HIT were not available, so clusters were built with a
documented approximation: candidate pairs with 3-mer-set Jaccard
≥ 0.12 and length ratio ≥ 0.5, compared by `difflib.SequenceMatcher`
ratio; pairs with ratio ≥ 0.50 unioned into one cluster. This catches
near-duplicates/paralogues (106 pairs unioned; 3,022 clusters, largest
5, 2,939 singletons) but distant homologues below that similarity can
still straddle the split — a stated limitation. Whole clusters were
assigned to test until ~20% held out (seed 42):
**train n = 2,502, test n = 626** (mean solubility 48.2% vs 48.3%).
This split is frozen: every model below, including the v0.3 ridge
models and all improvement experiments, uses exactly the same
train/test partition so numbers stay comparable.

## Shipped models (v0.5)

All selection/tuning was by 5-fold GroupKFold (by similarity cluster)
CV on the **train split only**; the test split was evaluated once per
candidate for reporting, never for picking. Shipped artefacts
(`ecoli_construct/models/solubility_*.json`) are trained on the train
split, so the test metrics below describe exactly the shipped model.
Inference is pure stdlib (JSON artefacts; SVR support vectors stored
float16/base64); only computing the ESM embedding needs the optional
`[solubility]` extra (torch + fair-esm, ~30 MB weights on first use).
The training script verifies the exported artefacts reproduce the
scikit-learn predictions on the test set (max difference <0.1 points).

1. **`esm+phys` (default)** — blend with weights optimised on train
   out-of-fold predictions (nested-CV estimate of the blend step:
   CV MAE 17.63, vs 17.77 for the v0.4 ensemble):
   0.389 × RBF-kernel SVR (C=30, γ=0.0009, ε=5) on frozen ESM-2 8M
   final-layer mean-pooled embedding (320-d) + 138 sequence
   features, 0.368 × RBF-SVR (C=30, γ=0.001, ε=5) on layer-3
   mean-pooled embedding + 103 sequence features, and 0.243 ×
   histogram gradient boosting (absolute-error loss) on the 103
   sequence features, distilled from a ProtT5-XL teacher (below).
   Falls back to `baseline` when torch/fair-esm
   is not installed. Artefact ~5.2 MB across three component
   files (`solubility_esm+phys_part1..3.json` + manifest).
2. **`baseline`** — 0.5 × RBF-SVR (C=20, γ=0.006, ε=5) + 0.5 ×
   gradient boosting (same distillation), on 138 sequence
   features only. Dependency-free; runs anywhere. Artefact
   ~1.3 MB.
3. **`esm`** — ridge (α=100) on the final-layer ESM-2 8M embedding
   alone (unchanged since v0.3).

The 138 sequence features are the 103 from v0.4 ("phys2":
amino-acid composition + physicochemical summaries + grouped
dipeptides + hydropathy/charge patterning) plus 35 structure/
disorder features added in v0.5, all stdlib-computable: charge
fraction/patterning (FCR, NCPR, Das–Pappu κ proxy), TOP-IDP
disorder propensity summaries, Eisenberg hydrophobicity and
Chou–Fasman α/β propensity summaries, Boman index, hydrophobic
moment, transmembrane-helix and coiled-coil proxies, low-complexity
window entropy, aliphatic index, cysteine spacing and termini/
aromatic/proline patterning.

## Held-out results (test n = 626)

| Model | CV MAE | CV R² | Test R² | Test MAE | Test Spearman |
|---|---|---|---|---|---|
| Mean predictor | — | — | 0.000 | 27.3 | — |
| v0.3 ridge, physicochemical (old baseline) | 19.77 | 0.440 | 0.360 | 19.8 | 0.602 |
| v0.3 ridge, ESM-2 8M + physicochemical (old default) | 19.34 | 0.437 | 0.395 | 19.0 | 0.635 |
| Ridge, ESM-2 8M alone (`esm`, shipped) | 19.89 | 0.409 | 0.365 | 19.6 | 0.607 |
| v0.4 ensemble, sequence features (old baseline) | 18.25 | 0.493 | 0.417 | 18.6 | 0.637 |
| v0.4 ensemble, ESM-2 8M + sequence (old default) | 17.77 | 0.512 | 0.434 | 18.1 | 0.654 |
| v0.5 blend pre-distillation, sequence features | 18.21 | 0.493 | 0.430 | 18.3 | 0.645 |
| v0.5 blend pre-distillation, ESM-2 8M + sequence | 17.63 | 0.518 | 0.444 | 17.9 | 0.664 |
| **v0.5 distilled, sequence features (`baseline`, shipped)** | **18.11** | **0.500** | **0.434** | **18.3** | **0.649** |
| **v0.5 distilled, ESM-2 8M + sequence (`esm+phys`, default)** | **17.63** | **0.520** | **0.449** | **17.9** | **0.667** |
| ProtT5-XL teacher alone (not shipped; needs ~3B model) | 17.22 | 0.543 | 0.452 | 17.9 | 0.669 |
| Teacher + student blend (not shipped) | 17.05 | 0.551 | 0.465 | 17.6 | 0.676 |

(CV for the default blend weights is the nested estimate of the
blend step, 17.63; recomputing on out-of-fold predictions gives
the same 17.63 after distillation, 17.61 before.)

So held-out R² has gone 0.395 (v0.3 ridge) → 0.434 (v0.4) →
**0.449** (v0.5, distilled) for the default, and 0.360 → 0.417 →
**0.434** for the dependency-free baseline. Typical error is still ~18
percentage points: useful for ranking/triage, not precise
quantitation. Round-2 gains are much smaller than round-1 gains
(CV MAE 17.77 → 17.63), which suggests we are approaching this
dataset's ceiling (assay noise + cell-free labels).

Calibration of the default model on the test set (predicted bin →
mean observed): 0–20% → 19.3% (n=69), 20–40% → 31.4% (n=200),
40–60% → 51.2% (n=182), 60–80% → 72.2% (n=121), 80–100% → 84.3%
(n=54). Mid-range is well calibrated; extremes regress to the mean,
as expected.

Scatter plot: `results/solubility_scatter.svg`; per-protein test
predictions: `results/solubility_test_predictions.csv`; full
candidate tables: `results/solubility_experiments.json` (round 1)
and `results/solubility_experiments_r2.json` (round 2, 168
candidates including teacher/distillation).

## Round-1 improvement experiments (v0.4): what was tried

`scripts/experiment_solubility.py` evaluates every candidate the
same way (GroupKFold CV on train for selection; test once for
reporting). Summary of the main families (CV MAE / test R²):

- **Richer features help a little on their own:** ridge on phys2
  (103 features) CV 19.66 / test 0.366 vs ridge on the original 31
  features CV 19.77 / 0.360. Full 400-dipeptide composition hurt
  (CV ≥20.03) and was dropped.
- **Non-linear heads help a lot:** gradient boosting on phys2
  CV 18.67–18.91 but test only 0.37–0.39 (absolute-error loss
  CV 18.52, test 0.372) — good CV, weaker test, so it is used as an
  ensemble component, not alone. Random forest / ExtraTrees on phys2
  CV ~19.5, test ~0.39. Classic gradient boosting CV 18.76,
  test 0.382.
- **RBF-kernel SVR was the strongest single model:** phys2 alone
  CV 18.58 / test 0.425; ESM-2 8M + phys2 CV 18.06 / test 0.428.
  Kernel ridge RBF was similar but weaker (CV 18.99 / test 0.412 on
  ESM+phys; poor on phys2 alone). SVR hyperparameters were tuned
  modestly by CV (C, γ, ε around the shipped values; CV MAE varied
  18.05–18.11, so the choice is not knife-edge).
- **MLP heads failed:** CV 19.08–20.50 and test R² 0.03–0.11 —
  unstable at this dataset size; dropped.
- **Target handling did not help:** training on unclipped labels
  (>100% values kept) and Huber robust loss were all CV-neutral or
  worse than clipped labels; shipped models train on clipped labels
  and clip predictions to [0, 100].
- **Ensembles gave the final gain:** averaging the SVR (ESM+phys2)
  with gradient boosting (phys2) at 0.6/0.4 weights was the best CV
  result overall (17.77). Equal-weight and 3-component variants were
  within 0.03–0.25 CV MAE; the shipped 2-component weighted ensemble
  was picked by CV, not test. (One 3-component variant scored higher
  on test, 0.442, but worse on CV — not shipped, to avoid
  test-set selection.)
- **Larger ESM-2 (35M):** embeddings computed for all 3,128 proteins
  (128 MB weight download vs 29 MB for 8M; hours of shared-CPU time
  vs ~22 min). SVR on 35M+phys2: CV 18.01 / test 0.413; the same
  0.6/0.4 ensemble with gradient boosting: CV 17.72 / test 0.429.
  That is a negligible CV gain over the 8M ensemble (17.77) with no
  test gain and a 4.4× larger download, so the shipped default stays
  on ESM-2 8M for practicality. **150M was not run:** at the measured
  35M throughput it would take many hours on this CPU and ship
  ~600 MB of weights, for an expected gain in the same negligible
  range.
- **External solubility datasets** (e.g. Protein-Sol / SoluProt
  training sets) were not used: their label definitions differ from
  eSOL (different hosts/assays), and mixing them risked muddying the
  comparison. Lowest priority, skipped deliberately.
- Tree models on raw embedding features (351–423 dims) were trimmed
  for CPU time in this environment; gradient boosting is covered on
  sequence features and combined with the SVR in the ensemble.

(Round-1 caveat on selection/winner's curse: see round-2 section
below — it applies to both rounds.)

## Round-2 improvement experiments (v0.5)

`scripts/experiment_solubility_r2.py` (stages: stack, features,
bagging, pooling, stack2, finetune, teacher, distill, distill2,
distill3), same frozen split and
CV-only selection. Summary (CV MAE / test R²; v0.4 default
reference CV 17.77, baseline 18.25):

- **Stacking/blending:** ridge meta-learners and optimised
  non-negative blend weights over diverse components, with the
  meta step itself nested-cross-validated so CV is not flattered.
  Best shippable blend CV 17.63 (shipped, above). A 6-component
  stack including an ESM-2 35M SVR and ExtraTrees reached CV
  17.64 but needs two ESM downloads and a large tree artefact —
  not shipped. Dual-embedding (8M+35M) blend CV 17.68; 35M-only
  stack CV 17.72 — embedding size is not the bottleneck, so
  **ESM-2 150M was skipped again** (~600 MB weights, many CPU
  hours, expected gain negligible). A much larger alternative
  LM *was* then tried as a distillation teacher — see below.
- **Structure/disorder features** (35, stdlib): SVR on
  ESM+138 features CV 17.99 (vs 18.06 for 103 features);
  baseline ensemble CV 18.21 (vs 18.25). Small, real, shipped.
- **Bagging:** cluster-bootstrap bagged gradient boosting
  (10 bags, 5 configs) CV 18.61/18.59 — worse than the single
  model (18.52); ensembles with it also worse on CV. Not shipped.
  PCA(32/64) of embedding+features into gradient boosting was
  poor (CV 19.18/19.25).
- **Pooling variants:** per-residue ESM-2 8M embeddings pooled
  mean/max/std/norm-attention at layers 3–6, thirds, and
  layer-mean (17 min CPU to compute; layer-6 mean verified
  against the cached embedding). Best single SVR was layer-3
  mean (CV 17.96, vs 18.06 final layer); max/std pooling and
  concatenations were worse. The layer-3 component is in the
  shipped blend; nothing else from pooling shipped.
- **Fine-tuning probe:** last 2 ESM-2 8M layers + linear head,
  one GroupKFold fold only (full 5-fold estimated ~3 h CPU at
  ~13 min/epoch). After 2 epochs validation Spearman was 0.63
  (ranking signal learned) but MAE 28.1 — badly miscalibrated,
  far from the frozen ensemble's fold MAE of 19.3. The head was
  undertrained at this learning-rate/epoch budget; this is not
  evidence fine-tuning cannot work with a better head init, more
  epochs or a GPU, but it is not competitive here and was not
  shipped. No test data was used for the probe.
- **External solubility data:** not used. Protein-Sol is trained
  on the same eSOL data (no new labels); SoluProt/TargetTrack
  labels are binary, computationally inferred soluble-expression
  calls from a different assay/host context, and clean
  deduplication against the frozen test set by sequence identity
  was not feasible with available tooling — mixing them risked
  label-definition contamination for a likely small gain.

- **Distillation from a much larger teacher (ProtT5-XL, ~3B
  parameters, ~375× the ESM-2 8M student).** Teacher embeddings
  are UniProt's precomputed ProtT5-XL-U50 per-protein embeddings
  (CC BY 4.0): the *E. coli* reference-proteome file
  (UP000000625_83333, 4,403 proteins, 1024-d, 10.6 MB) covers
  all 3,128 eSOL proteins, so no local teacher inference was
  needed. (Computing ESM-2 650M/3B embeddings locally was
  rejected: the 8M student took ~8 min for 1,262 pool proteins,
  so a 650M model would take many CPU hours for the pool alone;
  ESM Atlas embeddings cover metagenomic MGYP proteins, not this
  proteome.) The teacher itself — RBF-SVR (C=30, γ=0.0005) on
  ProtT5 embedding + 138 sequence features — is genuinely
  better than the student: **CV MAE 17.22** (folds 18.77, 18.20,
  14.85, 17.22, 17.08) vs 17.63, test R² 0.452; teacher+student
  blend CV 17.05 / test R² 0.465. It is not shipped because
  inference on a new sequence would need the ~3B-parameter
  ProtT5 model. Distillation into the shipped-size student was
  tried three ways, all with the teacher refit inside each CV
  fold (no fold leakage) and pools excluding anything clustering
  with the frozen test set under the split's similarity rule:
  1. *Pseudo-labels, E. coli proteome pool* (1,262 unlabelled
     proteins; 13 excluded as test-clustering): student
     components trained on true labels + pseudo-labels at
     weights 0.25–2.0. All worse than undistilled (best default
     blend CV 17.71 at w=0.25 vs 17.63). Pool too small.
  2. *Embedding regression*: ridge from student features to the
     top-16/32/64 PCA components of the teacher embedding
     (fit on train+pool), predicted components appended to the
     SVR. Component CV improved slightly (17.99 → 17.91) but
     the blend did not (17.65–17.66 vs 17.63), with either pool.
  3. *Pseudo-labels, big bacterial pool* (20,000 reviewed
     bacterial Swiss-Prot proteins sampled from 321,101;
     sequences + UniProt ProtT5 embeddings, 1.39 GB download;
     587 candidates excluded as test-clustering): distilling
     only the gradient-boosting components at pseudo-label
     weight 0.1 **helped the baseline** (CV 18.21 → 18.11,
     folds 19.37/18.49/16.23/18.15/18.29; test R² 0.430 →
     0.434) and left default CV unchanged (17.63, CV R²
     0.518 → 0.520; test R² 0.444 → 0.449). Higher weights
     (0.25/0.5) and distilling the SVR components were worse
     or impractical (an SVR trained on 22.5k rows has ~15k
     support vectors — a multi-MB artefact and slow stdlib
     inference). The distilled gradient-boosting components
     are what ship; artefact sizes and inference are unchanged,
     and no teacher is needed at inference. Most of the
     teacher's advantage (CV 17.22) does **not** transfer
     through these routes — the student feature space appears
     to be the bottleneck, not label quantity.

Caveat on selection: many candidates were compared on the same CV
folds across both rounds, so winning CV estimates are mildly
optimistic (winner's curse). The frozen test set — never used for
selection — is the honest headline number.

## Example predictions (examples only, not validation)

| Protein | Baseline | ESM | ESM+phys (default) | Band (default) |
|---|---|---|---|---|
| GFP, *Aequorea victoria* P42212 (238 aa) | 64.6% | 59.7% | 67.0% | moderate risk |
| Lysozyme C, *Gallus gallus* P00698 mature (129 aa) | 54.4% | 23.3% | 49.5% | moderate risk |

GFP is a jellyfish protein and lysozyme a secreted, disulfide-rich
chicken protein — both outside the training distribution (*E. coli*
cytosolic proteins in a cell-free system), so treat these as
illustrations of the interface, not evidence about those proteins.
Note the sequence-feature models score lysozyme much higher than the
ESM-only model does; that disagreement itself flags an
out-of-distribution input.

## Reference-protein comparison (v0.6)

Users can supply protein(s) they have already tested, with measured
soluble %, via `--reference`/`--reference-solubility` or
`--references-csv`. Target and references are predicted with the
same model; output includes each reference's predicted vs measured
(model error), the predicted target-minus-reference difference, a
3-mer-cosine similarity to the target (rough relatedness, not
identity; unrelated *E. coli* proteins score ~0.1-0.2), warnings for
very dissimilar (similarity <0.10) or extreme (<=5% or >=95%)
references, and a reference-adjusted estimate. With several
references the median offset is used (robust to one outlier; no
slope is fitted, which would overfit 2-3 points). Only a shrunk
fraction of the offset is applied:
`lambda = min(0.3, n_refs/(n_refs+6))`; the full-offset estimate
`measured_ref + pred_target - pred_ref` is also reported.

Honest validation (`scripts/simulate_reference.py`,
`results/reference_simulation.json`): shrinkage was examined on
train out-of-fold simulation (OOF predictions, so reference errors
are not in-sample), frozen test reported once at the shipped
lambda, references drawn from train (same-cluster excluded for
nearest-reference train targets). Within eSOL — the same assay the
model was trained on — adjustment does **not** improve accuracy:
default test MAE 17.88 raw vs 18.04 (1 random reference), 18.20
(3 random), 18.17 (5 random), 17.91 (1 nearest), 17.87 (3 nearest),
17.81 (5 nearest); R² 0.449 raw vs 0.431-0.451 adjusted. Baseline
is similar (18.31 raw; 18.20-18.69 adjusted). The train-OOF lambda
scan favours lambda near 0 for random references and ~0.05-0.1 for
nearest references. Conclusion: within one assay the reference
offset is mostly per-protein noise. The feature's intended benefit
is calibration to a user's own lab conditions (strain, temperature,
assay), which differ from eSOL; **that cannot be validated with
public data and no improvement is claimed**. A synthetic lab-shift
illustration (user assay reads a constant +20/-15 points vs eSOL
for references and target alike) is in the results file — under
that assumption adjustment recovers part of the shift (e.g. +20:
raw MAE 22.97, 3-reference adjusted 19.90) — but it is an
illustration of the mechanism, not evidence. The lambda cap of 0.3
is the conservative compromise between the within-assay optimum
(~0) and the lab-shift scenario (larger).

## Uncertainty, nearest, mutation scan, variants (v0.7)

**Uncertainty.** Conformal-style 80% intervals: half-width = 80%
conformal quantile of |residual| on train out-of-fold predictions,
by predicted-value band (0-20/20-40/40-60/60-80/80-100).
Half-widths (points): default [14.2, 23.8, 35.6, 30.8, 16.5],
baseline [14.2, 24.1, 36.4, 30.4, 17.7], ESM-only
[21.8, 26.5, 36.7, 34.3, 19.5]. Frozen-test coverage (measured
once): default 0.791, baseline 0.799, ESM-only 0.818 vs 0.80
target; mean interval width ~54 points. Calibration used train CV
only (`scripts/build_uncertainty_nearest.py`,
`results/uncertainty_calibration.json`); intervals ship in
`models/uncertainty.json` and appear in text/JSON/risk-panel
output. Coverage is marginal (averaged over proteins like the
test set), not a per-protein guarantee, and says nothing about
out-of-distribution inputs.

**Nearest known proteins.** 3-mer cosine similarity against the
2,502 eSOL train proteins (packed index ~1 MB,
`models/nearest_index.json`; labels CC BY-SA 2.1 JP, sequences
UniProtKB CC BY 4.0). Similarity is rough relatedness, not
identity (unrelated *E. coli* proteins ~0.1-0.2; a train protein
finds itself at 1.0). Neighbours are context, not the prediction;
warning when best similarity <0.20. First query builds k-mer
counts in memory (~2 s), then fast.

**Mutation scan.** All single substitutions screened with the
baseline gradient-boosting component (the full SVR blend per
mutant would be ~10x slower), top/worst re-scored with the full
baseline; optional multiprocessing (default 4 workers) and
position restriction. GFP 238 aa: 4,522 substitutions in ~40 s;
top F223E +7.9 points (hydrophobic-to-Glu pattern throughout the
top 10 — directionally plausible, but barrel-internal positions
would likely harm fluorescence, which the model cannot see).
Lysozyme top W62K/W63K +~4, worst K96/K97 hydrophobic -7 to -8.
Deltas are model estimates, typically far inside the 80%
interval; no function/conservation modelling, no wet-lab
validation. A shortlist generator, not a design guarantee.

**Variant comparison.** User variants (FASTA), built-in
no-tag/N-His6/C-His6, and user-specified truncations ranked by
point prediction with intervals and delta vs first variant. No
fusion-tag sequences are bundled (supply your own verified
sequence via `--variants`). Intervals usually overlap; small
deltas are weak evidence.

## Limitations

- Trained on *E. coli* proteins in a **chaperone-free cell-free**
  system. Living-cell recombinant expression (host strain, induction
  strength/temperature, tag/fusion, codon usage, toxicity) can differ
  substantially. Not a guarantee for any construct.
- **No wet-lab validation** of this predictor.
- Membrane, secreted/disulfide-rich, very large (>~1000 aa) or very
  short proteins are out of scope; scores may be meaningless there.
- Single assay, single condition, no replicates in the label; label
  noise (values >100%) caps achievable R². Published eSOL
  predictors cluster around Spearman 0.6–0.7; this model's 0.667 is
  in that range, and much higher numbers in the literature usually
  come from random splits with near-duplicate leakage.
- Cluster split is an approximation (see above); ESM-2 was pretrained
  on UniRef50, which includes *E. coli* sequences — standard for
  frozen-embedding baselines, but the embedding is not "blind" to
  this proteome.
- The baseline artefact is ~1.3 MB and the default ~5.2 MB of JSON
  (two SVR components' support vectors); inference is stdlib but
  each SVR component is O(n_support × n_features) per query
  (~1 s worst case in CPython for the default blend).
  The ESM model additionally needs torch + fair-esm and a ~30 MB
  weight download.

## Retraining

```bash
python3 -m venv .venv-ml
.venv-ml/bin/pip install numpy scipy scikit-learn matplotlib
TMPDIR=$PWD/.tmp .venv-ml/bin/pip install torch \
    --index-url https://download.pytorch.org/whl/cpu
.venv-ml/bin/pip install fair-esm
.venv-ml/bin/python scripts/prepare_data.py --download
.venv-ml/bin/python scripts/experiment_solubility.py   # round-1 candidates
.venv-ml/bin/python scripts/experiment_solubility_r2.py --stage pooling  # layer-3 cache
.venv-ml/bin/python scripts/experiment_solubility_r2.py --stage stack2   # round-2 blends
# Distillation caches (teacher embeddings + 20k bacterial pool):
# download UniProt ProtT5 per-protein embeddings for UP000000625_83333
# and uniprot_sprot into data/cache/, plus reviewed bacterial Swiss-Prot
# FASTA (taxonomy_id:2) as data/cache/sprot_bacteria.fasta, then:
.venv-ml/bin/pip install h5py
.venv-ml/bin/python scripts/experiment_solubility_r2.py --stage distill3
.venv-ml/bin/python scripts/train_solubility.py        # shipped models
```

Downloads, processed data and cached embeddings live in `data/`
(gitignored, regenerable; 8M embeddings cache ~4 MB, ESM weights
~29 MB in the torch cache, venv ~1.4 GB — none of these are in the
repo). On this machine (shared vCPU) embedding all 3,128 proteins
with ESM-2 8M took about 22 minutes on CPU; reruns reuse the cache.
