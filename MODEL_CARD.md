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

## Shipped models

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

1. **`esm+phys` (default)** — weighted ensemble: 0.6 × RBF-kernel SVR
   (C=30, γ=0.001, ε=5) on frozen ESM-2 8M mean-pooled embedding
   (320-d, layer 6; sequences >1022 aa truncated) + 103 sequence
   features, plus 0.4 × histogram gradient boosting (absolute-error
   loss) on the 103 sequence features. Falls back to `baseline` when
   torch/fair-esm is not installed.
2. **`baseline`** — 0.5 × RBF-SVR (C=20, γ=0.007, ε=5) + 0.5 × the
   same gradient boosting, on the 103 sequence features only.
   Dependency-free; runs anywhere.
3. **`esm`** — ridge (α=100) on the ESM-2 8M embedding alone.

The 103 sequence features ("phys2") are the original 31
(amino-acid composition + log length, MW, pI, GRAVY, charge/residue,
class fractions, |pI−7|) plus 72 extended features, all
stdlib-computable: grouped dipeptide composition (6 residue classes,
36 fractions), length transforms, composition entropy, β-prone /
disorder-promoting / order-promoting fractions, Uversky
charge–hydropathy margin, windowed hydropathy maxima and
above-threshold fractions (aggregation-prone stretch proxies),
longest hydrophobic run, windowed charge extremes,
hydropathy/charge autocorrelation at lags 1 and 4, N-/C-terminal
composition, low-complexity proxies (max dipeptide fraction,
homopolymer runs), tiny/small fractions and cysteine count.

## Held-out results (test n = 626)

| Model | CV MAE | CV R² | Test R² | Test MAE | Test Spearman |
|---|---|---|---|---|---|
| Mean predictor | — | — | 0.000 | 27.3 | — |
| v0.3 ridge, physicochemical (old baseline) | 19.77 | 0.440 | 0.360 | 19.8 | 0.602 |
| v0.3 ridge, ESM-2 8M + physicochemical (old default) | 19.34 | 0.437 | 0.395 | 19.0 | 0.635 |
| Ridge, ESM-2 8M alone (`esm`, shipped) | 19.89 | 0.409 | 0.365 | 19.6 | 0.607 |
| **Ensemble, sequence features (`baseline`, shipped)** | **18.25** | **0.493** | **0.417** | **18.6** | **0.637** |
| **Ensemble, ESM-2 8M + sequence (`esm+phys`, default)** | **17.77** | **0.512** | **0.434** | **18.1** | **0.654** |

So without any new wet-lab data, held-out R² improved from 0.395 to
**0.434** (default) and the dependency-free baseline from 0.360 to
**0.417** — the baseline now beats the old ESM default. Typical error
is still ~18 percentage points: useful for ranking/triage, not
precise quantitation.

Calibration of the default model on the test set (predicted bin →
mean observed): 0–20% → 19.3% (n=66), 20–40% → 32.6% (n=217),
40–60% → 51.9% (n=162), 60–80% → 70.0% (n=126), 80–100% → 84.3%
(n=55). Mid-range is well calibrated; extremes regress to the mean,
as expected.

Scatter plot: `results/solubility_scatter.svg`; per-protein test
predictions: `results/solubility_test_predictions.csv`; full
candidate table: `results/solubility_experiments.json`.

## Improvement experiments: what was tried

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

Caveat on selection: many candidates were compared on the same CV
folds, so the winning CV estimate is mildly optimistic (winner's
curse). The frozen test set — never used for selection — is the
honest headline number, and it confirms the improvement
(0.395 → 0.434).

## Example predictions (examples only, not validation)

| Protein | Baseline | ESM | ESM+phys (default) | Band (default) |
|---|---|---|---|---|
| GFP, *Aequorea victoria* P42212 (238 aa) | 67.3% | 59.7% | 63.6% | moderate risk |
| Lysozyme C, *Gallus gallus* P00698 mature (129 aa) | 52.4% | 23.3% | 45.0% | moderate risk |

GFP is a jellyfish protein and lysozyme a secreted, disulfide-rich
chicken protein — both outside the training distribution (*E. coli*
cytosolic proteins in a cell-free system), so treat these as
illustrations of the interface, not evidence about those proteins.
Note the sequence-feature models score lysozyme much higher than the
ESM-only model does; that disagreement itself flags an
out-of-distribution input.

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
  predictors cluster around Spearman 0.6–0.7; this model's 0.654 is
  in that range, and much higher numbers in the literature usually
  come from random splits with near-duplicate leakage.
- Cluster split is an approximation (see above); ESM-2 was pretrained
  on UniRef50, which includes *E. coli* sequences — standard for
  frozen-embedding baselines, but the embedding is not "blind" to
  this proteome.
- The baseline artefact is ~1.1 MB and the default ~2.8 MB of JSON
  (support vectors); inference is stdlib but the SVR component is
  O(n_support × n_features) per query (~1 s worst case in CPython).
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
.venv-ml/bin/python scripts/experiment_solubility.py   # candidate table
.venv-ml/bin/python scripts/train_solubility.py        # shipped models
```

Downloads, processed data and cached embeddings live in `data/`
(gitignored, regenerable; 8M embeddings cache ~4 MB, ESM weights
~29 MB in the torch cache, venv ~1.4 GB — none of these are in the
repo). On this machine (shared vCPU) embedding all 3,128 proteins
with ESM-2 8M took about 22 minutes on CPU; reruns reuse the cache.
