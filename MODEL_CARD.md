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

## Train/test split (similarity-aware)

MMseqs2/CD-HIT were not available, so clusters were built with a
documented approximation: candidate pairs with 3-mer-set Jaccard
≥ 0.12 and length ratio ≥ 0.5, compared by `difflib.SequenceMatcher`
ratio; pairs with ratio ≥ 0.50 unioned into one cluster. This catches
near-duplicates/paralogues (106 pairs unioned; 3,022 clusters, largest
5, 2,939 singletons) but distant homologues below that similarity can
still straddle the split — a stated limitation. Whole clusters were
assigned to test until ~20% held out (seed 42):
**train n = 2,502, test n = 626** (mean solubility 48.2% vs 48.3%).

## Models

1. **Mean predictor** (train mean for everything).
2. **Physicochemical ridge / random forest** — amino-acid composition
   (20) + log length, MW, pI, GRAVY, charge/residue at pH 7,
   charged/polar/hydrophobic/aromatic fractions, Pro+Gly fraction,
   |pI−7| (31 features, `ecoli_construct/solubility.py`).
3. **ESM-2 8M ridge** — frozen `esm2_t6_8M_UR50D` (Lin et al.,
   *Science* 2023), mean-pooled layer-6 embedding (320-d), ridge head.
   Sequences >1022 aa truncated for the embedding (17 training
   proteins; flagged at prediction time).
4. **ESM + physicochemical ridge.**

Ridge alphas chosen by 5-fold GroupKFold (by cluster) CV on the
**train split only**; random forest used fixed sensible parameters.
The test split was used once, for the metrics below. Shipped weights
(`ecoli_construct/models/solubility_*.json`, JSON) are the train-split
ridge models, so these metrics describe exactly the shipped model.
Default (`--solubility-model auto`) is whichever of baseline/ESM did
better on the held-out test; it falls back to the baseline when
torch/fair-esm is not installed.

## Held-out results (test n = 626)

| Model | R² | MAE (% points) | Spearman |
|---|---|---|---|
| Mean predictor | 0.000 | 27.3 | — |
| Ridge, physicochemical (baseline, shipped) | 0.360 | 19.8 | 0.602 |
| Random forest, physicochemical | 0.387 | 19.7 | 0.606 |
| Ridge, ESM-2 8M embedding (shipped) | 0.365 | 19.6 | 0.607 |
| **Ridge, ESM-2 8M + physicochemical (shipped, default)** | **0.395** | **19.0** | **0.635** |

Honest read: ESM-2 8M embeddings alone barely beat the
physicochemical baseline (R² 0.365 vs 0.360); combining both is
clearly better (0.395), and the random forest on physicochemical
features alone (0.387) beats ESM alone. The default model was chosen
by train CV MAE (ESM+phys 19.34 < baseline 19.77 < ESM 19.89), not by
test performance; the test set confirms the ordering. Typical error
is ~19 percentage points — useful for ranking/triage, not precise
quantitation.

Calibration of the default model on the test set (predicted bin →
mean observed): 0–20% → 21.8% (n=54), 20–40% → 31.3% (n=186),
40–60% → 48.9% (n=213), 60–80% → 71.3% (n=129), 80–100% → 82.1%
(n=44). Mid-range is well calibrated; extremes regress to the mean,
as expected.

Scatter plot: `results/solubility_scatter.png`; per-protein test
predictions: `results/solubility_test_predictions.csv`.

## Example predictions (examples only, not validation)

| Protein | Baseline | ESM | ESM+phys (default) | Band |
|---|---|---|---|---|
| GFP, *Aequorea victoria* P42212 (238 aa) | 64.9% | 59.7% | 65.1% | moderate risk |
| Lysozyme C, *Gallus gallus* P00698 mature (129 aa) | 37.4% | 23.3% | 34.0% | high risk |

GFP is a jellyfish protein and lysozyme a secreted, disulfide-rich
chicken protein — both outside the training distribution (*E. coli*
cytosolic proteins in a cell-free system), so treat these as
illustrations of the interface, not evidence about those proteins.

## Limitations

- Trained on *E. coli* proteins in a **chaperone-free cell-free**
  system. Living-cell recombinant expression (host strain, induction
  strength/temperature, tag/fusion, codon usage, toxicity) can differ
  substantially. Not a guarantee for any construct.
- **No wet-lab validation** of this predictor.
- Membrane, secreted/disulfide-rich, very large (>~1000 aa) or very
  short proteins are out of scope; scores may be meaningless there.
- Single assay, single condition, no replicates in the label; label
  noise (values >100%) caps achievable R².
- Cluster split is an approximation (see above); ESM-2 was pretrained
  on UniRef50, which includes *E. coli* sequences — standard for
  frozen-embedding baselines, but the embedding is not "blind" to
  this proteome.
- The physicochemical baseline is weaker but dependency-free; the ESM
  model needs torch + fair-esm and a ~30 MB weight download.

## Retraining

```bash
python3 -m venv .venv-ml
.venv-ml/bin/pip install numpy scipy scikit-learn matplotlib
TMPDIR=$PWD/.tmp .venv-ml/bin/pip install torch \
    --index-url https://download.pytorch.org/whl/cpu
.venv-ml/bin/pip install fair-esm
.venv-ml/bin/python scripts/prepare_data.py --download
.venv-ml/bin/python scripts/train_solubility.py
```

Downloads, processed data and cached embeddings live in `data/`
(gitignored, regenerable; embeddings cache ~4 MB, ESM weights ~29 MB
in the torch cache, venv ~1.4 GB — none of these are in the repo).
On this machine (4 shared vCPU) embedding all 3,128 proteins took
about 22 minutes on CPU here; reruns reuse the cache.
