"""Solubility tests: no torch/ESM download needed (stub embeddings)."""
import unittest
from pathlib import Path

from ecoli_construct.solubility import (
    EXTENDED_FEATURE_NAMES, FEATURE_NAMES, STRUCTURE_FEATURE_NAMES,
    _artefact_predict, extended_sequence_features,
    physicochemical_features, predict_solubility, risk_band,
    structure_sequence_features,
)

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
GFP = "".join(
    ln.strip() for ln in (EXAMPLES / "gfp_P42212.fasta").read_text()
    .splitlines() if not ln.startswith(">"))


class TestSolubility(unittest.TestCase):
    def test_features_shape_and_range(self):
        feats = physicochemical_features(GFP)
        self.assertEqual(len(feats), len(FEATURE_NAMES))
        aac = feats[:20]
        self.assertAlmostEqual(sum(aac), 1.0, places=6)

    def test_baseline_prediction_stdlib(self):
        r = predict_solubility(GFP, model="baseline")
        self.assertEqual(r["model_used"], "baseline")
        self.assertGreaterEqual(r["predicted_soluble_percent"], 0)
        self.assertLessEqual(r["predicted_soluble_percent"], 100)
        self.assertIn(r["risk_band"],
                      {"lower risk", "moderate risk", "high risk",
                       "very high risk"})
        self.assertTrue(r["caveats"])

    def test_esm_prediction_with_stub_embedding(self):
        # Stub: zero embedding -> prediction is a finite clipped score.
        r = predict_solubility(GFP, model="esm",
                               embedding_fn=lambda seq: [0.0] * 320)
        self.assertEqual(r["model_used"], "esm")
        self.assertGreaterEqual(r["predicted_soluble_percent"], 0)
        self.assertLessEqual(r["predicted_soluble_percent"], 100)

    def test_risk_bands(self):
        self.assertEqual(risk_band(90)[0], "lower risk")
        self.assertEqual(risk_band(50)[0], "moderate risk")
        self.assertEqual(risk_band(25)[0], "high risk")
        self.assertEqual(risk_band(5)[0], "very high risk")

    def test_short_sequence_warns(self):
        r = predict_solubility("MSKGEELFTG", model="baseline")
        self.assertTrue(any("short" in w for w in r["warnings"]))

    def test_extended_features_shape_and_finite(self):
        feats = extended_sequence_features(GFP)
        self.assertEqual(len(feats), len(EXTENDED_FEATURE_NAMES))
        self.assertTrue(all(f == f and abs(f) != float("inf")
                            for f in feats))
        # Grouped dipeptide fractions sum to 1.
        self.assertAlmostEqual(sum(feats[:36]), 1.0, places=6)
        short = extended_sequence_features("MSKGEELFTG")
        self.assertEqual(len(short), len(EXTENDED_FEATURE_NAMES))

    def test_svr_artefact_inference(self):
        # One support vector at the (standardised) origin.
        n = len(FEATURE_NAMES) + len(EXTENDED_FEATURE_NAMES)
        art = {"kind": "svr", "feature_set": "phys2", "gamma": 0.001,
               "feature_mean": [0.0] * n, "feature_scale": [1.0] * n,
               "support_vectors": [[0.0] * n], "dual_coef": [10.0],
               "intercept": 40.0, "model": "baseline"}
        score = _artefact_predict(art, GFP)
        self.assertGreater(score, 40.0)
        self.assertLessEqual(score, 50.0)

    def test_hgb_artefact_inference(self):
        art = {"kind": "hgb", "feature_set": "phys2",
               "baseline_prediction": 42.0,
               "trees": [[[0, 0.05, 1, 2, 0.0],
                          [-1, 0.0, 0, 0, -5.0],
                          [-1, 0.0, 0, 0, 5.0]]],
               "model": "baseline"}
        self.assertIn(_artefact_predict(art, GFP), (37.0, 47.0))

    def test_ensemble_artefact_inference(self):
        n = len(FEATURE_NAMES) + len(EXTENDED_FEATURE_NAMES)
        svr = {"kind": "svr", "feature_set": "phys2", "gamma": 0.001,
               "weight": 0.5, "feature_mean": [0.0] * n,
               "feature_scale": [1.0] * n,
               "support_vectors": [[0.0] * n], "dual_coef": [0.0],
               "intercept": 60.0, "model": "baseline"}
        hgb = {"kind": "hgb", "feature_set": "phys2", "weight": 0.5,
               "baseline_prediction": 40.0, "trees": [],
               "model": "baseline"}
        art = {"kind": "ensemble", "components": [svr, hgb],
               "model": "baseline"}
        self.assertAlmostEqual(_artefact_predict(art, GFP), 50.0)

    def test_structure_features_shape_and_finite(self):
        feats = structure_sequence_features(GFP)
        self.assertEqual(len(feats), len(STRUCTURE_FEATURE_NAMES))
        self.assertTrue(all(f == f and abs(f) != float("inf")
                            for f in feats))
        short = structure_sequence_features("MSKGEELFTG")
        self.assertEqual(len(short), len(STRUCTURE_FEATURE_NAMES))

    def test_esm_phys_prediction_with_layer_stub(self):
        # Default ensemble uses final-layer and layer-3 embeddings;
        # the stub must receive the layer argument.
        seen = []

        def stub(seq, layer=None):
            seen.append(layer)
            return [0.0] * 320

        r = predict_solubility(GFP, model="esm+phys", embedding_fn=stub)
        self.assertEqual(r["model_used"], "esm+phys")
        self.assertIn(3, seen)
        self.assertGreaterEqual(r["predicted_soluble_percent"], 0)
        self.assertLessEqual(r["predicted_soluble_percent"], 100)

    def test_esm_phys_prediction_with_stub_embedding(self):
        r = predict_solubility(GFP, model="esm+phys",
                               embedding_fn=lambda seq: [0.0] * 320)
        self.assertEqual(r["model_used"], "esm+phys")
        self.assertGreaterEqual(r["predicted_soluble_percent"], 0)
        self.assertLessEqual(r["predicted_soluble_percent"], 100)


if __name__ == "__main__":
    unittest.main()
