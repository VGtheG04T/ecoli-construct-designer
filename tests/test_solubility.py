"""Solubility tests: no torch/ESM download needed (stub embeddings)."""
import unittest
from pathlib import Path

from ecoli_construct.solubility import (
    FEATURE_NAMES, physicochemical_features, predict_solubility, risk_band,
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


if __name__ == "__main__":
    unittest.main()
