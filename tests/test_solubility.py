"""Solubility tests: no torch/ESM download needed (stub embeddings)."""
import unittest
from pathlib import Path

from ecoli_construct.solubility import (
    EXTENDED_FEATURE_NAMES, FEATURE_NAMES, STRUCTURE_FEATURE_NAMES,
    _artefact_predict, compare_to_references, extended_sequence_features,
    kmer_similarity, parse_reference_fasta, parse_references_csv,
    compare_variants, mutation_scan, nearest_known_proteins,
    physicochemical_features, predict_solubility, reference_shrinkage,
    uncertainty_interval,
    risk_band, structure_sequence_features,
)

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
GFP = "".join(
    ln.strip() for ln in (EXAMPLES / "gfp_P42212.fasta").read_text()
    .splitlines() if not ln.startswith(">"))
LYSOZYME = "".join(
    ln.strip()
    for ln in (EXAMPLES / "lysozyme_P00698_mature.fasta").read_text()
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

    def test_kmer_similarity(self):
        self.assertAlmostEqual(kmer_similarity(GFP, GFP), 1.0)
        self.assertLess(kmer_similarity(GFP, LYSOZYME), 0.10)

    def test_reference_shrinkage(self):
        self.assertAlmostEqual(reference_shrinkage(1), 1 / 7)
        self.assertEqual(reference_shrinkage(100), 0.3)
        with self.assertRaises(ValueError):
            reference_shrinkage(0)

    def test_single_reference_baseline_no_torch(self):
        r = compare_to_references(
            GFP, [{"name": "lysozyme", "sequence": LYSOZYME,
                   "measured_soluble_percent": 80.0}],
            model="baseline")
        self.assertEqual(r["model_used"], "baseline")
        ref = r["references"][0]
        # Full-offset estimate is measured + predicted difference.
        self.assertAlmostEqual(
            ref["full_offset_estimate_percent"],
            max(0.0, min(100.0, 80.0 + ref[
                "predicted_difference_target_minus_reference_points"])),
            places=1)
        # Adjusted estimate is between raw and full-offset.
        lo = min(r["target_predicted_soluble_percent"],
                 r["full_offset_estimate_percent"])
        hi = max(r["target_predicted_soluble_percent"],
                 r["full_offset_estimate_percent"])
        self.assertGreaterEqual(r["reference_adjusted_percent"], lo)
        self.assertLessEqual(r["reference_adjusted_percent"], hi)
        self.assertIn("soluble than your tested", r["verdict"])

    def test_dissimilar_and_extreme_reference_warns(self):
        r = compare_to_references(
            GFP, [{"name": "lysozyme", "sequence": LYSOZYME,
                   "measured_soluble_percent": 99.0}],
            model="baseline")
        self.assertTrue(any("dissimilar" in w for w in r["warnings"]))
        self.assertTrue(any("floor/ceiling" in w
                            for w in r["warnings"]))

    def test_multiple_references_median_offset(self):
        refs = [{"name": "a", "sequence": LYSOZYME,
                 "measured_soluble_percent": 80.0},
                {"name": "b", "sequence": GFP,
                 "measured_soluble_percent": 60.0},
                {"name": "c", "sequence": LYSOZYME,
                 "measured_soluble_percent": 20.0}]
        r = compare_to_references(GFP, refs, model="baseline")
        self.assertEqual(len(r["references"]), 3)
        self.assertEqual(r["shrinkage_lambda"], 0.3)
        offsets = sorted(x["model_error_points"]
                         for x in r["references"])
        self.assertAlmostEqual(r["median_reference_offset_points"],
                               offsets[1])

    def test_reference_measured_out_of_range(self):
        with self.assertRaises(ValueError):
            compare_to_references(
                GFP, [{"name": "x", "sequence": LYSOZYME,
                       "measured_soluble_percent": 140.0}],
                model="baseline")

    def test_parse_reference_fasta_multi(self):
        text = (EXAMPLES / "gfp_P42212.fasta").read_text() + \
            (EXAMPLES / "lysozyme_P00698_mature.fasta").read_text()
        records = parse_reference_fasta(text)
        self.assertEqual([n for n, _ in records], ["P42212", "P00698"])
        self.assertEqual(records[0][1], GFP)

    def test_parse_references_csv(self):
        text = ("name,sequence,solubility_percent\n"
                f"lys,{LYSOZYME},80\n")
        refs = parse_references_csv(text)
        self.assertEqual(refs[0]["name"], "lys")
        self.assertEqual(refs[0]["measured_soluble_percent"], 80.0)
        with self.assertRaises(ValueError):
            parse_references_csv("name,sequence\nx,ACDE\n")

    def test_cli_reference_json(self):
        import contextlib
        import io
        import json as json_mod
        from ecoli_construct.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(["--fasta", str(EXAMPLES / "gfp_P42212.fasta"),
                         "--solubility-model", "baseline",
                         "--reference",
                         str(EXAMPLES / "lysozyme_P00698_mature.fasta"),
                         "--reference-solubility", "80", "--json"])
        self.assertEqual(code, 0)
        report = json_mod.loads(buf.getvalue())
        rc = report["reference_comparison"]
        self.assertEqual(rc["references"][0]["measured_soluble_percent"],
                         80.0)
        self.assertIn("reference_adjusted_percent", rc)
        self.assertIn("verdict", rc)

    def test_uncertainty_interval(self):
        r = predict_solubility(GFP, model="baseline")
        lo, hi = r["interval_80_percent"]
        self.assertLessEqual(lo, r["predicted_soluble_percent"])
        self.assertGreaterEqual(hi, r["predicted_soluble_percent"])
        self.assertGreater(r["interval_half_width_points"], 0)
        iv = uncertainty_interval(50.0, "baseline")
        self.assertEqual(iv["level"], 0.8)
        self.assertGreater(iv["test_coverage"], 0.7)
        self.assertLess(iv["test_coverage"], 0.9)

    def test_nearest_known_proteins(self):
        r = nearest_known_proteins(GFP, n=3)
        self.assertEqual(len(r["neighbours"]), 3)
        sims = [x["kmer3_similarity"] for x in r["neighbours"]]
        self.assertEqual(sims, sorted(sims, reverse=True))
        for nb in r["neighbours"]:
            self.assertIn("gene", nb)
            self.assertGreaterEqual(nb["measured_soluble_percent"], 0)
            self.assertLessEqual(nb["measured_soluble_percent"], 100)
        # GFP is not an E. coli protein: weak-similarity warning.
        self.assertTrue(r["warnings"])

    def test_nearest_self_match(self):
        # A training protein should find itself at similarity 1.
        from ecoli_construct.solubility import _nearest_index
        entry = _nearest_index()[0]
        r = nearest_known_proteins(entry["sequence"], n=1)
        self.assertAlmostEqual(r["neighbours"][0]["kmer3_similarity"],
                               1.0, places=3)
        self.assertEqual(r["neighbours"][0]["gene"], entry["gene"])

    def test_mutation_scan_small(self):
        r = mutation_scan(LYSOZYME, top=3, positions=[62, 63],
                          workers=1)
        self.assertEqual(r["substitutions_scored"], 38)
        self.assertEqual(len(r["top_improvements"]), 3)
        self.assertEqual(len(r["worst"]), 3)
        for m in r["top_improvements"] + r["worst"]:
            self.assertIn(m["position"], (62, 63))
            self.assertNotEqual(m["from"], m["to"])
        self.assertTrue(r["caveats"])

    def test_mutation_scan_bad_position(self):
        with self.assertRaises(ValueError):
            mutation_scan(LYSOZYME, positions=[9999], workers=1)

    def test_compare_variants(self):
        r = compare_variants(
            [{"name": "wt", "sequence": GFP},
             {"name": "C-His6", "sequence": GFP + "GGSHHHHHH"},
             {"name": "core", "sequence": GFP[9:200]}],
            model="baseline")
        ranked = r["variants_ranked"]
        self.assertEqual([v["rank"] for v in ranked], [1, 2, 3])
        scores = [v["predicted_soluble_percent"] for v in ranked]
        self.assertEqual(scores, sorted(scores, reverse=True))
        wt = [v for v in ranked if v["name"] == "wt"][0]
        self.assertEqual(wt["delta_vs_first_points"], 0.0)
        self.assertTrue(all(v["interval_80_percent"]
                            for v in ranked))

    def test_compare_variants_needs_two(self):
        with self.assertRaises(ValueError):
            compare_variants([{"name": "wt", "sequence": GFP}],
                             model="baseline")

    def test_cli_nearest_variants_json(self):
        import contextlib
        import io
        import json as json_mod
        from ecoli_construct.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(["--fasta", str(EXAMPLES / "gfp_P42212.fasta"),
                         "--solubility-model", "baseline",
                         "--nearest", "2", "--variant-tags",
                         "--json"])
        self.assertEqual(code, 0)
        report = json_mod.loads(buf.getvalue())
        self.assertEqual(
            len(report["nearest_known_proteins"]["neighbours"]), 2)
        self.assertEqual(
            len(report["variant_comparison"]["variants_ranked"]), 3)
        self.assertIn("interval_80_percent", report["solubility"])


if __name__ == "__main__":
    unittest.main()
