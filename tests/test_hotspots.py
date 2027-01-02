"""Aggregation hotspot heuristic tests (v1.0)."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from ecoli_construct.cli import main
from ecoli_construct.core import parse_fasta
from ecoli_construct.hotspots import (aggregation_hotspots,
                                      format_hotspot_track,
                                      hotspot_positions, hotspots_svg)
from ecoli_construct.risk import expression_risk_panel
from ecoli_construct.solubility import mutation_scan

EXAMPLES = Path(__file__).parent.parent / "examples"
GFP = parse_fasta((EXAMPLES / "gfp_P42212.fasta").read_text())[1]
LYSOZYME = parse_fasta(
    (EXAMPLES / "lysozyme_P00698_mature.fasta").read_text())[1]


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), \
            contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class TestHotspots(unittest.TestCase):
    def test_hydrophobic_stretch_scores_high_charged_low(self):
        hot = aggregation_hotspots("EEEEEEE" + "ILVILVI" + "EEEEEEE")
        self.assertGreater(hot["peak_score"], 3.0)
        self.assertTrue(hot["regions"])
        top = hot["regions"][0]
        self.assertLessEqual(top["start"], 8)
        self.assertGreaterEqual(top["end"], 14)
        charged = aggregation_hotspots("E" * 30)
        self.assertEqual(charged["regions"], [])
        self.assertLess(charged["peak_score"], 0)

    def test_gfp_lysozyme_sanity(self):
        gfp = aggregation_hotspots(GFP)
        lys = aggregation_hotspots(LYSOZYME)
        # GFP beta-barrel hydrophobic stretches score as regions;
        # lysozyme has fewer/weaker ones. Structure-blind caveat
        # is part of the output.
        self.assertEqual(gfp["peak_score"], 3.3)
        self.assertEqual(gfp["regions"][0]["start"], 6)
        self.assertEqual(lys["n_regions_total"], 1)
        self.assertEqual(lys["regions"][0]["sequence"], "IPCSALL")
        self.assertTrue(any("Not TANGO" in c
                            for c in gfp["caveats"]))
        self.assertEqual(len(gfp["track"]), len(GFP))

    def test_regions_do_not_overlap(self):
        for seq in (GFP, LYSOZYME):
            regions = sorted(aggregation_hotspots(seq)["regions"],
                             key=lambda r: r["start"])
            for a, b in zip(regions, regions[1:]):
                self.assertLess(a["end"], b["start"])

    def test_short_protein_and_bad_window_rejected(self):
        with self.assertRaises(ValueError):
            aggregation_hotspots("MKTAY")
        with self.assertRaises(ValueError):
            aggregation_hotspots(GFP, window=2)

    def test_text_track_and_svg(self):
        report = aggregation_hotspots(LYSOZYME)
        track = format_hotspot_track(LYSOZYME, report)
        self.assertIn("^^^^^^^", track)
        self.assertEqual(hotspot_positions(report),
                         set(range(78, 85)))
        svg = hotspots_svg(LYSOZYME, report)
        self.assertIn("<svg", svg)
        self.assertIn("polyline", svg)
        self.assertIn("threshold 1.5", svg)

    def test_risk_panel_includes_hotspot_flag(self):
        panel = expression_risk_panel(GFP)
        by_name = {f["check"]: f for f in panel["flags"]}
        flag = by_name["aggregation hotspot heuristic "
                       "(KD + beta propensity window)"]
        self.assertEqual(flag["level"], "red")  # GFP peak 3.3
        self.assertIn("6-18", flag["measured"])

    def test_mutation_scan_flags_hotspot_positions(self):
        scan = mutation_scan(LYSOZYME, top=5, positions=[78, 10],
                             workers=1)
        entries = scan["top_improvements"] + scan["worst"]
        self.assertTrue(all("in_aggregation_hotspot" in m
                            for m in entries))
        at78 = [m for m in entries if m["position"] == 78]
        self.assertTrue(at78)
        self.assertTrue(all(m["in_aggregation_hotspot"]
                            for m in at78))


class TestHotspotsCli(unittest.TestCase):
    def test_cli_text_json_csv_svg(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = str(Path(tmp) / "hot.csv")
            svg_path = str(Path(tmp) / "hot.svg")
            code, out, _err = run([
                "--fasta", str(EXAMPLES / "gfp_P42212.fasta"),
                "--hotspots", "--hotspots-csv", csv_path,
                "--hotspots-svg", svg_path])
            self.assertEqual(code, 0)
            self.assertIn("Aggregation hotspots", out)
            self.assertIn("6-18 ELFTGVVPILVEL", out)
            self.assertTrue(Path(csv_path).exists())
            self.assertIn("<svg", Path(svg_path).read_text())
        code, out, _err = run([
            "--fasta", str(EXAMPLES / "lysozyme_P00698_mature.fasta"),
            "--hotspots", "--json"])
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(
            report["aggregation_hotspots"]["regions"][0]
            ["sequence"], "IPCSALL")


if __name__ == "__main__":
    unittest.main()
