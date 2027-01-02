"""Batch ranking tests (v0.9): ranking, error rows, duplicates,
reference adjustment, CLI text/JSON/CSV output."""
import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from ecoli_construct.cli import main
from ecoli_construct.core import parse_fasta
from ecoli_construct.solubility import batch_rank, parse_batch_fasta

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


def tmp_fasta(text):
    fh = tempfile.NamedTemporaryFile(
        "w", suffix=".fasta", delete=False)
    fh.write(text)
    fh.close()
    return fh.name


class TestParseBatchFasta(unittest.TestCase):
    def test_duplicate_names_made_unique(self):
        records = parse_batch_fasta(
            f">dup first\n{GFP}\n>dup second\n{LYSOZYME}\n>dup\n{GFP}\n")
        self.assertEqual([r["name"] for r in records],
                         ["dup", "dup#2", "dup#3"])
        self.assertEqual([r["original_name"] for r in records],
                         ["dup"] * 3)

    def test_empty_file_rejected(self):
        with self.assertRaises(ValueError):
            parse_batch_fasta("  \n\n")


class TestBatchRank(unittest.TestCase):
    def test_ranking_descending_with_intervals(self):
        report = batch_rank(
            [{"name": "lysozyme", "sequence": LYSOZYME},
             {"name": "gfp", "sequence": GFP}],
            model="baseline")
        self.assertEqual(report["model_used"], "baseline")
        self.assertEqual([r["name"] for r in report["ranked"]],
                         ["gfp", "lysozyme"])
        self.assertEqual([r["rank"] for r in report["ranked"]],
                         [1, 2])
        top = report["ranked"][0]
        self.assertEqual(top["predicted_soluble_percent"], 64.6)
        self.assertEqual(top["interval_80_percent"], [34.2, 95.0])
        self.assertEqual(top["risk_band"], "moderate risk")
        self.assertEqual(report["n_errors"], 0)

    def test_invalid_records_become_error_rows(self):
        report = batch_rank(
            [{"name": "good", "sequence": GFP},
             {"name": "bad_residues", "sequence": "MXYZ123"},
             {"name": "empty", "sequence": ""}],
            model="baseline")
        self.assertEqual(report["n_ranked"], 1)
        self.assertEqual(report["n_errors"], 2)
        self.assertEqual({e["name"] for e in report["errors"]},
                         {"bad_residues", "empty"})
        self.assertIn("unsupported residue",
                      report["errors"][0]["error"])

    def test_all_invalid_rejected(self):
        with self.assertRaises(ValueError):
            batch_rank([{"name": "bad", "sequence": "XYZ"}],
                       model="baseline")

    def test_reference_adjustment_applied_to_all(self):
        report = batch_rank(
            [{"name": "gfp", "sequence": GFP},
             {"name": "lysozyme", "sequence": LYSOZYME}],
            model="baseline",
            references=[{"name": "ref", "sequence": LYSOZYME,
                         "measured_soluble_percent": 80.0}])
        rc = report["reference_comparison"]
        self.assertEqual(rc["references"][0]
                         ["predicted_soluble_percent"], 54.4)
        self.assertEqual(rc["median_reference_offset_points"], 25.6)
        gfp = report["ranked"][0]
        # Same shrunk adjustment as single-target comparison:
        # 64.6 + (1/7)*25.6 = 68.3.
        self.assertEqual(gfp["reference_adjusted_percent"], 68.3)
        self.assertEqual(
            gfp["predicted_difference_vs_reference_points"], 10.2)


class TestBatchCli(unittest.TestCase):
    def test_example_batch_text_and_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = str(Path(tmp) / "out.csv")
            code, out, _err = run([
                "--batch", str(EXAMPLES / "batch_candidates.fasta"),
                "--solubility-model", "baseline",
                "--batch-csv", csv_path])
            self.assertEqual(code, 0)
            self.assertIn("GFP_core_example", out)
            self.assertIn("67.4", out)
            with open(csv_path) as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual([r["name"] for r in rows],
                             ["GFP_core_example", "GFP_example",
                              "lysozyme_example"])
            self.assertEqual(rows[0]["rank"], "1")

    def test_batch_json_with_error_row(self):
        path = tmp_fasta(f">good\n{GFP}\n>bad\nMXYZ\n")
        code, out, _err = run(["--batch", path,
                               "--solubility-model", "baseline",
                               "--json"])
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report["n_ranked"], 1)
        self.assertEqual(report["errors"][0]["name"], "bad")

    def test_batch_out_prefix_writes_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = str(Path(tmp) / "batch")
            code, _out, _err = run([
                "--batch", str(EXAMPLES / "batch_candidates.fasta"),
                "--solubility-model", "baseline",
                "--out-prefix", prefix])
            self.assertEqual(code, 0)
            for suffix in (".txt", ".json", ".csv"):
                self.assertTrue(Path(prefix + suffix).exists())

    def test_batch_incompatible_flag_is_plain_error(self):
        code, _out, err = run([
            "--batch", str(EXAMPLES / "batch_candidates.fasta"),
            "--risk-panel"])
        self.assertEqual(code, 2)
        self.assertIn("cannot combine", err)
        self.assertNotIn("Traceback", err)

    def test_batch_with_reference_cli(self):
        code, out, _err = run([
            "--batch", str(EXAMPLES / "batch_candidates.fasta"),
            "--solubility-model", "baseline",
            "--reference",
            str(EXAMPLES / "lysozyme_P00698_mature.fasta"),
            "--reference-solubility", "80"])
        self.assertEqual(code, 0)
        self.assertIn("reference-adjusted", out)


if __name__ == "__main__":
    unittest.main()
