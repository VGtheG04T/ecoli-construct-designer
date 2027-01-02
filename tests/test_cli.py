"""CLI UX tests: grouped help, plain errors, exit codes, no tracebacks.

User errors must print ``error: ...`` to stderr and return exit
code 2 (argparse errors also exit 2 via SystemExit), never a
traceback. Valid runs return 0.
"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from ecoli_construct.cli import main

EXAMPLES = Path(__file__).parent.parent / "examples"
GFP = str(EXAMPLES / "gfp_P42212.fasta")
LYSOZYME = str(EXAMPLES / "lysozyme_P00698_mature.fasta")


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), \
            contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class TestCliErrors(unittest.TestCase):
    def assert_user_error(self, argv, needle):
        code, _out, err = run(argv)
        self.assertEqual(code, 2, argv)
        self.assertIn("error:", err)
        self.assertIn(needle, err)
        self.assertNotIn("Traceback", err)

    def test_missing_file(self):
        self.assert_user_error(["--fasta", "/nonexistent.fa"],
                               "file not found")

    def test_invalid_residues(self):
        self.assert_user_error(["--sequence", "MXYZ123"],
                               "unsupported residue")

    def test_no_input(self):
        self.assert_user_error([], "--sequence/--fasta")

    def test_empty_fasta(self):
        with tempfile.NamedTemporaryFile(
                "w", suffix=".fa", delete=False) as fh:
            fh.write(">empty\n")
            path = fh.name
        self.assert_user_error(["--fasta", path], "no sequence")

    def test_multi_record_target_rejected(self):
        with tempfile.NamedTemporaryFile(
                "w", suffix=".fa", delete=False) as fh:
            fh.write(">a\nMKTAYIAKQRQISFVKSHFSRQDILDLWIYHTQGYFP\n"
                     ">b\nMKTAYIAKQRQISFVKSHFSRQDILDLWIYHTQGYFP\n")
            path = fh.name
        self.assert_user_error(["--fasta", path],
                               "more than one record")

    def test_reference_count_mismatch(self):
        self.assert_user_error(
            ["--fasta", GFP, "--reference", LYSOZYME],
            "--reference-solubility")

    def test_reference_solubility_out_of_range(self):
        self.assert_user_error(
            ["--fasta", GFP, "--reference", LYSOZYME,
             "--reference-solubility", "150"], "outside 0-100")

    def test_bad_truncation_spec(self):
        self.assert_user_error(
            ["--fasta", GFP, "--variant-truncation", "core:abc-def"],
            "NAME:START-END")

    def test_truncation_out_of_range(self):
        self.assert_user_error(
            ["--fasta", GFP, "--variant-truncation", "core:10-9999"],
            "outside 1-238")

    def test_bad_scan_positions(self):
        self.assert_user_error(
            ["--fasta", GFP, "--mutation-scan",
             "--mutation-scan-positions", "ten"], "1-50")

    def test_scan_position_out_of_range(self):
        self.assert_user_error(
            ["--fasta", GFP, "--mutation-scan",
             "--mutation-scan-positions", "999"], "outside 1-238")

    def test_unwritable_out_prefix(self):
        code, _out, err = run(
            ["--fasta", GFP, "--out-prefix",
             "/nonexistent_dir_xyz/out"])
        self.assertEqual(code, 2)
        self.assertIn("cannot write", err)
        self.assertNotIn("Traceback", err)

    def test_positive_int_flags(self):
        for argv in (["--fasta", GFP, "--nearest", "0"],
                     ["--fasta", GFP, "--nearest", "-3"],
                     ["--fasta", GFP, "--mutation-scan",
                      "--mutation-scan-top", "0"],
                     ["--fasta", GFP, "--mutation-scan",
                      "--mutation-scan-workers", "0"]):
            with self.assertRaises(SystemExit) as ctx:
                with contextlib.redirect_stderr(io.StringIO()):
                    main(argv)
            self.assertEqual(ctx.exception.code, 2, argv)


class TestCliOutput(unittest.TestCase):
    def test_help_is_grouped(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with self.assertRaises(SystemExit) as ctx:
                main(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        help_text = out.getvalue()
        for group in ("input:", "construct design:",
                      "solubility prediction and comparison:",
                      "assembly and risk panel:",
                      "Sanger verification", "output:"):
            self.assertIn(group, help_text)

    def test_reference_block_not_duplicated(self):
        code, out, _err = run(
            ["--fasta", GFP, "--solubility-model", "baseline",
             "--reference", LYSOZYME,
             "--reference-solubility", "80"])
        self.assertEqual(code, 0)
        self.assertEqual(
            out.count("Comparison with your tested protein(s):"), 1)
        self.assertIn("Reference-adjusted estimate: 68.3%", out)

    def test_json_schema_blocks(self):
        code, out, _err = run(
            ["--fasta", GFP, "--json", "--solubility",
             "--solubility-model", "baseline", "--nearest", "3",
             "--variant-tags", "--risk-panel"])
        self.assertEqual(code, 0)
        report = json.loads(out)
        for key in ("solubility", "nearest_known_proteins",
                    "variant_comparison", "risk_panel"):
            self.assertIn(key, report)
        self.assertEqual(
            report["solubility"]["predicted_soluble_percent"], 64.6)
        self.assertEqual(
            len(report["solubility"]["interval_80_percent"]), 2)
        self.assertEqual(
            len(report["nearest_known_proteins"]["neighbours"]), 3)


if __name__ == "__main__":
    unittest.main()
