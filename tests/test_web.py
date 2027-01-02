"""Web version tests (v1.1): bundle parity + page honesty checks.

The browser runs the copied code in docs/app/ under Pyodide.
These tests guarantee the copies are byte-identical to the CLI
source/artefacts (run scripts/build_web.py after changes) and
that the bundled code, imported standalone, reproduces the CLI
baseline predictions exactly. They do not execute Pyodide/a real
browser.
"""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).parent.parent
BUNDLED = [
    "ecoli_construct/__init__.py",
    "ecoli_construct/core.py",
    "ecoli_construct/solubility.py",
    "ecoli_construct/hotspots.py",
    "ecoli_construct/models/solubility_baseline.json",
    "ecoli_construct/models/uncertainty.json",
]


class TestWebBundle(unittest.TestCase):
    def test_bundled_files_identical_to_source(self):
        for rel in BUNDLED:
            self.assertEqual(
                (ROOT / rel).read_bytes(),
                (ROOT / "docs" / "app" / rel).read_bytes(),
                f"docs/app/{rel} drifted; run scripts/build_web.py")

    def test_bundled_code_prediction_parity(self):
        code = (
            "import json\n"
            "from ecoli_construct.solubility import "
            "predict_solubility\n"
            "from ecoli_construct.hotspots import "
            "aggregation_hotspots\n"
            "from ecoli_construct.core import parse_fasta\n"
            "out = {}\n"
            "for name, path in [('gfp', 'examples/gfp_P42212.fasta'),"
            " ('lysozyme',"
            " 'examples/lysozyme_P00698_mature.fasta')]:\n"
            "    seq = parse_fasta(open(path).read())[1]\n"
            "    sol = predict_solubility(seq, model='baseline')\n"
            "    hot = aggregation_hotspots(seq)\n"
            "    out[name] = [sol['predicted_soluble_percent'],"
            " sol['interval_80_percent'], hot['peak_score'],"
            " hot['n_regions_total']]\n"
            "print(json.dumps(out))\n"
        )
        env = {"PYTHONPATH": str(ROOT / "docs" / "app"),
               "PATH": "/usr/bin:/bin"}
        proc = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, env=env,
            capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout)
        # Identical to CLI baseline results (v0.7/v1.0 examples).
        self.assertEqual(out["gfp"], [64.6, [34.2, 95.0], 3.3, 4])
        self.assertEqual(out["lysozyme"],
                         [54.4, [18.0, 90.8], 2.22, 1])

    def test_page_states_baseline_and_privacy(self):
        html = (ROOT / "docs" / "index.html").read_text()
        for needle in ("R² = 0.434", "baseline", "never leaves",
                       "Pyodide", "MODEL_CARD.md",
                       "app/ecoli_construct/solubility.py",
                       "Load GFP example"):
            self.assertIn(needle, html)


if __name__ == "__main__":
    unittest.main()
