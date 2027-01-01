import unittest
from pathlib import Path

from ecoli_construct.core import design, parse_fasta
from ecoli_construct.risk import expression_risk_panel

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


class TestRiskPanel(unittest.TestCase):
    def test_gfp_panel(self):
        _, prot = parse_fasta((EXAMPLES / "gfp_P42212.fasta").read_text())
        c = design("GFP", prot, his_tag="c")
        panel = expression_risk_panel(c.construct_protein, cds=c.cds,
                                      solubility_model="baseline")
        self.assertIn(panel["overall"], {"green", "amber", "red"})
        names = [f["check"] for f in panel["flags"]]
        self.assertTrue(any("solubility" in n for n in names))
        self.assertTrue(any("cysteine" in n for n in names))
        for f in panel["flags"]:
            self.assertTrue(f["measured"] and f["threshold"]
                            and f["mitigation"])

    def test_hydrophobic_and_cysteine_flags(self):
        prot = "M" + "L" * 25 + "C" * 8 + "A" * 40
        panel = expression_risk_panel(prot, solubility_model="baseline")
        by_name = {f["check"]: f for f in panel["flags"]}
        tm = [f for n, f in by_name.items() if "TM-like" in n][0]
        self.assertEqual(tm["level"], "red")
        self.assertEqual(by_name["cysteine count"]["level"], "red")
        self.assertEqual(panel["overall"], "red")


if __name__ == "__main__":
    unittest.main()
