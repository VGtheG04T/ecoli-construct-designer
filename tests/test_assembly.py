import unittest
from pathlib import Path

from ecoli_construct.assembly import (domesticate, gibson_assembly,
                                      golden_gate_assembly,
                                      overhang_warnings)
from ecoli_construct.core import design, parse_fasta, reverse_complement
from ecoli_construct.vector import parse_vector

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def gfp_construct():
    _, prot = parse_fasta((EXAMPLES / "gfp_P42212.fasta").read_text())
    return design("GFP", prot, his_tag="c")


def synthetic_vector():
    return parse_vector((EXAMPLES / "synthetic_vector.fasta").read_text())


class TestGibson(unittest.TestCase):
    def test_gibson_by_enzyme(self):
        name, dna = synthetic_vector()
        r = gibson_assembly(gfp_construct(), name, dna, enzyme="EcoRI")
        self.assertIn(gfp_construct().cds, r.plasmid_dna)
        self.assertTrue(r.checks["cds_intact_in_plasmid"])
        self.assertTrue(r.checks["cds_translates_to_construct"])
        fwd = r.primers["forward"]
        self.assertGreaterEqual(fwd["overlap_bp"], 20)
        # Forward primer overlap matches backbone end.
        backbone_end = r.plasmid_dna[:r.insert_start]
        self.assertTrue(backbone_end.endswith(
            fwd["sequence"][:fwd["overlap_bp"]]))

    def test_gibson_by_position_and_errors(self):
        name, dna = synthetic_vector()
        r = gibson_assembly(gfp_construct(), name, dna, position=100)
        self.assertEqual(len(r.plasmid_dna),
                         len(dna) + len(gfp_construct().cds))
        with self.assertRaises(ValueError):
            gibson_assembly(gfp_construct(), name, dna)
        with self.assertRaises(ValueError):
            gibson_assembly(gfp_construct(), name, dna, enzyme="EcoRI",
                            position=10)


class TestGoldenGate(unittest.TestCase):
    def test_primers_without_vector(self):
        c = gfp_construct()
        r = golden_gate_assembly(c, enzyme="BsaI")
        self.assertIn("GGTCTC", r.primers["forward"]["sequence"])
        self.assertIn("GGTCTC", r.primers["reverse"]["sequence"])
        self.assertIsNone(r.plasmid_dna)
        self.assertEqual(r.checks["overhangs"]["left"], c.cds[:4])

    def test_domestication_removes_internal_site(self):
        # Protein whose optimised CDS contains GGTCTC (Gly-Leu, GGT+CTC
        # is not preferred, so force via a sequence that creates it:
        # use domestication directly on a hand-made construct).
        c = design("test", "M" + "A" * 30, his_tag="none")
        c.cds = "ATGGGTCTC" + "GCG" * 28 + "TAA"
        cds, info = domesticate(c, "BsaI")
        self.assertTrue(info["internal_sites_before"])
        self.assertEqual(info["internal_sites_after"], [])
        self.assertTrue(info["protein_unchanged"])

    def test_overhang_warnings(self):
        self.assertTrue(any("palindromic" in w
                            for w in overhang_warnings(["AATT", "GGCC"])))
        self.assertTrue(any("repeated" in w
                            for w in overhang_warnings(["AATG", "AATG"])))
        self.assertTrue(any("reverse complements" in w
                            for w in overhang_warnings(["AATG", "CATT"])))
        self.assertEqual(overhang_warnings(["AATG", "GCTT"]), [])

    def test_golden_gate_with_destination_vector(self):
        # Synthetic destination: backbone - AATG - A - GAGACC - stuffer
        # - GGTCTC - A - GCTT - backbone (labelled synthetic test data).
        backbone = "ACGT" * 200
        stuffer = "TTTTGGGGCCCCAAAACCCCGGGGTTTT" * 4
        vector = (backbone + "AATG" + "A" + "GAGACC" + stuffer
                  + "GGTCTC" + "A" + "GCTT" + backbone)
        c = gfp_construct()
        r = golden_gate_assembly(c, enzyme="BsaI",
                                 vector_name="syntheticGG",
                                 vector_dna=vector)
        self.assertEqual(r.checks["vector_overhangs"],
                         {"left": "AATG", "right": "GCTT"})
        self.assertIn(c.cds, r.plasmid_dna)
        self.assertNotIn(stuffer, r.plasmid_dna)
        self.assertTrue(r.checks["cds_translates_to_construct"])


if __name__ == "__main__":
    unittest.main()
