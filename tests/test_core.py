import unittest
from pathlib import Path

from ecoli_construct.core import (
    clean_protein, codon_optimise, design, find_sites,
    isoelectric_point, molecular_weight, parse_fasta, primer_tm,
    reverse_complement, translate,
)

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def load(name):
    return parse_fasta((EXAMPLES / name).read_text())[1]


class TestValidationProteins(unittest.TestCase):
    """Against published ProtParam values for the untagged sequences."""

    def test_gfp_p42212(self):
        gfp = load("gfp_P42212.fasta")
        self.assertEqual(len(gfp), 238)
        self.assertAlmostEqual(molecular_weight(gfp), 26886.3, delta=1.0)
        self.assertAlmostEqual(isoelectric_point(gfp), 5.67, delta=0.05)

    def test_lysozyme_p00698_mature(self):
        lys = load("lysozyme_P00698_mature.fasta")
        self.assertEqual(len(lys), 129)
        self.assertAlmostEqual(molecular_weight(lys), 14313.1, delta=1.0)
        self.assertAlmostEqual(isoelectric_point(lys), 9.32, delta=0.05)


class TestDesign(unittest.TestCase):
    def test_translation_roundtrip(self):
        gfp = load("gfp_P42212.fasta")
        dna = codon_optimise(gfp)
        self.assertEqual(translate(dna), gfp)

    def test_c_terminal_his_tag(self):
        r = design("gfp", load("gfp_P42212.fasta"), his_tag="c").report()
        self.assertTrue(r["construct_protein"].endswith("GGSHHHHHH"))
        self.assertEqual(r["rare_codons_in_optimised_cds"], 0)
        self.assertGreater(r["molecular_weight_kda"], 26.9)
        self.assertTrue(r["cds_with_stop"].endswith("TAA"))

    def test_n_terminal_his_tag_and_initiator(self):
        r = design("lys", load("lysozyme_P00698_mature.fasta"),
                   his_tag="n").report()
        self.assertTrue(r["construct_protein"].startswith("MHHHHHHGGSKVF"))
        r2 = design("lys", load("lysozyme_P00698_mature.fasta"),
                    his_tag="none").report()
        self.assertTrue(r2["construct_protein"].startswith("MKVF"))
        self.assertTrue(r2["warnings"])

    def test_flanks_avoided_internally_and_in_primers(self):
        r = design("gfp", load("gfp_P42212.fasta"), his_tag="c",
                   flank5="EcoRI", flank3="XhoI").report()
        self.assertTrue(r["insert_dna_with_flanks"].startswith("GAATTCATG"))
        self.assertTrue(r["insert_dna_with_flanks"].endswith("CTCGAG"))
        self.assertNotIn("EcoRI", r["internal_restriction_sites_in_cds"])
        self.assertNotIn("XhoI", r["internal_restriction_sites_in_cds"])
        self.assertIn("GAATTC", r["primers"]["forward"]["sequence"])
        self.assertIn("CTCGAG", r["primers"]["reverse"]["sequence"])

    def test_find_sites_positions(self):
        self.assertEqual(find_sites("AAAGAATTCGGAATTC", ["EcoRI"]),
                         {"EcoRI": [4, 11]})

    def test_reverse_complement_and_tm(self):
        self.assertEqual(reverse_complement("GAATTC"), "GAATTC")
        self.assertGreater(primer_tm("GCGCGCGCGCGCGCGCGC"),
                           primer_tm("ATATATATATATATATAT"))

    def test_invalid_input_rejected(self):
        with self.assertRaises(ValueError):
            clean_protein("MSKXGEEL")
        with self.assertRaises(ValueError):
            clean_protein("   ")


if __name__ == "__main__":
    unittest.main()
