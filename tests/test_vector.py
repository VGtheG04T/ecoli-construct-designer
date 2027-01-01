import unittest
from pathlib import Path

from ecoli_construct.core import design, parse_fasta, primer_tm_nn, \
    reverse_complement
from ecoli_construct.vector import clone_into_vector, parse_vector

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
GFP = parse_fasta((EXAMPLES / "gfp_P42212.fasta").read_text())[1]
VNAME, VDNA = parse_vector((EXAMPLES / "synthetic_vector.fasta").read_text())


class TestVectorCloning(unittest.TestCase):
    def test_vector_his_tag_in_frame(self):
        c = design("gfp", GFP, his_tag="none", flank5="EcoRI",
                   flank3="XhoI", include_stop=False)
        r = clone_into_vector(c, VNAME, VDNA)
        self.assertFalse(r.orientation_flipped)
        self.assertEqual(r.stuffer_length_bp, 30)
        self.assertTrue(r.checks["vector_his_tag_in_frame"])
        self.assertEqual(r.checks["downstream_translation_after_insert"],
                         "LEHHHHHH")
        self.assertEqual(r.checks["shine_dalgarno"]["spacing_nt_to_atg"], 9)
        frags = r.checks["digest_EcoRI_XhoI_fragments_bp"]
        self.assertEqual(sum(frags), len(r.plasmid_dna))
        self.assertIn("CDS", r.to_genbank(c))

    def test_orientation_autoflip(self):
        c = design("gfp", GFP, his_tag="none", flank5="EcoRI",
                   flank3="XhoI", include_stop=False)
        r = clone_into_vector(c, VNAME, reverse_complement(VDNA))
        self.assertTrue(r.orientation_flipped)
        self.assertTrue(r.checks["vector_his_tag_in_frame"])

    def test_stop_codon_blocks_vector_tag(self):
        c = design("gfp", GFP, his_tag="c", flank5="EcoRI", flank3="XhoI")
        r = clone_into_vector(c, VNAME, VDNA)
        self.assertIn("NOT", r.checks["downstream"])

    def test_nonunique_or_missing_enzyme_rejected(self):
        c = design("gfp", GFP, his_tag="c", flank5="BamHI", flank3="XhoI")
        with self.assertRaises(ValueError):
            clone_into_vector(c, VNAME, VDNA)

    def test_upstream_fusion_detected(self):
        # Vector with an in-frame ATG-His6 upstream of the EcoRI site.
        filler = ("GCT" * 200)
        vec = (filler + "AAGGAGA" + "AA" + "ATG" + "CAT" * 6 + "GGC"
               + "GAATTC" + "GCT" * 10 + "CTCGAG" + "TAA" + filler)
        c = design("gfp", GFP, his_tag="none", flank5="EcoRI",
                   flank3="XhoI")
        r = clone_into_vector(c, "testvec", vec)
        self.assertTrue(r.checks["upstream_orf_has_his6"])
        self.assertTrue(any("fusion" in w for w in r.warnings))

    def test_nn_tm_sanity(self):
        # GC-rich 20-mer melts hotter than AT-rich; both in a sane range.
        gc = primer_tm_nn("GCGCGCGCGCGCGCGCGCGC")
        at = primer_tm_nn("ATATATATATATATATATAT")
        self.assertGreater(gc, at)
        self.assertTrue(30 < at < 60 and 60 < gc < 95)


if __name__ == "__main__":
    unittest.main()
