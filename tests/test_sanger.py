"""Sanger tests with synthetic reads derived from the example plasmid.

All reads here are synthetic test data generated from
examples/gfp_in_synthetic_vector_plasmid.fasta, not real sequencing.
"""
import struct
import unittest
from pathlib import Path

from ecoli_construct.core import reverse_complement
from ecoli_construct.sanger import (parse_ab1, parse_plasmid,
                                    parse_reads_fasta, verify_reads)

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def plasmid():
    return parse_plasmid(
        (EXAMPLES / "gfp_in_synthetic_vector_plasmid.gb").read_text())


def synthetic_read(plasmid_dna, start, length=700):
    doubled = plasmid_dna + plasmid_dna
    return doubled[start:start + length]


class TestSanger(unittest.TestCase):
    def test_exact_read_matches(self):
        p = plasmid()
        read = synthetic_read(p["dna"], 1300)
        r = verify_reads([{"name": "synthetic_exact", "sequence": read,
                           "qualities": None}], p)
        self.assertEqual(r["overall_verdict"],
                         "matches expected plasmid (all reads)")
        self.assertEqual(r["reads"][0]["variants"], [])

    def test_reverse_strand_read_matches(self):
        p = plasmid()
        read = reverse_complement(synthetic_read(p["dna"], 1400))
        r = verify_reads([{"name": "synthetic_rev", "sequence": read,
                           "qualities": None}], p)
        self.assertEqual(r["reads"][0]["strand"], "-")
        self.assertEqual(r["reads"][0]["variants"], [])

    def test_point_mutation_found(self):
        p = plasmid()
        cds = [f for f in p["features"] if f["type"] == "CDS"][0]
        start = cds["start"] - 101  # read covers CDS start
        read = list(synthetic_read(p["dna"], start))
        pos_in_read = 100 + 30  # inside CDS
        read[pos_in_read] = "A" if read[pos_in_read] != "A" else "C"
        r = verify_reads([{"name": "synthetic_snp",
                           "sequence": "".join(read),
                           "qualities": None}], p)
        variants = r["reads"][0]["variants"]
        self.assertEqual(len(variants), 1)
        self.assertEqual(variants[0]["type"], "substitution")
        self.assertEqual(variants[0]["plasmid_position_1based"],
                         cds["start"] + 30)
        self.assertIn(variants[0]["effect"].split()[0],
                      {"synonymous", "nonsynonymous"})

    def test_indel_found(self):
        p = plasmid()
        read = synthetic_read(p["dna"], 1300)
        read = read[:300] + "A" + read[300:]  # synthetic 1 bp insertion
        r = verify_reads([{"name": "synthetic_indel", "sequence": read,
                           "qualities": None}], p)
        types = [v["type"] for v in r["reads"][0]["variants"]]
        self.assertIn("insertion", types)

    def test_wrong_read_no_match(self):
        p = plasmid()
        r = verify_reads([{"name": "synthetic_wrong",
                           "sequence": "ACGT" * 100,
                           "qualities": None}], p)
        self.assertIn("no match", r["overall_verdict"])

    def test_fasta_parsing(self):
        reads = parse_reads_fasta(">r1\nACGTACGT\n>r2\nTTTT\n")
        self.assertEqual([r["name"] for r in reads], ["r1", "r2"])

    def test_ab1_parser_synthetic(self):
        # Build a minimal synthetic ABIF with PBAS2/PCON2 tags.
        bases = b"ACGTACGTACGT"
        quals = bytes([30] * len(bases))

        def entry(tag, number, esize, count, dsize, doffset):
            return (tag + struct.pack(">i h h i i i", number, 2, esize,
                                      count, dsize, doffset)
                    + struct.pack(">i", 0))

        header_len = 6 + 28
        dir_offset = header_len
        data_offset = dir_offset + 2 * 28
        root = entry(b"ROOT", 1, 28, 2, 2 * 28, dir_offset)
        e1 = entry(b"PBAS", 2, 1, len(bases), len(bases), data_offset)
        e2 = entry(b"PCON", 2, 1, len(quals), len(quals),
                   data_offset + len(bases))
        blob = b"ABIF" + struct.pack(">h", 101) + root + e1 + e2 \
            + bases + quals
        read = parse_ab1(blob, "synthetic.ab1")
        self.assertEqual(read["sequence"], bases.decode())
        self.assertEqual(read["qualities"], [30] * len(bases))


if __name__ == "__main__":
    unittest.main()
