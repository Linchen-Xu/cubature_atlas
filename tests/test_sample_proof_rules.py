import random
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from sample_proof_rules import eligible, proof_cost, sample_shards


class ProofSampleTests(unittest.TestCase):
    def test_matrix_has_one_exact_reproducible_sample(self):
        paths = [f"rules/atlas/asym/PI/triangle/CA-T2-{i%49+1:02d}-{i+1}-PI-MPC.json"
                 for i in range(550)]
        paths += [paths[0], paths[1], "rules/CA-T2-50-100-PI-MPC.json", "rules/family.json"]
        expected = set(random.Random("merge-sha").sample(eligible(paths), 200))
        shards = sample_shards(paths, "merge-sha")
        self.assertEqual(shards, sample_shards(reversed(paths), "merge-sha"))
        self.assertEqual(sum(map(len, shards)), 200)
        self.assertEqual(set().union(*map(set, shards)), expected)
        self.assertEqual(len(set().union(*map(set, shards))), sum(map(len, shards)))
        self.assertNotEqual(set().union(*map(set, sample_shards(paths, "different"))), expected)

    def test_cost_balance_keeps_expensive_proofs_apart(self):
        # The slowest actual cases from the Dec. 29 CI sample plus some small
        # rules. Work estimation may be imperfect; no proof is ever omitted.
        large = ["rules/CA-C4-21-2322-PI-MPC.json", "rules/CA-C4-19-1612-PI-PK.json",
                 "rules/CA-P3-49-8188-PI-MPC.json", "rules/CA-P3-46-5065-PI-MPC.json"]
        paths = large + [f"rules/CA-B3-{i%39+1:02d}-{i+50}-PI-MPC.json" for i in range(40)]
        groups = sample_shards(paths, "qa", shards=4)
        loads = [sum(map(proof_cost, group)) for group in groups]
        biggest = max(map(proof_cost, paths))
        self.assertEqual(sum(loads), sum(map(proof_cost, paths)))
        self.assertEqual(len(set().union(*map(set, groups))), len(paths))
        self.assertLessEqual(max(loads) - min(loads), biggest)
        self.assertEqual(len({next(i for i, g in enumerate(groups) if p in g) for p in large}), 4)

    def test_partition_keeps_nested_gauss_originals_in_sample(self):
        from partition_proof_rules import partition
        originals = []
        paths = ["rules/literature/1d/interval/sym/gauss_legendre_1814/CA-C1-03-2-PI-GL.json",
                 "rules/literature/1d/gauss_legendre_1814/interval/CA-C1-05-3-PI-GL.json",
                 "rules/gauss_legendre/interval/CA-C1-07-4-PI-GL.json",
                 "rules/atlas/asym/PI/triangle/CA-T2-01-1-PI-MPC.json"]
        with patch("partition_proof_rules.marked_paths", return_value=set()):
            general, copies = partition(paths, "HEAD", originals=originals)
        self.assertEqual(originals, paths[:3])
        self.assertEqual(general, paths[3:])
        self.assertEqual(copies, [])
        self.assertEqual(set(general + copies + originals), set(paths))

    def test_small_and_empty_samples_preserve_every_eligible_rule(self):
        paths = ["rules/CA-T2-01-1-PI-MPC.json", "rules/CA-C2-03-4-PI-MPC.json",
                 "rules/CA-T4-51-999-PI-MPC.json"]
        groups = sample_shards(paths, 1, shards=4)
        self.assertEqual(sum(map(len, groups)), 2)
        self.assertEqual(set().union(*map(set, groups)), set(paths[:2]))
        self.assertEqual(sample_shards([], 1), [[], [], [], []])


if __name__ == "__main__":
    unittest.main()
