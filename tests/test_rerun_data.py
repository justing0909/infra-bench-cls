"""tests for evaluation/rerun/data.py: class scheme, split designs, label fractions."""

import unittest

import numpy as np

from evaluation.rerun import data as D


class TestRerunData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = D.asset_table()

    def test_eleven_classes_with_substations_merged(self):
        names = D.class_names(self.a)
        self.assertEqual(len(names), 11)
        self.assertIn("energy.substation", names)
        self.assertFalse(set(names) & D.SUBSTATIONS)

    def test_excluded_tiles_are_gone(self):
        if D.EXCLUDED.exists():
            import pandas as pd
            gone = set(pd.read_csv(D.EXCLUDED).asset_id)
            self.assertFalse(gone & set(self.a.asset_id))

    def test_main_split_partitions_the_table(self):
        sp = D.splits(self.a, "main")
        ids = sp["train"] + sp["val"] + sp["test"]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), set(self.a.asset_id))

    def test_hemisphere_trains_west_and_tests_east(self):
        sp = D.splits(self.a, "hemisphere")
        region = dict(zip(self.a.asset_id, self.a.region))
        for k in ("train", "val", "test"):
            self.assertTrue(all(region[i] in D.WEST for i in sp[k]), k)
        self.assertTrue(all(region[i] not in D.WEST for i in sp["test_ood"]))
        east = set(self.a.asset_id[~self.a.region.isin(D.WEST)])
        self.assertEqual(set(sp["test_ood"]), east)
        self.assertTrue(set(sp["train"]).isdisjoint(sp["test_ood"]))

    def test_every_class_on_both_sides_of_the_hemisphere_split(self):
        sp = D.splits(self.a, "hemisphere")
        lab = dict(zip(self.a.asset_id, self.a.label))
        west = {lab[i] for i in sp["train"] + sp["val"] + sp["test"]}
        self.assertEqual(west, {lab[i] for i in sp["test_ood"]})

    def test_label_fraction_is_stratified_and_deterministic(self):
        train = D.splits(self.a, "main")["train"]
        s1 = D.label_fraction(self.a, train, 0.3, seed=1)
        self.assertEqual(s1, D.label_fraction(self.a, train, 0.3, seed=1))
        self.assertNotEqual(s1, D.label_fraction(self.a, train, 0.3, seed=2))
        lab = dict(zip(self.a.asset_id, self.a.label))
        full = np.unique([lab[i] for i in train], return_counts=True)
        part = dict(zip(*np.unique([lab[i] for i in s1], return_counts=True)))
        for c, n in zip(*full):
            self.assertGreaterEqual(part.get(c, 0), 1)
            self.assertLessEqual(abs(part[c] - n * 0.3), 1)

    def test_full_fraction_is_the_whole_training_split(self):
        train = D.splits(self.a, "main")["train"]
        self.assertEqual(sorted(D.label_fraction(self.a, train, 1.0, seed=0)), sorted(train))


if __name__ == "__main__":
    unittest.main()
