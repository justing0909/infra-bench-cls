"""tests for evaluation/rerun/inputs.py: the three input fixes and the
per-model encoders, on synthetic tiles (no data files needed)."""

import unittest

import numpy as np

from evaluation.rerun import inputs as I


def synthetic_tile(baseline=5.1, s1=True, h=8, w=8, date="2023-03-14"):
    rng = np.random.default_rng(0)
    refl = {b: rng.uniform(0.02, 0.4, (h, w)).astype(np.float32) for b in I.L2A_BANDS}
    s1_db = rng.uniform(-20, -5, (2, h, w)).astype(np.float32) if s1 else None
    tci = rng.integers(0, 256, (3, h, w), dtype=np.uint8)
    return I.Tile("t", refl, tci, s1_db, date, baseline, np.zeros((h, w), bool))


STATS = {k: {"mean": 0.1, "std": 0.05} for k in I.L2A_BANDS + ["TCI_R", "TCI_G", "TCI_B"]}
STATS.update({"VV": {"mean": -12.0, "std": 4.0}, "VH": {"mean": -18.0, "std": 4.0}})


class TestBoaOffset(unittest.TestCase):
    def test_offset_removed_for_baseline_4_and_later(self):
        u8 = np.array([25.5, 51.0, 255.0], np.float32)             # 1000, 2000, 10000 DN
        np.testing.assert_allclose(I.to_reflectance(u8, 5.1), [0.0, 0.1, 0.9], atol=1e-6)

    def test_no_offset_before_baseline_4(self):
        u8 = np.array([25.5, 51.0], np.float32)
        np.testing.assert_allclose(I.to_reflectance(u8, 3.0), [0.1, 0.2], atol=1e-6)

    def test_unknown_baseline_treated_as_offset_bearing(self):
        np.testing.assert_allclose(I.to_reflectance(np.array([51.0], np.float32), None), [0.1], atol=1e-6)

    def test_never_negative(self):
        self.assertEqual(I.to_reflectance(np.array([3.0], np.float32), 5.1)[0], 0.0)


class TestMissingSentinel1(unittest.TestCase):
    def test_missing_s1_maps_to_floor_not_maximum(self):
        t = synthetic_tile(s1=False)
        np.testing.assert_array_equal(I.satlas_s1(t, "native"), 0.0)
        self.assertEqual(I.croma(t, "native", STATS)["has_sar"], False)

    def test_present_s1_is_scaled_into_unit_range(self):
        x = I.satlas_s1(synthetic_tile(), "native")
        self.assertTrue((x >= 0).all() and (x <= 1).all() and x.max() > 0)

    def test_satlas_s1_has_no_rgb_track(self):
        with self.assertRaises(ValueError):
            I.satlas_s1(synthetic_tile(), "rgb")


class TestOlmoEarth(unittest.TestCase):
    def test_month_is_zero_based_and_date_is_real(self):
        np.testing.assert_array_equal(I.olmoearth(synthetic_tile(date="2023-03-14"), "native")["timestamp"], [14, 2, 2023])

    def test_native_has_all_twelve_bands_present(self):
        out = I.olmoearth(synthetic_tile(), "native")
        self.assertEqual(out["s2"].shape[0], 12)
        self.assertTrue(out["band_present"].all())

    def test_rgb_masks_and_zeroes_everything_but_visible(self):
        out = I.olmoearth(synthetic_tile(), "rgb")
        visible = [I.OLMOEARTH_BANDS.index(b) for b in ("B02", "B03", "B04")]
        self.assertEqual(sorted(np.flatnonzero(out["band_present"])), sorted(visible))
        hidden = [i for i in range(12) if i not in visible]
        np.testing.assert_array_equal(out["s2"][hidden], 0.0)


class TestEncoderShapes(unittest.TestCase):
    def test_channel_counts(self):
        t = synthetic_tile()
        self.assertEqual(I.satlas_s2(t, "native").shape[0], 9)
        self.assertEqual(I.satlas_s2(t, "rgb").shape[0], 3)
        self.assertEqual(I.prithvi(t, "native").shape[0], 6)
        self.assertEqual(I.prithvi(t, "rgb").shape[0], 3)
        self.assertEqual(I.croma(t, "native", STATS)["optical"].shape[0], 12)
        self.assertEqual(I.web_rgb(t).shape[0], 3)
        self.assertEqual(I.scratch(t, "native", STATS).shape[0], 14)
        self.assertEqual(I.scratch(t, "rgb", STATS).shape[0], 3)

    def test_satlas_scaling(self):
        t = synthetic_tile()
        x = I.satlas_s2(t, "native")
        np.testing.assert_allclose(x[:3], t.tci / 255.0, atol=1e-6)
        np.testing.assert_allclose(x[3], np.clip(t.refl["B05"] * 10000 / 8160, 0, 1), atol=1e-6)

    def test_missing_extra_bands_raise_instead_of_zero_filling(self):
        t = synthetic_tile()
        del t.refl["B05"]
        with self.assertRaises(KeyError):
            I.satlas_s2(t, "native")


if __name__ == "__main__":
    unittest.main()
