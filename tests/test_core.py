import math
import unittest

from fanshu.core import l1, l2, linf, lp, cosine, min_max_normalize, zscore


class TestNorms(unittest.TestCase):
    def test_l1(self):
        self.assertEqual(l1([1, -2, 3]), 6.0)

    def test_l2(self):
        self.assertEqual(l2([3, 4]), 5.0)

    def test_linf(self):
        self.assertEqual(linf([-5, 2]), 5.0)

    def test_lp(self):
        self.assertAlmostEqual(lp([1, 2], 3), (1 + 8) ** (1 / 3))

    def test_lp_invalid_p(self):
        with self.assertRaises(ValueError):
            lp([1], 0.5)

    def test_empty_rejected(self):
        for fn in (l1, l2, linf):
            with self.assertRaises(ValueError):
                fn([])


class TestSimilarity(unittest.TestCase):
    def test_cosine_identical(self):
        self.assertAlmostEqual(cosine([1, 2, 3], [1, 2, 3]), 1.0)

    def test_cosine_orthogonal(self):
        self.assertAlmostEqual(cosine([1, 0], [0, 1]), 0.0)

    def test_cosine_zero_vector(self):
        self.assertEqual(cosine([0, 0], [1, 1]), 0.0)

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            cosine([1], [1, 2])


class TestNormalization(unittest.TestCase):
    def test_min_max(self):
        out = min_max_normalize([1, 2, 3])
        self.assertAlmostEqual(out[0], 0.0)
        self.assertAlmostEqual(out[2], 1.0)

    def test_min_max_constant(self):
        self.assertEqual(min_max_normalize([7, 7]), [0.0, 0.0])

    def test_zscore(self):
        out = zscore([1, 2, 3])
        self.assertAlmostEqual(sum(out), 0.0)
        self.assertAlmostEqual(out[0], -out[2])

    def test_zscore_constant(self):
        self.assertEqual(zscore([5, 5, 5]), [0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
