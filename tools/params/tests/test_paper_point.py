"""Regression tests: the paper's point at n = 2^27, p64, and the engine table.

Reference values come from fast-bool-paper/experiments/results/
dense160-frontier.json (paper commit 048db09) and paper Section 6
(evaluation.tex, "Certified parameters"), and from the BALANCED table in
aerie-fastbool-opt crates/aerie-fastbool/src/engine.rs (branch
claude/fastbool-opt, commit d98609404). Large integers are compared through
the sha256 of their decimal strings, as recorded in that JSON.

Run from the repository root:
    python3 -m unittest discover -s tools/params/tests -t .
"""
from fractions import Fraction
import hashlib
from itertools import combinations
import math
import unittest

from tools.params import certify, exact, floatmodel, radix
from tools.params.model import Topology
from tools.params.size import size


def sha(x) -> str:
    return hashlib.sha256(str(x).encode()).hexdigest()


PAPER_TOP = Topology(4, (43, 43, 43, 43, 40))

# (log_n, cap, radix exponents) from engine.rs BALANCED.
BALANCED = [
    (20, 111_789_273_740_375, [10, 3, 3, 2, 2]),
    (21, 223_578_547_480_749, [11, 3, 3, 2, 2]),
    (22, 447_157_094_961_498, [11, 3, 3, 2, 3]),
    (23, 894_314_189_922_996, [12, 3, 3, 2, 3]),
    (24, 1_788_628_379_845_992, [12, 4, 3, 2, 3]),
    (25, 3_577_256_759_691_983, [13, 4, 3, 2, 3]),
    (26, 7_154_513_519_383_966, [13, 4, 3, 3, 3]),
    (27, 14_309_027_038_767_932, [14, 4, 3, 3, 3]),
    (28, 28_618_054_077_535_863, [14, 5, 3, 3, 3]),
    (29, 57_236_108_155_071_725, [15, 5, 3, 3, 3]),
    (30, 114_472_216_310_143_449, [15, 5, 4, 3, 3]),
    (31, 228_944_432_620_286_897, [16, 5, 4, 3, 3]),
    (32, 457_888_865_240_573_794, [16, 6, 4, 3, 3]),
]


class PaperPoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cert = certify.compute(PAPER_TOP)
        cls.rec = size(cls.cert, "p64", 27)

    def test_certificate(self):
        c = self.cert
        self.assertTrue(c["certified"])
        self.assertEqual(c["rho_grid_exponent"], 1344)
        self.assertEqual(c["rho_expression"], "(1/1024)^5*(33/32)^1344")
        self.assertEqual(Fraction(c["rho"]), Fraction(1, 1024)**5 * Fraction(33, 32)**1344)
        self.assertEqual(sha(c["failure_numerator"]),
                         "3b4c794a69d8f6d780901ab6b5293c4b6307368befc638c8894ee0938f2a14ac")
        self.assertEqual(int(c["failure_denominator"]), 2**960)
        self.assertEqual(sha(c["next_failure_numerator"]),
                         "9726a24fe1f18f326f5217f936c402a6678437942eba4a9d28ff90fad8590288")
        self.assertEqual(c["distribution_bins"], [299, 302, 302, 302, 302])
        self.assertAlmostEqual(c["projection_bits_approx"], 136.01317384483127, places=9)
        # The certificate's integer inequality, from its own numbers.
        a, b = int(c["failure_numerator"]), int(c["failure_denominator"])
        self.assertLessEqual(2**136 * a**4, b**4)

    def test_sizing(self):
        r = self.rec
        self.assertTrue(r["feasible"])
        self.assertEqual(int(r["cap_per_group"]), 14_309_027_038_767_932)
        self.assertEqual(r["honest_moment_order"], 20)
        self.assertEqual(sha(r["honest_moment_numerator"]),
                         "d8f2cb3759245272d3447cdd2f54944e77c94a027371ae2b807e9503d478f7c1")
        self.assertEqual(int(r["honest_moment_denominator"]), 1267650600228229401496703205376)
        self.assertEqual(r["comparison_prefix_max"], "88674893163323401/781250000000")
        self.assertAlmostEqual(r["source_threshold_log2_approx"], 44.00207867787685, places=9)
        self.assertAlmostEqual(r["norm_slack_approx"], 362.2995839760168, places=6)
        Q0 = Fraction(r["source_threshold_Q0"])
        self.assertEqual(Q0, Fraction(14_309_027_038_767_933) / Fraction(r["rho"]))
        self.assertTrue(all(r["checks"].values()))

    def test_geometry(self):
        by_theta = {t: g for g in self.rec["geometries"] for t in g["thetas"]}
        g = by_theta["1"]
        self.assertEqual(g["radix_exponents"], [14, 4, 3, 3, 3])
        self.assertEqual((g["R1"], g["V"], g["S"], g["W"], g["P"]),
                         (172, 3_109_760, 1_509_472, 64_903_168, 22_575))
        self.assertTrue(g["no_overflow"])
        g0 = by_theta["0"]
        self.assertEqual(g0["radix_exponents"], [10, 4, 4, 4, 5])
        self.assertEqual((g0["V"], g0["S"], g0["P"]), (751_296, 24_046_976, 14_095))

    def test_engine_balanced_table(self):
        for log_n, cap, exps in BALANCED:
            rec = size(self.cert, "p64", log_n, thetas=(Fraction(1),))
            self.assertTrue(rec["feasible"], log_n)
            self.assertEqual(int(rec["cap_per_group"]), cap, log_n)
            self.assertEqual(rec["geometries"][0]["radix_exponents"], exps, log_n)


class Radix(unittest.TestCase):
    def test_dp_matches_original_examples(self):
        # The original self-test of check_radix_optimization.py / dense160_search.py.
        self.assertEqual(radix.optimize(27, 5, (40, 40, 32), 0)[2], (13, 7, 7))
        self.assertEqual(radix.optimize(27, 5, (40, 40, 32), 1)[2], (14, 6, 7))
        self.assertEqual(radix.optimize(27, 5, (40, 40, 32), 4)[2], (15, 6, 6))
        self.assertEqual(radix.verifier_products(5, (35, 35, 32), (13, 7, 7)), 20170)

    def test_dp_matches_enumeration_with_bounds(self):
        for m in range(4, 11):
            for widths in ((2, 3), (4, 2, 3), (1, 3, 2, 4)):
                for theta in (Fraction(0), Fraction(1, 4), Fraction(1), Fraction(11)):
                    for bounds in (None, [m] * len(widths), [2] + [m] * (len(widths) - 1),
                                   [m - 1, 1] + [m] * (len(widths) - 2)):
                        best = None
                        for cuts in combinations(range(1, m), len(widths) - 1):
                            edges = (0,) + cuts + (m,)
                            exps = tuple(b - a for a, b in zip(edges, edges[1:]))
                            if bounds and any(e > b for e, b in zip(exps, bounds)):
                                continue
                            V, S, _ = radix.costs(exps, 3, widths)
                            key = (theta.denominator * V + theta.numerator * S, S, exps)
                            best = key if best is None or key < best else best
                        self.assertEqual(radix.optimize(m, 3, widths, theta, bounds), best)

    def test_overflow_bounds(self):
        q = (1 << 64) - 59
        cap = 14_309_027_038_767_932
        widths = (43, 43, 43, 43, 40)
        bounds = radix.overflow_exponent_bounds(q, cap, widths)
        tau = radix.lean_thresholds(cap, 5)
        for i, e in enumerate(bounds):
            prev = widths[i - 1] if i else 1
            self.assertLessEqual(prev * 2**e * (tau[i] - 1), (q - 1) // 2)
            self.assertGreater(prev * 2**(e + 1) * (tau[i] - 1), (q - 1) // 2)
        for i in range(5):
            self.assertLess(2 * (tau[i + 1] - 1), tau[i])      # collapse hypothesis
        self.assertLess(math.isqrt(cap), tau[5])                # accepted => small


class FloatModel(unittest.TestCase):
    def test_float_exponent_matches_exact(self):
        for g, widths, expected in ((4, (43, 43, 43, 43, 40), 1344), (1, (157, 160), 536),
                                    (2, (80, 80, 80), 802), (5, (35, 35, 32), 740)):
            self.assertEqual(floatmodel.grid_exponent(exact.PAPER, widths, g), expected)
            self.assertEqual(exact.certify_lower(exact.PAPER, widths, g, 136)
                             ["rho_grid_exponent"], expected)


if __name__ == "__main__":
    unittest.main()
