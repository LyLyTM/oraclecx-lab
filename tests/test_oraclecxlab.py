import math
import unittest
from fractions import Fraction as F

from oraclecxlab import core as c


class TestRates(unittest.TestCase):
    def test_bound_at_n_equals_K(self):
        for K in [4, 16, 64, 256]:
            self.assertAlmostEqual(c.rate_bound(K, K), K + 1)

    def test_bound_increasing_in_n(self):
        for K in [16, 256]:
            vals = [c.rate_bound(n, K) for n in range(1, 2000)]
            self.assertTrue(all(b >= a for a, b in zip(vals, vals[1:])))

    def test_crossover(self):
        self.assertEqual(c.crossover_n(256), 252)
        self.assertLess(c.rate_bound(252, 256), 256)
        self.assertGreaterEqual(c.rate_bound(253, 256), 256)

    def test_strong_dim_saturates(self):
        self.assertEqual(c.strong_dim(1000, 256), 16)
        self.assertEqual(c.strong_dim(4, 256), 4)
        self.assertAlmostEqual(
            c.strong_bound(1024, 256, 40), c.strong_bound(16, 256, 40)
        )

    def test_feasibility_work(self):
        self.assertEqual(c.feasibility_work(10, 20), 100 * 20 * 10)
        self.assertEqual(c.feasibility_work(20, 5), 400 * 5 * 5)

    def test_ellipsoid_ratio(self):
        self.assertEqual(c.ellipsoid_volume_ratio(1), 0.5)
        self.assertAlmostEqual(c.ellipsoid_volume_ratio(2), 0.7258, places=3)
        # tends to exp(-1/2) ~ 0.6065
        self.assertAlmostEqual(c.ellipsoid_volume_ratio(500), math.exp(-0.5), places=2)


class TestChain(unittest.TestCase):
    def test_minimizer_gradient_zero(self):
        for n in [1, 2, 5, 10]:
            self.assertTrue(all(g == 0 for g in c.chain_grad(c.chain_minimizer(n))))

    def test_gap_zero_at_minimizer_positive_elsewhere(self):
        self.assertEqual(c.chain_gap(c.chain_minimizer(6)), 0)
        self.assertGreater(c.chain_gap([F(0)] * 6), 0)

    def test_support_gap_decreasing_and_zero_at_n(self):
        gaps = [c.chain_support_gap(16, k) for k in [1, 2, 4, 8, 12, 16]]
        self.assertTrue(all(b < a for a, b in zip(gaps, gaps[1:])))
        self.assertEqual(gaps[-1], 0)

    def test_support_gap_is_restricted_optimum(self):
        # brute check: no support-k point on a coarse grid beats it
        n, k = 5, 2
        best = c.chain_support_gap(n, k)
        grid = [F(i, 4) for i in range(-4, 9)]
        for x1 in grid:
            for x2 in grid:
                x = [x1, x2, F(0), F(0), F(0)]
                self.assertGreaterEqual(c.chain_gap(x), best)

    def test_gradient_support_grows_by_one(self):
        n = 8
        x = [F(1, 2), F(1, 3), F(0), F(0), F(0), F(0), F(0), F(0)]
        g = c.chain_grad(x)
        self.assertTrue(all(v == 0 for v in g[3:]))

    def test_cg_exact_in_at_most_n(self):
        for n in [1, 2, 4, 8, 16, 32]:
            self.assertLessEqual(c.chain_cg_iterations(n), n)
            self.assertGreaterEqual(c.chain_cg_iterations(n), 1)

    def test_gd_slower_than_cg(self):
        self.assertGreater(c.chain_gd_iterations(8, F(1, 10000)), 8)


class TestChebyshev(unittest.TestCase):
    def test_cheb_beats_gd(self):
        for kappa in [16, 256]:
            self.assertLess(
                c.iterations_to(c.cheb_factor, kappa, 1e-8),
                c.iterations_to(c.gd_factor, kappa, 1e-8),
            )

    def test_cheb_factor_formula_endpoints(self):
        # factor at t=0 is 1; decreasing in t
        self.assertAlmostEqual(c.cheb_factor(64, 0), 1.0)
        vals = [c.cheb_factor(64, t) for t in range(10)]
        self.assertTrue(all(b < a for a, b in zip(vals, vals[1:])))


class TestOracleDP(unittest.TestCase):
    def test_1d_value_one_query_sign_log(self):
        cands = c.grid_candidates(17, 1)
        self.assertEqual(
            c.optimal_identification(cands, cands, c.abs_value_answer), (1, F(1))
        )
        self.assertEqual(
            c.optimal_identification(cands, cands, c.quad_value_answer), (1, F(1))
        )
        worst, _ = c.optimal_identification(cands, cands, c.sign_answer)
        self.assertEqual(worst, 4)

    def test_gradient_one_query_any_dim(self):
        cands = c.grid_candidates(5, 2)
        self.assertEqual(
            c.optimal_identification(cands, cands, c.gradient_answer), (1, F(1))
        )

    def test_2d_value_two_queries(self):
        cands = c.grid_candidates(5, 2)
        self.assertEqual(
            c.optimal_identification(cands, cands, c.l2sq_value_answer)[0], 2
        )
        self.assertEqual(
            c.optimal_identification(cands, cands, c.sign_vector_answer)[0], 2
        )

    def test_two_values_identify(self):
        a = F(3, 7)
        x1, x2 = F(-1), F(2, 5)
        v1, v2 = (x1 - a) ** 2 / 2, (x2 - a) ** 2 / 2
        self.assertEqual(c.identify_from_two_values(x1, v1, x2, v2), a)


class TestCuttingPlane(unittest.TestCase):
    def test_area_halves_first_and_shrinks(self):
        areas, verts, poly = c.cutting_plane_run((F(1, 3), F(-1, 5)), 8)
        self.assertEqual(areas[0], F(4))
        self.assertEqual(areas[1], F(2))
        self.assertTrue(all(b < a for a, b in zip(areas, areas[1:])))

    def test_minimizer_stays_inside(self):
        a = (F(9, 10), F(9, 10))
        _, _, poly = c.cutting_plane_run(a, 8)
        self.assertTrue(c.point_in_convex_polygon(a, poly))

    def test_clip_keeps_feasible_point(self):
        poly = [(F(-1), F(-1)), (F(1), F(-1)), (F(1), F(1)), (F(-1), F(1))]
        clipped = c.clip_polygon(poly, F(1), F(0), F(0))
        self.assertEqual(c.polygon_area(clipped), F(2))

    def test_naive_work_explodes(self):
        self.assertGreater(c.naive_lp_work(40, 10), 10**11)
        self.assertEqual(c.ellipsoid_work_per_iter(10), 100)


class TestNoisy(unittest.TestCase):
    def test_majority_error_exact(self):
        self.assertEqual(c.majority_error(F(1, 4), 1), F(1, 4))
        self.assertEqual(c.majority_error(F(1, 2), 5), F(1, 2))
        self.assertLess(c.majority_error(F(1, 4), 9), c.majority_error(F(1, 4), 3))

    def test_success_and_cheapest(self):
        self.assertEqual(c.bisection_success(F(0), 1, 10), 1)
        self.assertEqual(c.cheapest_majority(F(1, 10), 10, F(99, 100)), 9)
        self.assertIsNone(c.cheapest_majority(F(2, 5), 10, F(99, 100), r_max=25))


class TestCertificates(unittest.TestCase):
    def test_lower_bound_valid(self):
        # f(x)=(x-1/3)^2/2 cuts at several points: LB <= 0 = f*
        a = F(1, 3)
        pts = []
        for x in [F(-1), F(0), F(1, 2), F(1)]:
            pts.append((x, (x - a) ** 2 / 2, x - a))
        lb = c.linearization_lower_bound_1d(pts, F(-1), F(1))
        self.assertLessEqual(lb, 0)

    def test_certified_gap_bounds_true_gap(self):
        rows = c.gd_certificate_1d(F(3, 4), F(16), 20)
        for gap, cert in rows:
            self.assertGreaterEqual(cert, gap)
            self.assertGreaterEqual(gap, 0)

    def test_certificate_ratio_grows(self):
        rows = c.gd_certificate_1d(F(3, 4), F(4), 30)
        r0 = rows[0][1] / rows[0][0]
        r30 = rows[30][1] / rows[30][0]
        self.assertGreater(r30, 100 * r0)


if __name__ == "__main__":
    unittest.main()
