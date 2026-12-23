"""oraclecx-lab core: exact toy models of oracle complexity in convex
minimization, inspired by the abstract of arXiv:2612.37288.

Everything here is a self-defined model.  Rational quantities are
``fractions.Fraction`` exact; transcendental rate formulas are floats
and are labelled as formula evaluations, not proofs.
"""

from __future__ import annotations

import itertools
import math
from fractions import Fraction
from functools import lru_cache

F = Fraction


# ---------------------------------------------------------------- rates
def rate_bound(n: int, K: float) -> float:
    """1 + n*log2(1 + K/n): the abstract's order, log base 2, constant 1."""
    return 1.0 + n * math.log2(1.0 + K / n)


def accel_queries(K: float) -> float:
    """Accelerated first-order order for smooth convex: K = D*sqrt(L/delta)."""
    return float(K)


def gd_queries(K: float) -> float:
    """Gradient descent order for smooth convex: K^2."""
    return float(K) * float(K)


def crossover_n(K: float, n_max: int = 10_000_000) -> int:
    """Largest n with rate_bound(n, K) < K (0 if none)."""
    lo, hi = 0, n_max
    # rate_bound is increasing in n for n >= 1 when K > 0?  Check the
    # derivative sign numerically in tests; here binary search on the
    # monotone predicate bound(n) < K, valid once bound is increasing.
    if rate_bound(1, K) >= K:
        return 0
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if rate_bound(mid, K) < K:
            lo = mid
        else:
            hi = mid
    return lo


def strong_dim(n: int, kappa: float) -> float:
    """Effective dimension min{n, sqrt(kappa)} from the abstract."""
    return min(float(n), math.sqrt(kappa))


def strong_bound(n: int, kappa: float, log_factor: float) -> float:
    """Lab analogue: 1 + d*log2(1 + log_factor/d), d = strong_dim.

    ``log_factor`` plays the role of log(1/epsilon)-ish accuracy demand;
    this is the lab's formula, not a claim about the paper's constants.
    """
    d = strong_dim(n, kappa)
    return 1.0 + d * math.log2(1.0 + log_factor / d)


def feasibility_work(n: int, ell: float) -> float:
    """n^2 * ell * min{n, ell}: scalar-work order from the abstract."""
    return n * n * ell * min(n, ell)


def ellipsoid_volume_ratio(n: int) -> float:
    """Exact volume shrink factor of one ellipsoid-method cut in R^n."""
    if n == 1:
        return 0.5
    return (n / (n + 1)) ** ((n + 1) / 2) * (n * n / (n * n - 1)) ** (n / 2)


# ------------------------------------------------------- chain quadratic
def chain_minimizer(n: int) -> list[Fraction]:
    """Minimizer of f(x) = 1/2 x^T A x - x_1, A = tridiag(2, -1)."""
    return [F(n - i, n + 1) for i in range(n)]


def chain_value(x: list[Fraction]) -> Fraction:
    n = len(x)
    quad = sum(2 * x[i] * x[i] for i in range(n)) - 2 * sum(
        x[i] * x[i + 1] for i in range(n - 1)
    )
    return quad / 2 - x[0]


def chain_grad(x: list[Fraction]) -> list[Fraction]:
    n = len(x)
    g = []
    for i in range(n):
        v = 2 * x[i]
        if i > 0:
            v -= x[i - 1]
        if i < n - 1:
            v -= x[i + 1]
        if i == 0:
            v -= 1
        g.append(v)
    return g


def chain_gap(x: list[Fraction]) -> Fraction:
    return chain_value(x) - chain_value(chain_minimizer(len(x)))


def chain_gd_iterations(n: int, delta: Fraction, step: Fraction = F(1, 4)) -> int:
    """Exact GD (step 1/4, L<4) iterations from 0 until gap <= delta."""
    x = [F(0)] * n
    it = 0
    while chain_gap(x) > delta:
        g = chain_grad(x)
        x = [x[i] - step * g[i] for i in range(n)]
        it += 1
        if it > 200_000:
            raise RuntimeError("GD did not converge")
    return it


def chain_support_gap(n: int, k: int) -> Fraction:
    """Best gap with support in first k coordinates (exact subproblem).

    The restricted minimizer is the length-k chain minimizer padded
    with zeros: coordinates beyond k stay 0 and the first k solve
    A_kk x = e_1.
    """
    if k >= n:
        return F(0)
    x = [F(k - i, k + 1) if i < k else F(0) for i in range(n)]
    return chain_gap(x)


def chain_cg_iterations(n: int) -> int:
    """Exact conjugate gradient on the chain quadratic from x=0.

    Returns iterations until the gradient is exactly zero (<= n).
    Each iteration costs one gradient (matrix-vector) oracle query.
    """
    x = [F(0)] * n
    r = [-g for g in chain_grad(x)]  # residual of A x = e_1
    p = list(r)
    rs = sum(v * v for v in r)
    it = 0
    while rs != 0:
        # A p = grad(p) + e_1  (since grad(p) = A p - e_1)
        Ap = chain_grad(p)
        Ap[0] += 1
        alpha = rs / sum(p[i] * Ap[i] for i in range(n))
        x = [x[i] + alpha * p[i] for i in range(n)]
        r = [r[i] - alpha * Ap[i] for i in range(n)]
        rs_new = sum(v * v for v in r)
        it += 1
        if rs_new == 0:
            break
        beta = rs_new / rs
        p = [r[i] + beta * p[i] for i in range(n)]
        rs = rs_new
        if it > n + 2:
            raise RuntimeError("CG exceeded n iterations")
    assert x == chain_minimizer(n)
    return it


def zero_respecting_support_after(queries: int, n: int) -> int:
    """Support size bound: each gradient query reveals <= 1 new coordinate
    of the chain (gradient at support-k point has support <= k+1)."""
    return min(n, queries)


# ------------------------------------------- diagonal quadratic / Chebyshev
def gd_factor(kappa: float, t: int) -> float:
    """Worst error factor of optimal-step GD after t steps, spectrum [1,kappa]."""
    return abs((kappa - 1) / (kappa + 1)) ** t


def cheb_factor(kappa: float, t: int) -> float:
    """Optimal polynomial (Chebyshev) worst factor over spectrum [1,kappa]."""
    if kappa == 1:
        return 0.0 if t >= 1 else 1.0
    z = (kappa + 1) / (kappa - 1)
    return 1.0 / math.cosh(t * math.acosh(z))


def iterations_to(factor_fn, kappa: float, eps: float) -> int:
    t = 0
    while factor_fn(kappa, t) > eps:
        t += 1
        if t > 10_000_000:
            raise RuntimeError("too many iterations")
    return t


# ------------------------------------------------- oracle identification DP
def optimal_identification(candidates, queries, answer):
    """Optimal decision tree: (worst-case queries, expected queries exact).

    ``answer(candidate, query)`` is the oracle reply.  Candidates are
    uniform for the expectation.  DP over candidate subsets (bitmask).
    """
    cands = list(candidates)
    qs = list(queries)

    @lru_cache(maxsize=None)
    def solve(state: int):
        idx = [i for i in range(len(cands)) if (state >> i) & 1]
        if len(idx) <= 1:
            return (0, F(0))
        best = None
        for q in qs:
            groups: dict = {}
            for i in idx:
                groups.setdefault(answer(cands[i], q), 0)
                groups[answer(cands[i], q)] |= 1 << i
            if len(groups) == 1:
                continue
            worst = 0
            exp = F(0)
            for g in groups.values():
                w, e = solve(g)
                worst = max(worst, w)
                exp += F(bin(g).count("1"), len(idx)) * e
            cand = (1 + worst, 1 + exp)
            if best is None or cand < best:
                best = cand
        if best is None:
            raise ValueError("oracle cannot distinguish candidates")
        return best

    return solve((1 << len(cands)) - 1)


def sign_answer(a, x):
    return (x > a) - (x < a)


def abs_value_answer(a, x):
    return abs(x - a)


def quad_value_answer(a, x):
    return (x - a) ** 2


def grid_candidates(m: int, dim: int):
    r = m // 2
    axis = list(range(-r, r + 1))
    if dim == 1:
        return axis
    return list(itertools.product(axis, repeat=dim))


def l1_value_answer(a, x):
    return sum(abs(x[i] - a[i]) for i in range(len(a)))


def l2sq_value_answer(a, x):
    return sum((x[i] - a[i]) ** 2 for i in range(len(a)))


def sign_vector_answer(a, x):
    return tuple(sign_answer(a[i], x[i]) for i in range(len(a)))


def gradient_answer(a, x):
    """Exact gradient of 1/2||x-a||^2 at x: reveals a in one query."""
    if isinstance(a, tuple):
        return tuple(x[i] - a[i] for i in range(len(a)))
    return x - a


# ------------------------------------------------------ cutting plane 2D
def clip_polygon(poly, A, B, C):
    """Clip polygon (list of Fraction points) by A x + B y <= C."""
    out = []
    m = len(poly)
    for i in range(m):
        p = poly[i]
        q = poly[i - 1]
        dp = A * p[0] + B * p[1] - C
        dq = A * q[0] + B * q[1] - C
        if dp <= 0:
            if dq > 0:
                t = dq / (dq - dp)
                out.append((q[0] + t * (p[0] - q[0]), q[1] + t * (p[1] - q[1])))
            out.append(p)
        elif dq <= 0:
            t = dq / (dq - dp)
            out.append((q[0] + t * (p[0] - q[0]), q[1] + t * (p[1] - q[1])))
    return out


def polygon_area(poly) -> Fraction:
    m = len(poly)
    s = sum(
        poly[i][0] * poly[(i + 1) % m][1] - poly[(i + 1) % m][0] * poly[i][1]
        for i in range(m)
    )
    return abs(s) / 2


def cutting_plane_run(a, steps: int):
    """Query vertex-centroid, cut by gradient halfspace of 1/2||x-a||^2.

    Returns (areas list exact, vertex counts list).  The minimizer a
    stays inside every polygon (checked by caller/tests).
    """
    poly = [(F(-1), F(-1)), (F(1), F(-1)), (F(1), F(1)), (F(-1), F(1))]
    areas = [polygon_area(poly)]
    verts = [len(poly)]
    for _ in range(steps):
        cx = sum(p[0] for p in poly) / len(poly)
        cy = sum(p[1] for p in poly) / len(poly)
        gx, gy = cx - a[0], cy - a[1]
        if gx == 0 and gy == 0:
            break
        poly = clip_polygon(poly, gx, gy, gx * cx + gy * cy)
        areas.append(polygon_area(poly))
        verts.append(len(poly))
    return areas, verts, poly


def point_in_convex_polygon(pt, poly) -> bool:
    """Exact sign-consistency check (polygon vertices in order)."""
    signs = set()
    m = len(poly)
    for i in range(m):
        p, q = poly[i], poly[(i + 1) % m]
        cross = (q[0] - p[0]) * (pt[1] - p[1]) - (q[1] - p[1]) * (pt[0] - p[0])
        if cross > 0:
            signs.add(1)
        elif cross < 0:
            signs.add(-1)
    return len(signs) <= 1


def naive_lp_work(m_cuts: int, n: int) -> int:
    """Scalar-op count model: enumerate vertices from n of m cuts,
    check each against all m cuts: C(m,n) * m * n."""
    if m_cuts < n:
        return 0
    return math.comb(m_cuts, n) * m_cuts * n


def ellipsoid_work_per_iter(n: int) -> int:
    """O(n^2) update model: n^2 scalar ops."""
    return n * n


# ------------------------------------------------------------ noisy cuts
def majority_error(p: Fraction, r: int) -> Fraction:
    """Exact P(majority of r flips) for odd r, flip prob p."""
    assert r % 2 == 1
    return sum(
        F(math.comb(r, k)) * p**k * (1 - p) ** (r - k)
        for k in range(r // 2 + 1, r + 1)
    )


def bisection_success(p: Fraction, r: int, depth: int) -> Fraction:
    """Exact success prob: depth sign queries, each majority-of-r."""
    return (1 - majority_error(p, r)) ** depth


def cheapest_majority(p: Fraction, depth: int, target: Fraction, r_max: int = 201):
    """Smallest odd r with success >= target, or None up to r_max."""
    for r in range(1, r_max + 1, 2):
        if bisection_success(p, r, depth) >= target:
            return r
    return None


# ------------------------------------------------------------- certificates
def linearization_lower_bound_1d(points, lo: Fraction, hi: Fraction) -> Fraction:
    """min over [lo,hi] of max_i (f_i + g_i (x - x_i)), exact.

    ``points``: list of (x_i, f_i, g_i).  The max of lines is convex
    piecewise linear; minimum at a breakpoint or endpoint.
    """
    lines = [(g, f - g * x) for (x, f, g) in points]  # y = g x + b
    cand = [lo, hi]
    for (g1, b1), (g2, b2) in itertools.combinations(lines, 2):
        if g1 != g2:
            x = (b2 - b1) / (g1 - g2)
            if lo <= x <= hi:
                cand.append(x)
    return min(max(g * x + b for (g, b) in lines) for x in cand)


def gd_certificate_1d(a: Fraction, kappa: Fraction, steps: int):
    """GD on f(x)=kappa/2 (x-a)^2 scaled... lab model:

    f(x) = (1/2)(x-a)^2 + (kappa-1)/2 * 0  -- no; use f with curvature
    L=kappa: f(x) = kappa/2 (x-a)^2, step 1/kappa reaches a in 1 step.
    Instead model ill-conditioning via step 1 (L=1 assumed) on
    f(x) = (mu/2)(x-a)^2 with mu = 1/kappa: contraction (1-1/kappa).
    Returns list of (true gap, certified gap) exact per step, where
    certified gap = f(x_t) - lower bound from all cuts so far on [-1,1]
    (a in [-1,1] assumed known box).
    """
    mu = F(1, 1) / kappa
    x = F(0)
    pts = []
    rows = []
    for _ in range(steps + 1):
        f = mu / 2 * (x - a) ** 2
        g = mu * (x - a)
        pts.append((x, f, g))
        lb = linearization_lower_bound_1d(pts, F(-1), F(1))
        rows.append((f, f - lb))
        x = x - g  # step 1
    return rows


# ------------------------------------------------- value vs gradient algebra
def identify_from_two_values(x1, v1, x2, v2):
    """Recover a from f(x)=(x-a)^2/2 values at x1 != x2, exact.

    v1 - v2 = ((x1-a)^2 - (x2-a)^2)/2 = (x1-x2)(x1+x2-2a)/2.
    """
    return (x1 + x2) / 2 - (v1 - v2) / (x1 - x2)
