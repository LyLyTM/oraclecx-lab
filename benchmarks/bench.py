"""Benchmark: 8 tables.  Run: python3 -m benchmarks.bench"""

from fractions import Fraction as F

from oraclecxlab import core as c


def t1_rates():
    print("== 1. Rate census: 1+n*log2(1+K/n) vs accel K vs GD K^2 ==")
    for K in [4, 16, 64, 256, 1024, 4096]:
        print(
            f"K={K:5d} crossover n*={c.crossover_n(K):5d} "
            f"bound(n=K/10)={c.rate_bound(max(1, K // 10), K):9.2f} "
            f"bound(n=K)={c.rate_bound(K, K):9.2f} "
            f"bound(n=10K)={c.rate_bound(10 * K, K):9.2f} accel={K} gd={K*K}"
        )
    # monotonicity of bound in n
    mono = all(
        c.rate_bound(n + 1, 256) >= c.rate_bound(n, 256) for n in range(1, 5000)
    )
    print("bound increasing in n (K=256, n<5000):", mono)


def t2_strong():
    print("== 2. Strong convexity: effective dimension min(n, sqrt(kappa)) ==")
    for kappa in [16, 256, 4096, 65536]:
        row = []
        for n in [4, 16, 64, 256, 1024]:
            row.append(f"n={n}:{c.strong_bound(n, kappa, 40):.1f}")
        print(f"kappa={kappa:6d} sqrt={kappa**0.5:6.0f} " + " ".join(row))
    print("accel strongly-convex order sqrt(kappa)*log2(1/eps), eps=2^-40:",
          [round(k**0.5 * 40) for k in [16, 256, 4096, 65536]])


def t3_chain():
    print("== 3. Chain quadratic: GD vs CG vs zero-respecting support ==")
    for n in [4, 8, 16, 32, 64]:
        gd4 = c.chain_gd_iterations(n, F(1, 10000)) if n <= 16 else (c.chain_gd_iterations(n, F(1, 100)) if n == 32 else None)
        cg = c.chain_cg_iterations(n)
        sup = [float(c.chain_support_gap(n, k)) for k in (n // 4, n // 2, 3 * n // 4)]
        print(
            f"n={n:3d} gap0={float(c.chain_gap([F(0)]*n)):.4f} "
            f"GD={gd4} CG={cg} "
            f"support gap k=n/4,n/2,3n/4: {sup[0]:.4f} {sup[1]:.4f} {sup[2]:.4f}"
        )


def t4_cheb():
    print("== 4. Diagonal quadratic spectrum [1,kappa]: GD vs Chebyshev ==")
    for kappa in [4, 16, 64, 256, 1024, 4096]:
        for eps in [1e-4, 1e-8]:
            gd = c.iterations_to(c.gd_factor, kappa, eps)
            ch = c.iterations_to(c.cheb_factor, kappa, eps)
            print(f"kappa={kappa:5d} eps={eps:g} GD={gd:6d} Cheb={ch:4d} ratio={gd/ch:.2f}")


def t5_oracle_dp():
    print("== 5. Optimal identification DP (worst, expected) ==")
    for m in [5, 9, 17, 33]:
        cands = c.grid_candidates(m, 1)
        print(
            f"1D m={m:3d} value={c.optimal_identification(cands, cands, c.abs_value_answer)} "
            f"quadvalue={c.optimal_identification(cands, cands, c.quad_value_answer)} "
            f"sign={c.optimal_identification(cands, cands, c.sign_answer)} "
            f"gradient={c.optimal_identification(cands, cands, c.gradient_answer)}"
        )
    for m in [3, 5]:
        cands = c.grid_candidates(m, 2)
        print(
            f"2D m={m} ({len(cands)} cands) L1value={c.optimal_identification(cands, cands, c.l1_value_answer)} "
            f"L2sq={c.optimal_identification(cands, cands, c.l2sq_value_answer)} "
            f"signvec={c.optimal_identification(cands, cands, c.sign_vector_answer)} "
            f"gradient={c.optimal_identification(cands, cands, c.gradient_answer)}"
        )


def t6_cutting():
    print("== 6. Cutting plane 2D exact area + work models ==")
    for a in [(F(1, 3), F(-1, 5)), (F(9, 10), F(9, 10)), (F(-2, 7), F(3, 11))]:
        areas, verts, poly = c.cutting_plane_run(a, 10)
        print(
            f"a={a} areas={[round(float(x), 5) for x in areas]} "
            f"verts={verts} a_inside={c.point_in_convex_polygon(a, poly)}"
        )
    # exact-rational bit growth of polygon vertices (centroid queries)
    poly = [(F(-1), F(-1)), (F(1), F(-1)), (F(1), F(1)), (F(-1), F(1))]
    a = (F(1, 3), F(-1, 5))
    for step in range(11):
        bits = max(max(abs(x.numerator).bit_length(), x.denominator.bit_length())
                   for pt in poly for x in pt)
        print(f"bit growth step={step} max vertex bits={bits} verts={len(poly)}")
        cx = sum(q[0] for q in poly) / len(poly)
        cy = sum(q[1] for q in poly) / len(poly)
        gx, gy = cx - a[0], cy - a[1]
        poly = c.clip_polygon(poly, gx, gy, gx * cx + gy * cy)
    for n in [1, 2, 3, 5, 10, 20, 50]:
        r = c.ellipsoid_volume_ratio(n)
        print(f"ellipsoid n={n:3d} vol ratio={r:.4f} queries/e-fold={-1/__import__('math').log(r):.2f}")
    for n in [2, 5, 10]:
        for m in [10, 20, 40]:
            print(
                f"work n={n} cuts={m}: naive LP vertex enum={c.naive_lp_work(m, n)} "
                f"ellipsoid/iter={c.ellipsoid_work_per_iter(n)}"
            )


def t7_noisy():
    print("== 7. Noisy sign cuts: majority-of-r bisection, depth 10 ==")
    for p in [F(1, 10), F(1, 4), F(2, 5)]:
        for r in [1, 3, 5, 9, 15, 25]:
            print(
                f"p={float(p):.2f} r={r:3d} node_err={float(c.majority_error(p, r)):.4f} "
                f"success={float(c.bisection_success(p, r, 10)):.4f} queries={10*r}"
            )
        print(f"  cheapest r for success>=0.99: {c.cheapest_majority(p, 10, F(99, 100))}")


def t8_cert_feas():
    print("== 8. Certificates (1D GD cuts) + feasibility work formula ==")
    for kappa in [4, 16, 64]:
        rows = c.gd_certificate_1d(F(3, 4), F(kappa), 30)
        for t in [0, 1, 2, 5, 10, 20, 30]:
            gap, cert = rows[t]
            ratio = float(cert / gap) if gap else float("nan")
            print(f"kappa={kappa:3d} t={t:3d} true_gap={float(gap):.6f} cert_gap={float(cert):.6f} ratio={ratio:.3f}")
    for n in [2, 5, 10, 20]:
        for ell in [5, 10, 20, 40]:
            print(
                f"feas n={n:3d} ell={ell:3d} work order={c.feasibility_work(n, ell):9.0f} "
                f"ellipsoid queries~{round(2 * n * ell)} work~{round(2 * n * ell) * n * n}"
            )


if __name__ == "__main__":
    t1_rates()
    t2_strong()
    t3_chain()
    t4_cheb()
    t5_oracle_dp()
    t6_cutting()
    t7_noisy()
    t8_cert_feas()
