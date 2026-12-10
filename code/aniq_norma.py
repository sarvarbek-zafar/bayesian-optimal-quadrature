"""Theorem "Exact norm" (Section 5): closed form of ||l||^2 and two checks.

    ||l||^2 = h^6 [ Psi(t) + h * kbar(t)^2 * omega_N(t) ],   t = sigma*h,

with Psi from the elementary formula (5.3), kbar from (5.1) and omega_N from
lambda_1 of Theorem 1(c).

Usage
    python aniq_norma.py          # Table 2, Table 3 and the h^9 check for sigma = 2
    python aniq_norma.py T2       # Table 2 only
    python aniq_norma.py T3       # Table 3 only

Table 2 compares the closed form with an independent computation: the direct
minimization of ||K_l||_{L_2} (Lemma "Peano representation") over the weights
C_{beta,1} subject to the two conditions (2.3), with Gauss-Legendre quadrature
on every cell [x_i, x_{i+1}] in 60-digit arithmetic (plus |sigma|/ln 10 digits). Nothing from Sections 3-5
is used in this second computation. The last column of Table 2 is at the
level of the working precision; its exact digits depend on the implementation.
Run time: a few seconds.
"""
import sys
import mpmath as mp

DPS = 60


# ----------------------------------------------------------------------------
# closed form (Theorem 3)
# ----------------------------------------------------------------------------
def kbar(t):
    t = mp.mpf(t)
    return mp.coth(t / 2) / (2 * t**2) - 1 / t**3 - 1 / (12 * t)


def psi(t):
    """Psi(t) by the elementary formula (5.3)."""
    t = mp.mpf(t)
    q = mp.exp(-t)
    al = 1 / (t**2 * (1 - q))
    be = 1 / (2 * t)
    ga = (2 + t) / (2 * t**2)
    I1 = 1 - 2 * (1 - q) / t + (1 - q**2) / (2 * t)
    I2 = mp.mpf(1) / 3 - 2 / t**3 + q * (1 / t + 2 / t**2 + 2 / t**3)
    I3 = mp.mpf(1) / 2 - 1 / t**2 + q * (1 / t + 1 / t**2)
    return (al**2 * I1 + 2 * al * (be * I2 - ga * I3)
            + be**2 / 5 - be * ga / 2 + ga**2 / 3 - kbar(t)**2)


def psi_quad(t):
    """Psi(t) = int_0^1 (kappa(v;t) - kbar(t))^2 dv by numerical quadrature (check of (5.3))."""
    t = mp.mpf(t)
    q = mp.exp(-t)
    kb = kbar(t)
    kap = lambda v: (1 - mp.exp(-t * v)) / (t**2 * (1 - q)) + v**2 / (2 * t) - (2 + t) * v / (2 * t**2)
    return mp.quad(lambda v: (kap(v) - kb)**2, [0, 1])


def lambda1(t):
    t = mp.mpf(t)
    a1 = 1 - mp.exp(-2 * t) - 2 * t * mp.exp(-t)
    a0 = 2 * t * (1 + mp.exp(-2 * t)) - 2 * (1 - mp.exp(-2 * t))
    r = a0 / a1
    return -(r - mp.sqrt(r**2 - 4)) / 2


def omega(t, N=None):
    """omega_N(t); N=None gives omega_inf = (1+lambda_1)/(1-lambda_1)."""
    l1 = lambda1(t)
    if N is None:
        return (1 + l1) / (1 - l1)
    return (1 + l1) * (1 - l1**N) / ((1 - l1) * (1 + l1**N))


def norm2_exact(sigma, N):
    sigma = mp.mpf(sigma)
    h = mp.mpf(1) / N
    t = sigma * h
    return h**6 * (psi(t) + h * kbar(t)**2 * omega(t, N))


# ----------------------------------------------------------------------------
# independent computation: minimization of the L2 norm of the Peano kernel
# ----------------------------------------------------------------------------
def norm2_peano(sigma, N, degree=5):
    """degree=5: 3*2^(degree-1) = 48 Gauss-Legendre points per cell."""
    sigma = mp.mpf(sigma)
    h = mp.mpf(1) / N
    x = [h * b for b in range(N + 1)]
    C0 = [h] * (N + 1)
    C0[0] = C0[-1] = h / 2
    F = lambda r: (mp.exp(-sigma * r) - 1 + sigma * r) / sigma**2
    dF = lambda r: (1 - mp.exp(-sigma * r)) / sigma
    A = lambda r: ((1 - mp.exp(-sigma * r)) / sigma - r + sigma * r**2 / 2) / sigma**2
    pos = lambda r: r if r > 0 else mp.mpf(0)

    # K(xi) = K0(xi) - sum_beta w_beta G_beta(xi)
    K0 = lambda xi: A(1 - xi) - mp.fsum(C0[b] * F(pos(x[b] - xi)) for b in range(N + 1))
    G = lambda b, xi: dF(pos(x[b] - xi))

    # Gauss-Legendre nodes and weights on [-1, 1], mapped to every cell
    nodes, weights = zip(*mp.calculus.quadrature.GaussLegendre(mp.mp).calc_nodes(degree, mp.mp.prec))
    P = mp.zeros(N + 1, N + 1)
    bvec = mp.zeros(N + 1, 1)
    c = mp.mpf(0)
    for i in range(N):
        a_, b_ = x[i], x[i + 1]
        for z, wq in zip(nodes, weights):
            xi = (a_ + b_) / 2 + (b_ - a_) / 2 * z
            wq = wq * (b_ - a_) / 2
            k0 = K0(xi)
            g = [G(b, xi) for b in range(N + 1)]
            c += wq * k0**2
            for p in range(N + 1):
                if g[p] == 0:
                    continue
                bvec[p] += wq * k0 * g[p]
                for s in range(p, N + 1):
                    P[p, s] += wq * g[p] * g[s]
    for p in range(N + 1):
        for s in range(p):
            P[p, s] = P[s, p]

    H1 = mp.fsum(C0[b] * mp.exp(-sigma * x[b]) for b in range(N + 1)) / sigma \
        + (mp.exp(-sigma) - 1) / sigma**2
    # KKT system: min c - 2 b^T w + w^T P w  subject to  E^T w = (0, H1)
    n = N + 1
    S = mp.zeros(n + 2, n + 2)
    rhs = mp.zeros(n + 2, 1)
    for p in range(n):
        for s in range(n):
            S[p, s] = P[p, s]
        S[p, n] = S[n, p] = 1
        S[p, n + 1] = S[n + 1, p] = mp.exp(-sigma * x[p])
        rhs[p] = bvec[p]
    rhs[n + 1] = H1
    sol = mp.lu_solve(S, rhs)
    w = sol[:n, 0]
    val = c - 2 * mp.fsum(bvec[p] * w[p] for p in range(n)) \
        + mp.fsum(w[p] * P[p, s] * w[s] for p in range(n) for s in range(n))
    return val


# ----------------------------------------------------------------------------
TABLE2 = [(1, 10), (mp.mpf('0.5'), 16), (-2, 6), (5, 8), (10, 12), (-40, 8), (200, 16)]
TABLE3 = ['0.01', '0.5', '1', '2', '4', '8', '20', '50', '200', '2000']


def table2():
    print('Table 2: exact norm (5.2) vs Peano-kernel minimization (%d digits)' % DPS)
    print('%6s %4s %9s %22s %10s' % ('sigma', 'N', 'sigma*h', '||l||^2 by (5.2)', 'rel.dev.'))
    for s, N in TABLE2:
        e = norm2_exact(s, N)
        # as _dps in kvadratura.py: |sigma|/ln 10 extra digits against the cancellation
        # of terms of size e^{|sigma|} in the Peano kernel for sigma < 0
        with mp.workdps(DPS + int(abs(s) / mp.log(10)) + 1):
            p = norm2_peano(s, N)
        print('%6s %4d %9s %22s %10s' % (mp.nstr(s, 3), N, mp.nstr(mp.mpf(s) / N, 4),
                                         mp.nstr(e, 11), mp.nstr(abs(e - p) / e, 1)))
    print()
    print('sigma = 2: (||l||^2 - h^6/30240 + sigma^2 h^8/1209600)/h^9, limit sigma^2/(518400 sqrt3) = %s'
          % mp.nstr(4 / (518400 * mp.sqrt(3)), 5))
    for N in (16, 64, 256):
        h = mp.mpf(1) / N
        print('   N = %4d: %s' % (N, mp.nstr((norm2_exact(2, N) - h**6 / 30240 + 4 * h**8 / 1209600) / h**9, 5)))
    print()


def table3():
    print('Table 3: the functions of Theorem 3')
    print('%6s %12s %12s %12s %8s %12s' % ('t', '30240*Psi', '720t^2*Psi', 'kbar', 'om_inf', '(5.3)-quad'))
    for ts in TABLE3:
        t = mp.mpf(ts)
        P = psi(t)
        dev = abs(P - psi_quad(t)) / P
        print('%6s %12s %12s %12s %8s %12s' % (ts, mp.nstr(30240 * P, 6, min_fixed=-10, max_fixed=10),
                                               mp.nstr(720 * t**2 * P, 6, min_fixed=-10, max_fixed=10),
                                               mp.nstr(kbar(t), 6, min_fixed=-10, max_fixed=10),
                                               mp.nstr(omega(t), 4), mp.nstr(dev, 1)))
    # evenness of Psi and oddness of kbar
    for ts in ('0.7', '9'):
        t = mp.mpf(ts)
        assert abs(psi(t) - psi(-t)) < mp.mpf(10)**(-DPS + 15) * psi(t)
        assert abs(kbar(t) + kbar(-t)) < mp.mpf(10)**(-DPS + 15) * abs(kbar(t))
    print('OK: Psi is even and kbar is odd (checked at t = 0.7, 9)')
    print()


if __name__ == '__main__':
    mp.mp.dps = DPS
    args = sys.argv[1:] or ['T2', 'T3']
    if 'T2' in args:
        table2()
    if 'T3' in args:
        table3()
