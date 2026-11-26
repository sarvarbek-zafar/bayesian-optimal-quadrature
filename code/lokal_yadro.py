"""
lokal_yadro.py -- katak xato yadrosi orqali optimal formula, normasi va to'liq Hermit formulasi
===========================================================================================
u = f''' + sigma f'',  F(r) = (e^{-sigma r} - 1 + sigma r)/sigma^2,  A(r) = int_0^r F,
katak [a, b], b - a = h:   I_[a,b] - Q0_[a,b] = int_a^b k(b - xi) u(xi) dxi,
    Q0_[a,b](f) = h/2 (f(a) + f(b)) + d_h (f'(a) - f'(b)),   d_h = h/(2 sigma) coth(t/2) - 1/sigma^2,
    k(r) = A(r) - h/2 F(r) + d_h F'(r),   t = sigma h.
Optimal og'irliklar:  w = (d_h, 0, ..., 0, -d_h) + Z alpha,   M alpha = kbar * c * 1,   c = int b_i = h (1 - q)/sigma.
Norma:  ||l||^2 = ||k_N - kbar||^2 + kbar^2 ||1 - P_N 1||^2.

Ikki xil amalga oshirish:
    *_mp  -- mpmath (ayniyatlarni tekshirish uchun);
    *_d   -- double (numpy), barcha qisqaradigan ifodalar qatorlar orqali; O(N).
"""
import math
import numpy as np
import mpmath as mp
from scipy.linalg import solve_banded

# =============================================================================
# 1. mpmath versiyasi
# =============================================================================


def yadro_mp(s, h):
    """(k, kbar, d_h) -- k(r) funksiya, kbar = (1/h) int_0^h k."""
    s, h = mp.mpf(s), mp.mpf(h)
    t = s * h
    dh = h / (2 * s) * mp.coth(t / 2) - 1 / s**2
    F = lambda r: (mp.e**(-s * r) - 1 + s * r) / s**2
    dF = lambda r: (1 - mp.e**(-s * r)) / s
    A = lambda r: (1 - mp.e**(-s * r) - s * r + (s * r)**2 / 2) / s**3
    k = lambda r: A(r) - h / 2 * F(r) + dh * dF(r)
    kbar = mp.quad(k, [0, h]) / h
    return k, kbar, dh


def M_mp(s, N):
    s = mp.mpf(s)
    t = s / N
    a1 = 1 - mp.e**(-2 * t) - 2 * t * mp.e**(-t)
    a0 = 2 * t * (1 + mp.e**(-2 * t)) - 2 * (1 - mp.e**(-2 * t))
    return a0 / (2 * s**3), a1 / (2 * s**3)


def tridiag_yech_mp(m0, m1, rhs):
    n = len(rhs)
    d, u = [m0], [rhs[0]]
    for i in range(1, n):
        l = m1 / d[i - 1]
        d.append(m0 - l * m1)
        u.append(rhs[i] - l * u[i - 1])
    x = [mp.mpf(0)] * n
    x[-1] = u[-1] / d[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (u[i] - m1 * x[i + 1]) / d[i]
    return x


def optimal_mp(s, N):
    """Og'irliklar C_{b,1} va ||l||^2 lokal yadro orqali (mpmath)."""
    s = mp.mpf(s)
    h = mp.mpf(1) / N
    q = mp.e**(-s * h)
    k, kbar, dh = yadro_mp(s, h)
    m0, m1 = M_mp(s, N)
    c = h * (1 - q) / s
    alpha = tridiag_yech_mp(m0, m1, [kbar * c] * (N - 1))
    w = [mp.mpf(0)] * (N + 1)
    w[0], w[N] = dh, -dh
    for i in range(N - 1):
        w[i] += q * alpha[i]
        w[i + 1] += -(1 + q) * alpha[i]
        w[i + 2] += alpha[i]
    E2 = mp.quad(lambda r: (k(r) - kbar)**2, [0, h / 2, h])
    v = tridiag_yech_mp(m0, m1, [c] * (N - 1))
    bir = 1 - c * sum(v)                       # ||1 - P_N 1||^2
    norma2 = N * E2 + kbar**2 * bir
    return w, norma2, dict(kbar=kbar, E2=E2, bir=bir, dh=dh)


def hermit_mp(s, N):
    """To'liq Hermit--Bayes normasi lokal yadro orqali: ||(I - P_V) k_N||^2, V = S_N + span{p_j}."""
    s = mp.mpf(s)
    h = mp.mpf(1) / N
    k, kbar, dh = yadro_mp(s, h)
    _, norma2C, d = optimal_mp(s, N)
    Bc = h / (1 - mp.e**(-s * h)) - 1 / s
    dF = lambda r: (1 - mp.e**(-s * r)) / s
    F = lambda r: (mp.e**(-s * r) - 1 + s * r) / s**2
    p = lambda r: F(r) - Bc * dF(r)                 # L_j(f) = int p(b - xi) u(xi) dxi;  p = k' - d_h
    # ||1 - P_V 1||^2 -- V ning Gram matritsasi orqali (zich, tekshiruv uchun)
    q = mp.e**(-s * h)
    bL = lambda r: (mp.e**(-s * r) - q) / s       # b_i ning chap katakdagi qismi (r = x_{i+1} - x)
    bR = lambda r: (1 - mp.e**(-s * r)) / s       # o'ng katak (r = x_{i+2} - x)
    n = (N - 1) + N
    G = mp.matrix(n, n)
    g = mp.matrix(n, 1)
    Ibb = mp.quad(lambda r: bL(r)**2, [0, h]) + mp.quad(lambda r: bR(r)**2, [0, h])
    Ib1 = mp.quad(lambda r: bL(r) * bR(r), [0, h])
    Ipp = mp.quad(lambda r: p(r)**2, [0, h])
    IbLp = mp.quad(lambda r: bL(r) * p(r), [0, h])
    IbRp = mp.quad(lambda r: bR(r) * p(r), [0, h])
    for i in range(N - 1):
        G[i, i] = Ibb
        if i + 1 < N - 1:
            G[i, i + 1] = G[i + 1, i] = Ib1
        g[i] = h * (1 - q) / s
        # b_i: chap qismi j = i katakda, o'ng qismi j = i+1 katakda
        G[i, N - 1 + i] = G[N - 1 + i, i] = IbLp
        G[i, N - 1 + i + 1] = G[N - 1 + i + 1, i] = IbRp
    Ip = mp.quad(p, [0, h])
    for j in range(N):
        G[N - 1 + j, N - 1 + j] = Ipp
        g[N - 1 + j] = Ip
    sol = mp.lu_solve(G, g)
    birV = 1 - (g.T * sol)[0]
    ort = mp.quad(lambda r: (k(r) - kbar) * p(r), [0, h / 2, h])
    return norma2C - kbar**2 * (d["bir"] - birV), dict(ort=ort, birV=birV, bir=d["bir"])


# =============================================================================
# 2. double versiyasi (O(N), qatorlar bilan)
# =============================================================================
_F = [float(math.factorial(k)) for k in range(80)]


def _phi(m, y):
    """phi_m(y) = sum_{k>=0} (-y)^k / (k+m)!  (m = 1, 2, 3):
    phi_1 = (1-e^{-y})/y,  phi_2 = (e^{-y}-1+y)/y^2,  phi_3 = (1-e^{-y}-y+y^2/2)/y^3."""
    y = np.asarray(y, dtype=float)
    out = np.empty_like(y)
    kichik = np.abs(y) < 2.0
    yk = y[kichik]
    acc = np.zeros_like(yk)
    for k in range(0, 45):
        acc += (-yk)**k / _F[k + m]
    out[kichik] = acc
    yb = y[~kichik]
    em = np.expm1(-yb)                         # e^{-y} - 1
    if m == 1:
        out[~kichik] = -em / yb
    elif m == 2:
        out[~kichik] = (em + yb) / yb**2
    else:
        out[~kichik] = (-em - yb + yb**2 / 2) / yb**3
    return out


# c_n = B_{2n}/(2n)!:  d_h/h^2 = delta(t) = sum_{n>=1} c_n t^{2n-2},  kbar/h^3 = phibar(t) = sum_{n>=2} c_n t^{2n-3}
_BC = [float(mp.bernoulli(2 * n) / mp.factorial(2 * n)) for n in range(0, 31)]


def _delta(t):
    """d_h / h^2 = (t/2 coth(t/2) - 1)/t^2 = 1/12 - t^2/720 + t^4/30240 - ...  (|t| < 2: Bernulli qatori)."""
    if abs(t) < 2.0:
        return sum(_BC[n] * t**(2 * n - 2) for n in range(1, 31))
    return (t / 2 / math.tanh(t / 2) - 1) / t**2


# kbar/h^3 = phibar(t) = -t/720 + t^3/30240 - t^5/1209600 + ...: Teylor koeffitsiyentlari
# (_phibar_koef(force=True) ularni sympy bilan qayta hisoblaydi)
_PHIBAR = [0.0, -0.001388888888888889, 0.0, 3.306878306878307e-05, 0.0, -8.267195767195768e-07, 0.0,
           2.08767569878681e-08, 0.0, -5.284190138687493e-10, 0.0, 1.3382536530684679e-11, 0.0,
           -3.3896802963225827e-13, 0.0, 8.586062056277845e-15, 0.0, -2.174868698558062e-16, 0.0,
           5.5090028283602295e-18, 0.0, -1.3954464685812522e-19, 0.0, 3.534707039629467e-21]


def _phibar_koef(n=24, force=False):
    global _PHIBAR
    if _PHIBAR is None or force:
        import sympy as sp
        t, v = sp.symbols("t v")
        # kappa(v,t) = v^3 phi3(tv) - v^2/2 phi2(tv) + delta(t) v phi1(tv) ning qatorlari
        def phi(m, y):
            return sum((-y)**k / sp.factorial(k + m) for k in range(n + 2))
        x = t / 2
        Bn = [sp.bernoulli(2 * j) for j in range(n + 2)]
        delta = sum(4**j * Bn[j] * x**(2 * j) / sp.factorial(2 * j) for j in range(1, n + 2)) / t**2
        kap = v**3 * phi(3, t * v) - v**2 / 2 * phi(2, t * v) + sp.expand(delta) * v * phi(1, t * v)
        ser = sp.series(sp.integrate(sp.expand(kap), (v, 0, 1)), t, 0, n).removeO()
        _PHIBAR = [float(ser.coeff(t, j)) for j in range(n)]
    return _PHIBAR


def kappa_d(v, t):
    """k(hv)/h^3."""
    v = np.asarray(v, dtype=float)
    return v**3 * _phi(3, t * v) - v**2 / 2 * _phi(2, t * v) + _delta(t) * v * _phi(1, t * v)


_GL = np.polynomial.legendre.leggauss(48)
_GL24 = np.polynomial.legendre.leggauss(24)


def phibar_d(t):
    """kbar/h^3 = -t/720 + t^3/30240 - ...  |t| < 2: Bernulli qatori (qisqarishsiz);
    |t| >= 2: aniq ayniyat kbar/h^3 = (d_h/h^2 - 1/12)/t (katakda f = (x-a)^2/2 olinsa
    D_sigma f = sigma va sigma h kbar = h d_h - h^3/12)."""
    if abs(t) < 2.0:
        return sum(_BC[n] * t**(2 * n - 3) for n in range(2, 31))
    return (_delta(t) - 1.0 / 12) / t


def _E2(t, pb):
    """int_0^1 (kappa(v,t) - phibar)^2 dv.  t > 8 da kappa v ~ 1/t atrofida tez o'zgaradi:
    [0, 1] geometrik bo'laklarga bo'linadi (har birida 24 nuqtali Gauss--Lejandr)."""
    if t <= 8:
        x, gw = _GL
        v = (x + 1) / 2
        return float(np.sum(gw / 2 * (kappa_d(v, t) - pb)**2))
    nuq = [0.0]
    k = 1.0 / t
    while k < 1.0:
        nuq.append(k)
        k *= 2.0
    nuq.append(1.0)
    x, gw = _GL24
    jami = 0.0
    for a, b in zip(nuq[:-1], nuq[1:]):
        v = a + (b - a) * (x + 1) / 2
        jami += (b - a) / 2 * float(np.sum(gw * (kappa_d(v, t) - pb)**2))
    return jami


def M_d(t):
    """M / h^3 = tridiag(m1, m0, m1):  m1 = a1/(2t^3), m0 = a0/(2t^3) -- qatorlar bilan."""
    if abs(t) < 2.0:
        # a1/(2t^3) = sum_k c1_k t^k, a0/(2t^3) = sum_k c0_k t^k  (koeffitsiyentlar e^{-t} qatoridan)
        m1 = 0.0
        m0 = 0.0
        for n in range(3, 58):
            # 1 - e^{-2t} - 2t e^{-t}:  t^n koeff. = -(-2)^n/n! - 2 (-1)^{n-1}/(n-1)!
            c1 = -(-2.0)**n / _F[n] - 2 * (-1.0)**(n - 1) / _F[n - 1]
            # 2t(1 + e^{-2t}) - 2(1 - e^{-2t}):  t^n koeff. = 2 (-2)^{n-1}/(n-1)! + 2 (-2)^n / n!
            c0 = 2 * (-2.0)**(n - 1) / _F[n - 1] + 2 * (-2.0)**n / _F[n]
            m1 += c1 * t**(n - 3) / 2
            m0 += c0 * t**(n - 3) / 2
        return m0, m1
    e1, e2 = math.expm1(-t), math.expm1(-2 * t)
    a1 = -e2 - 2 * t * math.exp(-t)
    a0 = 2 * t * (1 + math.exp(-2 * t)) + 2 * e2
    return a0 / (2 * t**3), a1 / (2 * t**3)


def optimal_d(s, N):
    """Og'irliklar C_{b,1}, ||l||^2 va qo'shimcha kattaliklar -- to'liq double, O(N).
    sigma < 0: akslantirish x -> 1 - x:  w_j(sigma) = -w_{N-j}(|sigma|),  ||l_sigma|| = ||l_{|sigma|}||
    (manfiy t da k ning tarkibida e^{|t| v} hadlar qisqaradi, shuning uchun bevosita hisoblanmaydi)."""
    if s < 0:
        w, n2, d = optimal_d(-s, N)
        d = dict(d, aks=True)
        return -w[::-1].copy(), n2, d
    h = 1.0 / N
    t = s * h
    q = math.exp(-t)
    dh = h**2 * _delta(t)
    pb = phibar_d(t)                                  # kbar / h^3
    m0, m1 = M_d(t)                                   # M / h^3
    c = h * float(_phi(1, np.array([t]))[0])          # (1 - q)/sigma / h^0 * ... : int b_i = h * (1-q)/sigma = h^2 phi_1(t)
    c = h * c                                         # = h^2 phi_1(t)
    ab = np.zeros((3, N - 1))
    ab[0, 1:] = m1
    ab[1, :] = m0
    ab[2, :-1] = m1
    yech = solve_banded((1, 1), ab, np.ones(N - 1))  # (M/h^3)^{-1} 1
    alpha = (h**3 * pb) * c / h**3 * yech             # M alpha = kbar c 1
    w = np.zeros(N + 1)
    w[0], w[-1] = dh, -dh
    w[:-2] += q * alpha
    w[1:-1] += -(1 + q) * alpha
    w[2:] += alpha
    E2 = _E2(t, pb)                                               # int_0^1 (kappa - phibar)^2 dv
    bir = 1.0 - c * c / h**3 * float(np.sum(yech))                # ||1 - P_N 1||^2
    norma2 = h**6 * (E2 + pb**2 * bir)
    return w, norma2, dict(phibar=pb, E2=E2, bir=bir)
