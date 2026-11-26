"""
bayes_bq.py -- W_2^{(3,2)} optimal kvadratura formulasining Bayes talqini uchun yordamchi modul
=============================================================================================
Model:  f(x) = th1 + th2 x + th3 e^{-sigma x} + s g(x),   Cov g = k(x,y) = -G_3(x-y)  (umumlashgan).

Asosiy funksiyalar:
    kriging_umumiy(s, N)        -- kriging tizimini "umumiy GP kodi" bilan (sympy hosilalari + mp.quad) qurish va yechish
    chekli_tau(s, N, tau)       -- th ~ N(0, tau^2 I) apriori taqsimotda aposterior o'rta qiymat og'irliklari va dispersiya
    M_uchdiag(s, N)             -- Z^T G Z = (1/(2 s^3)) tridiag(a1, a0, a1)  (Teorema: REML O(N))
    reml(y, s, N)               -- (shat^2, logdet, L(sigma)) -- O(N) amal
    sigma_reml(y, N)            -- REML bo'yicha sigma
    hermit_toliq(s, N)          -- to'liq Hermit--Bayes kvadraturasi (f va f' og'irliklari optimal)
Kerakli kutubxonalar: mpmath, sympy.
"""
import mpmath as mp
import sympy as sp
import sigma_tahlil as st

mp.mp.dps = 40


# =============================================================================
# 1. Umumiy GP kodi: kovariatsiyalar yadroning o'zidan (sympy) olinadi
# =============================================================================
_X, _Y, _S = sp.symbols("x y s", real=True)
_k_plus = -(sp.sinh(_S * (_X - _Y)) - _S * (_X - _Y) - (_S * (_X - _Y))**3 / 6) / (2 * _S**5)   # x > y
_k_minus = _k_plus.subs({_X: _Y, _Y: _X}, simultaneous=True)                                 # x < y
_kxy = (sp.lambdify((_X, _Y, _S), sp.diff(_k_plus, _X, _Y), "mpmath"),
        sp.lambdify((_X, _Y, _S), sp.diff(_k_minus, _X, _Y), "mpmath"))
_ky = (sp.lambdify((_X, _Y, _S), sp.diff(_k_plus, _Y), "mpmath"),
       sp.lambdify((_X, _Y, _S), sp.diff(_k_minus, _Y), "mpmath"))
_k = (sp.lambdify((_X, _Y, _S), _k_plus, "mpmath"), sp.lambdify((_X, _Y, _S), _k_minus, "mpmath"))


def k_fn(x, y, s):
    return _k[0](x, y, s) if x >= y else _k[1](x, y, s)


def k_y(x, y, s):
    """d k / d y"""
    return _ky[0](x, y, s) if x >= y else _ky[1](x, y, s)


def k_xy(x, y, s):
    """d^2 k / dx dy = Cov(g'(x), g'(y))"""
    return _kxy[0](x, y, s) if x >= y else _kxy[1](x, y, s)


def kriging_umumiy(s, N):
    """Universal kriging: R_0(f) = int f - T_N(f) ni y = f'(x_b) bo'yicha bashorat qilish.
    Kovariatsiyalar yadrodan sonli integrallash bilan olinadi (maqola formulalari ishlatilmaydi).
    Qaytaradi: w (og'irliklar), mu (Lagranj ko'paytuvchilari), dispersiya (s = 1 da)."""
    s = mp.mpf(s)
    h = mp.mpf(1) / N
    X = [h * b for b in range(N + 1)]
    C0 = [st.C0(b, N) for b in range(N + 1)]
    n = N + 3
    A = mp.matrix(n, n)
    r = mp.matrix(n, 1)
    for i in range(N + 1):
        for j in range(N + 1):
            A[i, j] = k_xy(X[i], X[j], s)
        # siljimaslik: y_b = th2 - sigma th3 e^{-sigma x_b} + s g'(x_b)
        A[i, N + 1] = A[N + 1, i] = 1
        A[i, N + 2] = A[N + 2, i] = mp.e**(-s * X[i])
        # Cov(R_0(g), g'(x_i)) = int_0^1 k_y(x, x_i) dx - sum C0 k_y(x_g, x_i)
        pts = [0, X[i], 1] if 0 < i < N else [0, 1]
        r[i] = mp.quad(lambda t: k_y(t, X[i], s), pts) - sum(C0[g] * k_y(X[g], X[i], s) for g in range(N + 1))
    # E R_0(f) = th3 (ell_0, e^{-sigma x});   sum w (-sigma e^{-sigma x_b}) = (ell_0, e^{-sigma x})
    l0e = mp.quad(lambda t: mp.e**(-s * t), [0, 1]) - sum(C0[b] * mp.e**(-s * X[b]) for b in range(N + 1))
    r[N + 1] = 0
    r[N + 2] = -l0e / s
    sol = mp.lu_solve(A, r)
    w = [sol[i] for i in range(N + 1)]
    mu = (sol[N + 1], sol[N + 2])
    # Var R_0(g) = (ell_0 x ell_0, k)
    K0 = (mp.quad(lambda u: mp.quad(lambda t: k_fn(t, u, s), [0, u, 1]), [0, 1])
          - 2 * sum(C0[b] * mp.quad(lambda t: k_fn(t, X[b], s), ([0, X[b], 1] if 0 < b < N else [0, 1]))
                    for b in range(N + 1))
          + sum(C0[a] * C0[b] * k_fn(X[a], X[b], s) for a in range(N + 1) for b in range(N + 1)))
    disp = K0 - sum(w[i] * r[i] for i in range(N + 1)) - mu[1] * r[N + 2]
    return w, mu, disp


def chekli_tau(s, N, tau):
    """Katta tau da tau^2 H H^T qo'shiluvchisi tufayli yo'qoladigan raqamlar uchun aniqlik oshiriladi."""
    with mp.workdps(mp.mp.dps + 50):
        c, disp, musbat = _chekli_tau(s, N, tau)
        c = [+v for v in c]
        disp = +disp
    return c, disp, musbat


def chekli_tau_g0(s, N, tau, dps=None, gnuqta=16):
    """Teorema 1(d): g = g0 = int_0^x F_sigma(x - xi) dW(xi), theta ~ N(0, tau^2 I), s = 1.
    K = Cov(Lambda(g0)), Lambda = (f'(x_0..x_N), T_N(f), I(f)), K_ij = int_0^1 K_i K_j dxi,
    K_lambda(xi) = lambda(F((. - xi)_+)). Har bir katakda gnuqta nuqtali Gauss--Lejandr (integrandlar katak ichida silliq).
    Qaytaradi: aposterior dispersiya (s = 1)."""
    if dps is None:
        dps = 40 + int(4 * mp.log10(tau)) + 20
    with mp.workdps(dps):
        s = mp.mpf(s)
        tau = mp.mpf(tau)
        h = mp.mpf(1) / N
        X = [h * b for b in range(N + 1)]
        C0 = [st.C0(b, N) for b in range(N + 1)]
        F = lambda r: (mp.e**(-s * r) - 1 + s * r) / s**2 if r > 0 else mp.mpf(0)
        dF = lambda r: (1 - mp.e**(-s * r)) / s if r > 0 else mp.mpf(0)
        A = lambda r: (1 - mp.e**(-s * r) - s * r + (s * r)**2 / 2) / s**3
        n = N + 3
        K = mp.matrix(n, n)
        gx, gw = mp.gauss_quadrature(gnuqta, "legendre")
        for j in range(N):
            for k in range(gnuqta):
                xi = X[j] + (1 + gx[k]) * h / 2
                ker = [dF(X[b] - xi) for b in range(N + 1)]
                ker.append(sum(C0[b] * F(X[b] - xi) for b in range(N + 1)))
                ker.append(A(1 - xi))
                for a_ in range(n):
                    for b_ in range(a_, n):
                        K[a_, b_] += gw[k] * h / 2 * ker[a_] * ker[b_]
        for a_ in range(n):
            for b_ in range(a_):
                K[a_, b_] = K[b_, a_]
        H = mp.matrix(n, 3)
        for i in range(N + 1):
            H[i, 1] = 1
            H[i, 2] = -s * mp.e**(-s * X[i])
        H[N + 1, 0] = 1
        H[N + 1, 1] = mp.mpf(1) / 2
        H[N + 1, 2] = sum(C0[b] * mp.e**(-s * X[b]) for b in range(N + 1))
        H[N + 2, 0] = 1
        H[N + 2, 1] = mp.mpf(1) / 2
        H[N + 2, 2] = (1 - mp.e**(-s)) / s
        Sg = K + tau**2 * H * H.T
        Sdd = Sg[0:N + 2, 0:N + 2]
        SdI = Sg[0:N + 2, N + 2]
        c = mp.lu_solve(Sdd, SdI)
        return +(Sg[N + 2, N + 2] - (SdI.T * c)[0])


def _chekli_tau(s, N, tau):
    """th ~ N(0, tau^2 I), s = 1.  Ma'lumot d = (f'(x_0..x_N), T_N(f)),  maqsad I(f).
    Formal kovariatsiya matritsasi K (k = -G_3 bilan) + tau^2 H H^T.
    Qaytaradi: c (N+2 ta og'irlik: hosilalar va T_N oldidagi), aposterior dispersiya, eng kichik xos son belgisi."""
    s = mp.mpf(s)
    tau = mp.mpf(tau)
    h = mp.mpf(1) / N
    X = [h * b for b in range(N + 1)]
    C0 = [st.C0(b, N) for b in range(N + 1)]
    n = N + 3                                  # 0..N: hosilalar, N+1: T_N, N+2: I
    K = mp.matrix(n, n)
    for i in range(N + 1):
        for j in range(N + 1):
            K[i, j] = st.G2(X[i] - X[j], s)
        K[i, N + 1] = K[N + 1, i] = -sum(C0[g] * st.dG3(X[i] - X[g], s) for g in range(N + 1))
        K[i, N + 2] = K[N + 2, i] = st.G3(1 - X[i], s) - st.G3(X[i], s)
    K[N + 1, N + 1] = -sum(C0[a] * C0[b] * st.G3(X[a] - X[b], s) for a in range(N + 1) for b in range(N + 1))
    K[N + 1, N + 2] = K[N + 2, N + 1] = -sum(C0[b] * (st.Phi1(X[b], s) + st.Phi1(1 - X[b], s)) for b in range(N + 1))
    K[N + 2, N + 2] = -2 * st.Phi2(1, s)
    H = mp.matrix(n, 3)
    for i in range(N + 1):
        H[i, 1] = 1
        H[i, 2] = -s * mp.e**(-s * X[i])
    H[N + 1, 0] = 1
    H[N + 1, 1] = mp.mpf(1) / 2
    H[N + 1, 2] = sum(C0[b] * mp.e**(-s * X[b]) for b in range(N + 1))
    H[N + 2, 0] = 1
    H[N + 2, 1] = mp.mpf(1) / 2
    H[N + 2, 2] = (1 - mp.e**(-s)) / s
    Sg = K + tau**2 * H * H.T
    Sdd = Sg[0:N + 2, 0:N + 2]
    SdI = Sg[0:N + 2, N + 2]
    c = mp.lu_solve(Sdd, SdI)
    disp = Sg[N + 2, N + 2] - (SdI.T * c)[0]
    try:
        mp.cholesky(Sg)
        musbat = True
    except Exception:
        musbat = False
    return [c[i] for i in range(N + 2)], disp, musbat


# =============================================================================
# 2. REML: Z^T G Z uch diagonalli Toeplitz matritsa
# =============================================================================
def kontrast(y, s, N):
    """z_i = y_{i+2} - (1 + e^{-sigma h}) y_{i+1} + e^{-sigma h} y_i,  i = 0..N-2  (1 va e^{-sigma h b} ni yo'qotadi)."""
    e = mp.e**(-mp.mpf(s) / N)
    return [y[i + 2] - (1 + e) * y[i + 1] + e * y[i] for i in range(N - 1)]


def M_uchdiag(s, N):
    """(m0, m1):  Z^T G Z = tridiag(m1, m0, m1),  m1 = a1/(2 s^3), m0 = a0/(2 s^3),
    a1 = 1 - e^{-2t} - 2t e^{-t},  a0 = 2t(1 + e^{-2t}) - 2(1 - e^{-2t}),  t = sigma h."""
    s = mp.mpf(s)
    t = s / N
    a1 = 1 - mp.e**(-2 * t) - 2 * t * mp.e**(-t)
    a0 = 2 * t * (1 + mp.e**(-2 * t)) - 2 * (1 - mp.e**(-2 * t))
    return a0 / (2 * s**3), a1 / (2 * s**3)


def M_zich(s, N):
    """Z^T G Z ni ta'rif bo'yicha (zich matritsa, tekshiruv uchun)."""
    s = mp.mpf(s)
    h = mp.mpf(1) / N
    e = mp.e**(-s * h)
    G = mp.matrix(N + 1, N + 1)
    for i in range(N + 1):
        for j in range(N + 1):
            G[i, j] = st.G2(h * (i - j), s)
    Z = mp.matrix(N + 1, N - 1)
    for i in range(N - 1):
        Z[i, i], Z[i + 1, i], Z[i + 2, i] = e, -(1 + e), 1
    return Z.T * G * Z


def logdet_yopiq(s, N):
    """log det(Z^T G Z) = (N-1) log(m1/|lam1|) + log((1 - lam1^{2N})/(1 - lam1^2))."""
    m0, m1 = M_uchdiag(s, N)
    r = m0 / m1                                  # = -(lam1 + 1/lam1) > 2
    lam = -(r - mp.sqrt(r**2 - 4)) / 2           # -1 < lam1 < 0
    return (N - 1) * mp.log(m1 / abs(lam)) + mp.log((1 - lam**(2 * N)) / (1 - lam**2)), lam


def reml(y, s, N):
    """O(N): shat^2(sigma), log det, profil REML funksiyasi L(sigma)."""
    with mp.workdps(st._dps(s)):
        z = kontrast(y, s, N)
        m0, m1 = M_uchdiag(s, N)
        n = N - 1
        # LDL^T (Tomas algoritmi)
        d = [m0]
        u = [z[0]]
        for i in range(1, n):
            l = m1 / d[i - 1]
            d.append(m0 - l * m1)
            u.append(z[i] - l * u[i - 1])
        q = sum(u[i]**2 / d[i] for i in range(n))
        ld = sum(mp.log(di) for di in d)
        s2 = q / n
        return +s2, +ld, +(-mp.mpf(n) / 2 * mp.log(s2) - ld / 2)


def reml_zich(y, s, N):
    """Xuddi shu kattaliklar zich matritsa orqali, O(N^3) (tekshiruv uchun)."""
    M = M_zich(s, N)
    z = mp.matrix(kontrast(y, s, N))
    q = (z.T * mp.lu_solve(M, z))[0]
    return q / (N - 1), mp.log(mp.det(M))


def sigma_reml(y, N, tor=None):
    """REML bo'yicha sigma: avval to'rda, so'ng oltin kesim bilan aniqlashtiriladi."""
    if tor is None:
        tor = [mp.mpf(v) / 4 for v in range(-160, 161) if v != 0]
    L = [reml(y, s, N)[2] for s in tor]
    i = max(range(len(tor)), key=lambda j: L[j])
    chegara = i in (0, len(tor) - 1)
    a, b = tor[max(i - 1, 0)], tor[min(i + 1, len(tor) - 1)]
    if a < 0 < b:                                 # sigma = 0 atrofida: nolni chetlab o'tamiz
        return tor[i], L[i], chegara
    g = (mp.sqrt(5) - 1) / 2
    f = lambda s: reml(y, s, N)[2]
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(60):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
        if abs(b - a) < mp.mpf(10)**-12:
            break
    s = (a + b) / 2
    return s, f(s), chegara


# =============================================================================
# 3. To'liq Hermit--Bayes kvadraturasi (f va f' og'irliklari birgalikda optimal)
# =============================================================================
def hermit_toliq(s, N):
    """int f ~ sum A_b f(x_b) + sum B_b f'(x_b), ikkala og'irlik ham W_2^{(3,2)} da optimal.
    Qaytaradi: A, B, ||ell||^2."""
    s = mp.mpf(s)
    h = mp.mpf(1) / N
    X = [h * b for b in range(N + 1)]
    m = N + 1
    n = 2 * m + 3
    K = mp.matrix(n, n)
    r = mp.matrix(n, 1)
    for i in range(m):
        for j in range(m):
            K[i, j] = -st.G3(X[i] - X[j], s)                # Cov(g(x_i), g(x_j))
            K[i, m + j] = st.dG3(X[i] - X[j], s)            # Cov(g(x_i), g'(x_j)) = d_y k
            K[m + j, i] = K[i, m + j]
            K[m + i, m + j] = st.G2(X[i] - X[j], s)         # Cov(g'(x_i), g'(x_j))
        r[i] = -(st.Phi1(X[i], s) + st.Phi1(1 - X[i], s))   # Cov(g(x_i), int g)
        r[m + i] = st.G3(1 - X[i], s) - st.G3(X[i], s)      # Cov(g'(x_i), int g)
        e = mp.e**(-s * X[i])
        K[i, 2 * m] = K[2 * m, i] = 1
        K[i, 2 * m + 1] = K[2 * m + 1, i] = X[i]
        K[i, 2 * m + 2] = K[2 * m + 2, i] = e
        K[m + i, 2 * m + 1] = K[2 * m + 1, m + i] = 1
        K[m + i, 2 * m + 2] = K[2 * m + 2, m + i] = -s * e
    r[2 * m] = 1
    r[2 * m + 1] = mp.mpf(1) / 2
    r[2 * m + 2] = (1 - mp.e**(-s)) / s
    sol = mp.lu_solve(K, r)
    A = [sol[i] for i in range(m)]
    B = [sol[m + i] for i in range(m)]
    norm2 = -2 * st.Phi2(1, s) - sum(sol[i] * r[i] for i in range(n))
    return A, B, norm2


# =============================================================================
# 4. Yordamchi: norma, W-norma, formula
# =============================================================================
def norma(s, N, C=None):
    """||ell||_{W*} (optimal koeffitsiyentlar uchun C = None)."""
    if C is None:
        C = st.koeff_yopiq(s, N)[0]
    return mp.sqrt(st.norma2(s, N, C))


def W_norma(F, s):
    """||f||_W = (int_0^1 (f''' + sigma f'')^2 dx)^{1/2};  F -- kvadratura.Funksiya(...) lug'ati."""
    x = sp.Symbol("x", real=True)
    e = F["ifoda"]
    u = sp.lambdify(x, sp.diff(e, x, 3) + sp.Float(str(s), 40) * sp.diff(e, x, 2), "mpmath")
    return mp.sqrt(mp.quad(lambda t: u(t)**2, mp.linspace(0, 1, 9)))
