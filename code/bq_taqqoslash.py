"""
bq_taqqoslash.py -- Bayes kvadraturasini ikki usulda hisoblash va taqqoslash
============================================================================
Model (maqola, (3.2)):  f(x) = th1 + th2 x + th3 e^{-sigma x} + s g(x),   Cov g = -G_3(x-y),
kuzatuvlar: f(x_b) (trapetsiya T_N orqali) va f'(x_b), b = 0..N,  x_b = b/N.

KLASSIK usul (oddiy Bayes kvadraturasi dasturi qanday ishlasa, shunday):
    * (N+3)x(N+3) zich kriging matritsasi quriladi va LU bilan yechiladi      -- O(N^3)
    * dispersiya: Var = k(I,I) - r^T w - mu^T b  (zich yig'indilar)          -- O(N^2)
    * s ni baholash: E^T ning nol fazosi (SVD), M = Z^T G Z, zich yechish     -- O(N^3)
    * ikkilangan (double) aniqlik, numpy/scipy.

OPTIMALLASHTIRILGAN usul (maqoladagi natijalar):
    * og'irliklar C_{b,1} -- [HP] Teorema 3 oshkor formulasi                  -- O(N)
    * ||l||^2 = K0 - sum C F1 - B H1 (Teorema 1(c)), yig'indilar O(N) da        -- O(N)
      (bu ikkalasi ma'lumotga bog'liq emas: bir marta hisoblanadi, kerakli
       xonalar soni ~ 20 + 7 log10 N, mpmath)
    * s ni baholash: eksponensial kontrastlar + uch diagonalli M (Teorema 2),
      Tomas algoritmi, double                                                 -- O(N)
"""
import time
import math
import numpy as np
import scipy.linalg as sla
import mpmath as mp

import sigma_tahlil as st
import lokal_yadro as ly

# =============================================================================
# 0. Yadrolar (double, kichik argumentlarda qatorlar -- ikkala usul uchun bir xil)
# =============================================================================
_FAKT = [float(math.factorial(k)) for k in range(90)]


def _qoldiq(y, m):
    """sum_{k >= m, k = m (mod 2)} y^k / k!  (sinh/cosh ning qoldig'i), turg'un."""
    y = np.asarray(y, dtype=float)
    out = np.empty_like(y)
    kichik = np.abs(y) < 2.0
    yk = y[kichik]
    acc = np.zeros_like(yk)
    for k in range(m, m + 50, 2):
        acc += yk**k / _FAKT[k]
    out[kichik] = acc
    yb = y[~kichik]
    if m == 3:
        out[~kichik] = np.sinh(yb) - yb
    elif m == 5:
        out[~kichik] = np.sinh(yb) - yb - yb**3 / 6
    elif m == 4:
        out[~kichik] = np.cosh(yb) - 1 - yb**2 / 2
    elif m == 6:
        out[~kichik] = np.cosh(yb) - 1 - yb**2 / 2 - yb**4 / 24
    elif m == 7:
        out[~kichik] = np.sinh(yb) - yb - yb**3 / 6 - yb**5 / 120
    return out


def G2d(x, s):
    x = np.asarray(x, dtype=float)
    return np.sign(x) * _qoldiq(s * x, 3) / (2 * s**3)


def G3d(x, s):
    x = np.asarray(x, dtype=float)
    return np.sign(x) * _qoldiq(s * x, 5) / (2 * s**5)


def dG3d(x, s):
    x = np.asarray(x, dtype=float)
    return np.sign(x) * _qoldiq(s * x, 4) / (2 * s**4)


def Phi1d(t, s):
    return _qoldiq(s * np.asarray(t, dtype=float), 6) / (2 * s**6)


def Phi2d(t, s):
    return _qoldiq(s * np.asarray(t, dtype=float), 7) / (2 * s**7)


def trapetsiya_vazn(N):
    w = np.full(N + 1, 1.0 / N)
    w[0] = w[-1] = 0.5 / N
    return w


# =============================================================================
# 1. KLASSIK Bayes kvadraturasi (zich, double)
# =============================================================================
def klassik_bq(fqiymat, dfqiymat, N, s, kond=False):
    """fqiymat, dfqiymat -- tugunlardagi f va f' (numpy massivlar).
    Qaytaradi: lug'at (og'irliklar, baho, dispersiya, s_hat, std, vaqtlar, shartlanganlik)."""
    t0 = time.perf_counter()
    h = 1.0 / N
    x = h * np.arange(N + 1)
    c0 = trapetsiya_vazn(N)
    d = h * np.arange(N + 1)                     # yadro faqat x_i - x_j ga bog'liq: Toeplitz qurish
    G = sla.toeplitz(G2d(d, s))                                       # Cov(g'(x_b), g'(x_g))
    dG = sla.toeplitz(dG3d(d, s), -dG3d(d, s))                        # G_3'(x_b - x_g) (toq funksiya)
    F1 = G3d(1 - x, s) - G3d(x, s) + dG @ c0                          # Cov(R_0(g), g'(x_b))
    E = np.column_stack([np.ones(N + 1), np.exp(-s * x)])
    H1 = (c0 @ np.exp(-s * x)) / s + (math.exp(-s) - 1) / s**2
    K0 = (-(c0 @ sla.toeplitz(G3d(d, s)) @ c0) + 2 * c0 @ (Phi1d(x, s) + Phi1d(1 - x, s)) - 2 * Phi2d(1.0, s))
    t1 = time.perf_counter()
    # --- kriging tizimi (4.3) -------------------------------------------------------
    A = np.zeros((N + 3, N + 3))
    A[:N + 1, :N + 1] = G
    A[:N + 1, N + 1:] = E
    A[N + 1:, :N + 1] = E.T
    r = np.concatenate([F1, [0.0, H1]])
    sol = np.linalg.solve(A, r)
    w, mu = sol[:N + 1], sol[N + 1:]
    t2 = time.perf_counter()
    disp = K0 - w @ F1 - mu[1] * H1                                   # (4.4): ||l||^2 = Var / s^2
    I = c0 @ fqiymat + w @ dfqiymat
    # --- s ni baholash (REML): ortonormal kontrastlar, zich ---------------------------
    Z = sla.null_space(E.T)                                           # (N+1) x (N-1), SVD
    M = Z.T @ G @ Z
    z = Z.T @ dfqiymat
    s2 = z @ np.linalg.solve(M, z) / (N - 1)
    t3 = time.perf_counter()
    std = math.sqrt(s2 * disp) if disp > 0 else float("nan")
    return dict(w=w, I=I, norma2=disp, s_hat=math.sqrt(s2), std=std,
                kond_A=np.linalg.cond(A) if (kond and N <= 2048) else float("nan"),
                kond_M=np.linalg.cond(M) if (kond and N <= 2048) else float("nan"),
                t_qurish=t1 - t0, t_yechish=t2 - t1, t_reml=t3 - t2, t_jami=t3 - t0)


def klassik_bq_mp(fqiymat, dfqiymat, N, s, dps=40):
    """Xuddi shu zich tizim, lekin 40 xonali arifmetikada (aniq, ammo sekin)."""
    with mp.workdps(dps):
        t0 = time.perf_counter()
        s_ = mp.mpf(s)
        h = mp.mpf(1) / N
        X = [h * b for b in range(N + 1)]
        c0 = [st.C0(b, N) for b in range(N + 1)]
        g2 = [st.G2(h * d, s_) for d in range(N + 1)]
        dg = [st.dG3(h * d, s_) for d in range(N + 1)]
        A = mp.matrix(N + 3, N + 3)
        r = mp.matrix(N + 3, 1)
        for i in range(N + 1):
            for j in range(N + 1):
                A[i, j] = g2[abs(i - j)]
            A[i, N + 1] = A[N + 1, i] = 1
            A[i, N + 2] = A[N + 2, i] = mp.e**(-s_ * X[i])
            r[i] = (st.G3(1 - X[i], s_) - st.G3(X[i], s_)
                    + sum(c0[g] * (dg[i - g] if i >= g else -dg[g - i]) for g in range(N + 1)))
        r[N + 2] = st.parametrlar(s_, N)["H1"]
        sol = mp.lu_solve(A, r)
        t1 = time.perf_counter()
        w = np.array([float(sol[i]) for i in range(N + 1)])
        I = trapetsiya_vazn(N) @ fqiymat + w @ dfqiymat
    return dict(w=w, I=I, t_jami=t1 - t0)


# =============================================================================
# 2. OPTIMALLASHTIRILGAN usul
# =============================================================================
def _dps_kerak(N, s):
    return int(20 + 7 * math.log10(max(N, 2))) + max(0, int(-8 * math.log10(abs(s))))


def norma2_ON(s, N, C, Pr):
    """||l||^2 = K0 - sum_b C_b F1(hb) - B H1 -- barcha yig'indilar O(N) amalda.
    C -- [HP] Teorema 3 koeffitsiyentlari (mpmath), Pr -- st.parametrlar."""
    s = mp.mpf(s)
    h = mp.mpf(1) / N
    g3 = [st.G3(h * d, s) for d in range(N + 1)]
    dg = [st.dG3(h * d, s) for d in range(N + 1)]
    # P(n) = sum_{d=1}^{n} G3'(hd)  =>  sum_{g} C0_g G3'(h(b-g)) = h (P(b) - P(N-b)) - h/2 (G3'(hb) - G3'(h(N-b)))
    P = [mp.mpf(0)]
    for d in range(1, N + 1):
        P.append(P[-1] + dg[d])
    F1 = [st.G3(1 - h * b, s) - st.G3(h * b, s) + h * (P[b] - P[N - b]) - h / 2 * (dg[b] - dg[N - b])
          for b in range(N + 1)]
    # sum_{i,j} C0_i C0_j G3(h(i-j)) = 2 sum_{d>=1} c(d) G3(hd),  c(d) = h^2 (N-d) (d<N),  c(N) = h^2/4
    S2 = 2 * (h**2 * sum((N - d) * g3[d] for d in range(1, N)) + h**2 / 4 * g3[N])
    S1 = h * sum(st.Phi1(h * i, s) + st.Phi1(1 - h * i, s) for i in range(1, N)) \
        + h / 2 * 2 * (st.Phi1(0, s) + st.Phi1(1, s))
    K0 = -S2 + 2 * S1 - 2 * st.Phi2(1, s)
    # B: (5.1) ning b = 0 va b = N satrlari ayirmasidan
    G2s = [st.G2(h * d, s) for d in range(N + 1)]
    B = (F1[0] - F1[N] - sum(C[g] * (G2s[g] - G2s[N - g]) for g in range(N + 1))) / (1 - mp.e**(-s))
    return K0 - sum(C[b] * F1[b] for b in range(N + 1)) - B * Pr["H1"]


_kesh = {}


def tayyorlash(N, s):
    """Ma'lumotga bog'liq bo'lmagan qism: C_{b,1}, ||l||, uch diagonalli M.
    Lokal xato yadrosi algoritmi (lokal_yadro.optimal_d): to'liq double, O(N). Natija keshlanadi."""
    k = (N, float(s))
    if k in _kesh:
        return _kesh[k]
    t0 = time.perf_counter()
    Cf, n2, _ = ly.optimal_d(float(s), N)
    t1 = time.perf_counter()
    tt = s / N
    mt0, mt1 = ly.M_d(tt)                        # M / h^3 (qatorlar bilan, qisqarishsiz)
    h3 = (1.0 / N)**3
    d = dict(C=Cf, norma=math.sqrt(n2), e=math.exp(-tt), m0=mt0 * h3, m1=mt1 * h3, t_tayyor=t1 - t0)
    _kesh[k] = d
    return d


def tomas(m0, m1, z):
    """tridiag(m1, m0, m1) u = z ni yechib, z^T u ni qaytaradi (LDL^T, O(N))."""
    n = len(z)
    dd = np.empty(n)
    u = np.empty(n)
    dd[0], u[0] = m0, z[0]
    for i in range(1, n):
        l = m1 / dd[i - 1]
        dd[i] = m0 - l * m1
        u[i] = z[i] - l * u[i - 1]
    return float(np.sum(u * u / dd))


def optimal_bq(fqiymat, dfqiymat, N, s):
    """sigma < 0: akslantirish x -> 1 - x (f~_j = f_{N-j}, f~'_j = -f'_{N-j}), so'ng |sigma| bilan hisoblanadi;
    I_hat va s_hat o'zgarmaydi, kontrastlarda e^{|sigma| h} ko'paytuvchilar paydo bo'lmaydi."""
    if s < 0:
        r = optimal_bq(np.asarray(fqiymat)[::-1], -np.asarray(dfqiymat)[::-1], N, -s)
        return dict(r, w=-r["w"][::-1])
    T = tayyorlash(N, s)
    t0 = time.perf_counter()
    I = trapetsiya_vazn(N) @ fqiymat + T["C"] @ dfqiymat
    e = T["e"]
    z = dfqiymat[2:] - (1 + e) * dfqiymat[1:-1] + e * dfqiymat[:-2]      # (5.1) kontrastlar
    s2 = tomas(T["m0"], T["m1"], z) / (N - 1)                            # (5.6)
    t1 = time.perf_counter()
    return dict(w=T["C"], I=I, norma2=T["norma"]**2, s_hat=math.sqrt(s2), std=math.sqrt(s2) * T["norma"],
                kond_M=(T["m0"] + 2 * abs(T["m1"])) / (T["m0"] - 2 * abs(T["m1"])),
                t_tayyor=T["t_tayyor"], t_malumot=t1 - t0, t_jami=T["t_tayyor"] + (t1 - t0))


# =============================================================================
# 3. Etalon (yuqori aniqlik)
# =============================================================================
def etalon(N, s, dps=60):
    with mp.workdps(dps):
        C, Pr = st._koeff_yopiq(mp.mpf(s), N, "moduli<1")
        n2 = norma2_ON(s, N, C, Pr)
        return np.array([float(c) for c in C]), C, n2
