"""
bayes_tajribalar.py -- "Trapetsiya formulasining Bayes tuzatmasi" maqolasining barcha jadval va rasmlari
======================================================================================================
    python bayes_tajribalar.py            # hammasi (taxminan 10-15 daqiqa)
    python bayes_tajribalar.py T1 T4      # faqat tanlangan tajribalar
Natijalar: ../tables/*.tex, ../figures/*.pdf, ../tables/natijalar.json
"""
import sys
import math
import os
import json
import time
import mpmath as mp
import numpy as np
import sympy as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sigma_tahlil as st
import kvadratura as kv
import bayes_bq as bq

mp.mp.dps = 40
ILDIZ = os.path.dirname(os.path.abspath(__file__))
TAB = os.path.join(ILDIZ, "..", "tables")
FIG = os.path.join(ILDIZ, "..", "figures")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
NAT = {}


def tex(v, n=2):
    """1.23e-5 -> $1.23\\cdot 10^{-5}$"""
    v = mp.mpf(v)
    if v == 0:
        return "$0$"
    e = int(mp.floor(mp.log10(abs(v))))
    m = v / mp.mpf(10)**e
    ms = mp.nstr(m, n, strip_zeros=False)
    if abs(float(ms)) >= 10:
        e += 1
        ms = mp.nstr(m / 10, n, strip_zeros=False)
    return f"${ms}\\cdot 10^{{{e}}}$"


def fx(v, n=4):
    return f"${float(v):.{n}f}$"


def yoz(nom, qatorlar):
    with open(os.path.join(TAB, nom), "w") as f:
        f.write("\n".join(qatorlar) + "\n")
    print("  ->", nom)


def norma_tez(s, N, C=None, qaytar_K0=False):
    """||ell||^2 (Lemma 1, [HP]) -- yadrolar faqat N+1 ta ayirmada hisoblanadi."""
    with mp.workdps(st._dps(s)):
        s = mp.mpf(s)
        h = mp.mpf(1) / N
        if C is None:
            C = st.koeff_yopiq(s, N)[0]
        g2 = [st.G2(h * d, s) for d in range(N + 1)]
        g3 = [st.G3(h * d, s) for d in range(N + 1)]
        dg = [st.dG3(h * d, s) for d in range(N + 1)]
        c0 = [st.C0(j, N) for j in range(N + 1)]
        F1 = []
        for b in range(N + 1):
            X = h * b
            F1.append(st.G3(1 - X, s) - st.G3(X, s)
                      + sum(c0[g] * (dg[b - g] if b >= g else -dg[g - b]) for g in range(N + 1)))
        t1 = sum(C[i] * C[j] * g2[abs(i - j)] for i in range(N + 1) for j in range(N + 1))
        t2 = sum(C[i] * F1[i] for i in range(N + 1))
        K0 = (-sum(c0[i] * c0[j] * g3[abs(i - j)] for i in range(N + 1) for j in range(N + 1))
              + 2 * sum(c0[i] * (st.Phi1(h * i, s) + st.Phi1(1 - h * i, s)) for i in range(N + 1))
              - 2 * st.Phi2(1, s))
        r = t1 - 2 * t2 + K0
        return (+r, +K0, [+v for v in F1]) if qaytar_K0 else +r


def tugun(F, N):
    h = mp.mpf(1) / N
    return [F["f"](h * b) for b in range(N + 1)], [F["df"](h * b) for b in range(N + 1)]


def Q_opt(F, N, s):
    return kv.optimal(F, N, s)


# =============================================================================
# T1. Teorema 1 ning sonli tekshiruvi: kriging = [HP] formulalari; tau -> cheksiz
# =============================================================================
def T1():
    print("T1: ekvivalentlik")
    q = []
    NAT["T1"] = []
    for s, N in [(1, 10), (0.5, 16), (-2, 6), (5, 8), (10, 12)]:
        w, mu, disp = bq.kriging_umumiy(s, N)
        C, Pr = st.koeff_yopiq(s, N)
        n2, K0, F1 = norma_tez(s, N, C, qaytar_K0=True)
        d1 = max(abs(w[i] - C[i]) for i in range(N + 1)) / max(abs(c) for c in C)
        d2 = abs(disp / n2 - 1)
        # ||ell||^2 = K0 - sum C F1 - B H1
        d3 = abs((K0 - sum(C[i] * F1[i] for i in range(N + 1)) - mu[1] * Pr["H1"]) / n2 - 1)
        q.append(f"${s}$ & {N} & {tex(d1, 2)} & {tex(n2, 8)} & {tex(d2, 2)} & {tex(d3, 2)} \\\\")
        NAT["T1"].append(dict(s=s, N=N, d1=float(d1), d2=float(d2), d3=float(d3)))
    yoz("tab_equiv.tex", q)
    s, N = 1, 8
    C, _ = st.koeff_yopiq(s, N)
    n2 = norma_tez(s, N, C)
    q = []
    NAT["T1tau"] = []
    for k in [1, 2, 3, 4, 6, 8]:
        c, disp, pd = bq.chekli_tau(s, N, mp.mpf(10)**k)
        dg0 = bq.chekli_tau_g0(s, N, mp.mpf(10)**k)
        a = max(abs(c[i] - C[i]) for i in range(N + 1))
        q.append(f"$10^{{{k}}}$ & {tex(a)} & {tex(abs(c[N + 1] - 1))} & {tex(abs(disp / n2 - 1))} & {tex(abs(dg0 / n2 - 1))} \\\\")
        NAT["T1tau"].append(dict(tau=k, a=float(a), b=float(abs(c[N + 1] - 1)), v=float(disp / n2 - 1), pd=pd,
                                 v_g0=float(dg0 / n2 - 1)))
    yoz("tab_tau.tex", q)


# =============================================================================
# T2. Narx va shartlanganlik: oshkor O(N) formula vs. zich kriging tizimi
# =============================================================================
def egar(s, N):
    """(N+3)x(N+3) tizim (5.1)-(5.3) [HP]: mpmath matritsa va o'ng tomon."""
    s = mp.mpf(s)
    h = mp.mpf(1) / N
    g2 = [st.G2(h * d, s) for d in range(N + 1)]
    dg = [st.dG3(h * d, s) for d in range(N + 1)]
    c0 = [st.C0(j, N) for j in range(N + 1)]
    A = mp.matrix(N + 3, N + 3)
    r = mp.matrix(N + 3, 1)
    for i in range(N + 1):
        for j in range(N + 1):
            A[i, j] = g2[abs(i - j)]
        e = mp.e**(-s * h * i)
        A[i, N + 1] = A[N + 1, i] = 1
        A[i, N + 2] = A[N + 2, i] = e
        r[i] = (st.G3(1 - h * i, s) - st.G3(h * i, s)
                + sum(c0[g] * (dg[i - g] if i >= g else -dg[g - i]) for g in range(N + 1)))
    r[N + 2] = st.parametrlar(s, N)["H1"]
    return A, r


def T2():
    print("T2: narx va shartlanganlik")
    s = 1
    q = []
    NAT["T2"] = []
    for N in [16, 32, 64, 128, 256, 512, 1024]:
        t = time.perf_counter()
        for _ in range(3):
            C, _ = st.koeff_yopiq(s, N)
        t_y = (time.perf_counter() - t) / 3
        A, r = egar(s, N)
        if N <= 256:
            t = time.perf_counter()
            X = mp.lu_solve(A, r)
            t_z = time.perf_counter() - t
            d_mp = max(abs(X[i] - C[i]) for i in range(N + 1)) / max(abs(c) for c in C)
        else:
            t_z, d_mp = None, None
        Af = np.array([[float(A[i, j]) for j in range(N + 3)] for i in range(N + 3)])
        rf = np.array([float(r[i]) for i in range(N + 3)])
        t = time.perf_counter()
        Xf = np.linalg.solve(Af, rf)
        t_d = time.perf_counter() - t
        kond = np.linalg.cond(Af)
        Cf = np.array([float(c) for c in C])
        d_d = np.max(np.abs(Xf[:N + 1] - Cf)) / np.max(np.abs(Cf))
        # kontrast koordinatalarida: uch diagonalli M
        m0, m1 = bq.M_uchdiag(s, N)
        ev = [float(m0 + 2 * m1 * mp.cos(mp.pi * j / N)) for j in range(1, N)]
        kM = max(ev) / min(ev)
        q.append(f"{N} & {tex(t_y)} & {tex(t_z) if t_z else '--'} & {tex(t_d)} & {tex(kond)} & {tex(d_d)} & {fx(kM, 3)} \\\\")
        NAT["T2"].append(dict(N=N, t_y=t_y, t_z=t_z, t_d=t_d, kond=float(kond), d_d=float(d_d), kM=kM,
                              d_mp=float(d_mp) if d_mp is not None else None))
        print("   ", NAT["T2"][-1])
    yoz("tab_cost.tex", q)


# =============================================================================
# T3. s ni baholash va kalibrlash
# =============================================================================
FUNKS = [("1/(1+x)", r"$1/(1+x)$"), ("sqrt(1+x)", r"$\sqrt{1+x}$"), ("log(1+x)", r"$\ln(1+x)$"),
         ("exp(-x)*cos(x)", r"$e^{-x}\cos x$"), ("tan(x)", r"$\tan x$"), ("atan(x)", r"$\arctan x$"),
         ("1/(1+25*x**2)", r"$1/(1+25x^2)$"), ("x**(7/2)", r"$x^{7/2}$")]
_norm_kesh = {}


def norm_k(s, N):
    k = (mp.nstr(mp.mpf(s), 30), N)
    if k not in _norm_kesh:
        _norm_kesh[k] = mp.sqrt(norma_tez(s, N))
    return _norm_kesh[k]


def T3():
    print("T3: kalibrlash")
    s = 1
    q = []
    NAT["T3"] = []
    for ifoda, nom in FUNKS:
        F = kv.Funksiya(ifoda)
        try:
            Wn = bq.W_norma(F, s)
            x = sp.Symbol("x", real=True)
            u = sp.lambdify(x, sp.diff(F["ifoda"], x, 3) + s * sp.diff(F["ifoda"], x, 2), "mpmath")
            du = u(mp.mpf(1)) - u(mp.mpf(0))
        except Exception:
            Wn, du = None, None
        if Wn is not None and not mp.isfinite(Wn):
            Wn = None
        for N in [8, 32, 128]:
            f, y = tugun(F, N)
            R = F["I"] - Q_opt(F, N, s)
            s2, _, _ = bq.reml(y, s, N)
            sh = mp.sqrt(s2)
            nl = norm_k(s, N)
            std = sh * nl
            nisbat = abs(R) / std
            tol = mp.sqrt((N - 1) * s2) / Wn if Wn else None
            bash = (mp.mpf("0.24152") * mp.sqrt(mp.mpf(1) / N) * abs(du) / Wn) if Wn else None
            q.append(f"{nom if N == 8 else ''} & {N} & {tex(abs(R))} & {tex(std)} & {fx(nisbat, 3)} & "
                     f"{fx(bash, 3) if bash is not None else '--'} & {fx(tol, 4) if tol is not None else '--'} & "
                     f"{tex(Wn * nl) if Wn else '--'} \\\\")
            NAT["T3"].append(dict(f=ifoda, N=N, R=float(abs(R)), std=float(std), nisbat=float(nisbat),
                                  bash=float(bash) if bash is not None else None,
                                  tol=float(tol) if tol is not None else None,
                                  eng_yomon=float(Wn * nl) if Wn else None))
        q.append("\\midrule")
    yoz("tab_calib.tex", q[:-1])

    # rasm: |R_N|, shat*||ell||, ||f||*||ell||
    kv.uslub()
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.6))
    Nl = [4, 8, 16, 32, 64, 128, 256]
    for ax, (ifoda, nom) in zip(axs, [FUNKS[0], FUNKS[3]]):
        F = kv.Funksiya(ifoda)
        Wn = bq.W_norma(F, s)
        Rr, Ss, Ww = [], [], []
        for N in Nl:
            f, y = tugun(F, N)
            Rr.append(float(abs(F["I"] - Q_opt(F, N, s))))
            nl = norm_k(s, N)
            Ss.append(float(mp.sqrt(bq.reml(y, s, N)[0]) * nl))
            Ww.append(float(Wn * nl))
        ax.loglog(Nl, Ww, "-", marker=kv.MARKER[2], color=kv.RANG[2], label=r"$\|\varphi\|\,\|\mathring\ell\|$ (worst case)")
        ax.loglog(Nl, Ss, "-", marker=kv.MARKER[1], color=kv.RANG[1], label=r"$\hat s\,\|\mathring\ell\|$ (posterior std)")
        ax.loglog(Nl, Rr, "-", marker=kv.MARKER[0], color=kv.RANG[0], label=r"$|R_N(\varphi)|$ (true error)")
        ax.set_xlabel("$N$")
        ax.set_title(nom + r", $\sigma=1$")
        ax.set_xticks(Nl)
        ax.set_xticklabels([str(n) for n in Nl])
        ax.minorticks_off()
    axs[0].set_ylabel("error")
    axs[0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_calib.pdf"))
    plt.close(fig)
    print("  -> fig_calib.pdf")


# =============================================================================
# T4. sigma ni tanlash: sigma*, sigma_R, REML, sigma_L2
# =============================================================================
def T4():
    print("T4: sigma tanlash")
    N = 32
    q = []
    NAT["T4"] = []
    x = sp.Symbol("x", real=True)
    for ifoda, nom in FUNKS:
        F = kv.Funksiya(ifoda)
        f, y = tugun(F, N)
        ss = F["sigma_nazariy"]
        sR, _, okR = kv.sigma_runge_tekshir(F, N)
        assert okR, f"sigma_R yaqinlashmadi: {ifoda}"
        sM, _, cheg = bq.sigma_reml(y, N)
        d2 = sp.lambdify(x, sp.diff(F["ifoda"], x, 2), "mpmath")
        d3 = sp.lambdify(x, sp.diff(F["ifoda"], x, 3), "mpmath")
        try:
            pts = mp.linspace(0, 1, 9)
            sL = -mp.quad(lambda t: d2(t) * d3(t), pts) / mp.quad(lambda t: d2(t)**2, pts)
            if not mp.isfinite(sL):
                sL = None
        except Exception:
            sL = None
        sM128 = bq.sigma_reml(tugun(F, 128)[1], 128)[0]
        RR = abs(F["I"] - Q_opt(F, N, sR))
        RM = abs(F["I"] - Q_opt(F, N, sM))
        R1 = abs(F["I"] - Q_opt(F, N, 1))
        q.append(f"{nom} & {fx(ss, 3)} & {fx(sR, 3)} & {fx(sL, 3) if sL is not None else '--'} & {fx(sM, 3)} & {fx(sM128, 3)} & "
                 f"{tex(R1)} & {tex(RR)} & {tex(RM)} \\\\")
        NAT["T4"].append(dict(f=ifoda, s_yulduz=float(ss), sR=float(sR), sL=float(sL) if sL is not None else None,
                              sM=float(sM), sM128=float(sM128), cheg=cheg, R1=float(R1), RR=float(RR), RM=float(RM)))
        print("   ", NAT["T4"][-1])
    yoz("tab_sigma.tex", q)


# =============================================================================
# T5. Trapetsiya tuzatmasi vs. to'liq Hermit--Bayes kvadraturasi
# =============================================================================
def T5():
    print("T5: Hermit-Bayes")
    s = 1
    q = []
    NAT["T5"] = []
    Fl = [kv.Funksiya("1/(1+x)"), kv.Funksiya("tan(x)")]
    for N in [4, 8, 16, 32, 64]:
        A, B, n2 = bq.hermit_toliq(s, N)
        nH = mp.sqrt(n2)
        nT = norm_k(s, N)
        h = mp.mpf(1) / N
        dA = max(abs(A[i] - st.C0(i, N)) for i in range(N + 1)) / h
        Bi = max(abs(B[i]) for i in range(1, N)) / h**2 if N > 1 else 0
        xat = []
        for F in Fl:
            f, y = tugun(F, N)
            RH = abs(F["I"] - sum(A[i] * f[i] + B[i] * y[i] for i in range(N + 1)))
            RT = abs(F["I"] - Q_opt(F, N, s))
            xat += [RT, RH]
        q.append(f"{N} & {tex(nT, 4)} & {tex(nH, 4)} & {tex(nT / nH - 1)} & {tex(dA)} & {tex(xat[0])} & {tex(xat[1])} & {tex(xat[2])} & {tex(xat[3])} \\\\")
        NAT["T5"].append(dict(N=N, nT=float(nT), nH=float(nH), nisbat=float(nT / nH), dA=float(dA), Bi=float(Bi),
                              xat=[float(v) for v in xat], B0=float(B[0] / h**2), A0=float(A[0] / h),
                              N3nH=float(nH * N**3)))
        print("   ", NAT["T5"][-1])
    yoz("tab_hermit.tex", q)


# =============================================================================
# T6. Chegaraviy qatlam:  -eps u'' + u' = 1,  u(0) = u(1) = 0
# =============================================================================
def T6():
    print("T6: chegaraviy qatlam")
    q = []
    NAT["T6"] = []
    usul = [("Trapetsiya", kv.trapetsiya), ("Simpson", kv.simpson), ("Gauss-2", kv.gauss2),
            ("Eyler--Makloren", kv.eyler_makloren)]
    for k, (a, etik) in enumerate([(20, r"$\varepsilon=1/20$"), (50, r"$\varepsilon=1/50$")]):
        u = f"(x - (exp(-{a}*(1-x)) - exp(-{a}))/(1 - exp(-{a})))"
        for ifoda, nom in [(u, r"$\int_0^1u_\varepsilon\,dx$"), (u + "**2", r"$\int_0^1u_\varepsilon^2\,dx$")]:
            F = kv.Funksiya(ifoda)
            for N in [16, 64]:
                xat = [abs(F["I"] - m(F, N)) for _, m in usul]
                Ra = abs(F["I"] - Q_opt(F, N, -a))
                Ro = abs(F["I"] - Q_opt(F, N, -2 * a))
                sR, qol, ok = kv.sigma_runge_tekshir(F, N)
                RR = abs(F["I"] - Q_opt(F, N, sR)) if ok else None
                kich = lambda v: tex(v) if v > mp.mpf(10)**-25 else "exact"
                q.append(f"{etik if (N == 16 and '**2' not in ifoda) else ''} & {nom if N == 16 else ''} & {N} & "
                         + " & ".join(tex(v) for v in xat)
                         + f" & {kich(Ra)} & {kich(Ro)} & "
                         f"{kich(RR) if ok else 'n.c.'} & {fx(sR, 2) if ok else 'n.c.'} \\\\")
                NAT["T6"].append(dict(a=a, f=nom, N=N, xat=[float(v) for v in xat], Ra=float(Ra), Ro=float(Ro),
                                      RR=float(RR) if ok else None, sR=float(sR) if sR is not None else None,
                                      qoldiq=float(qol) if qol is not None else None, yaqinlashdi=ok,
                                      sR_hq=float(abs(sR) / N) if sR is not None else None))
                print("   ", NAT["T6"][-1])
        q.append("\\midrule")
    yoz("tab_layer.tex", q[:-1])


# =============================================================================
# T7. Neyron tarmoq integrand (hosila -- to'g'ri rejimdagi differensiallash)
# =============================================================================
def mlp(seed=0, eni=8, masshtab=3.0):
    """f(x) = W3 tanh(W2 tanh(W1 x + b1) + b2) va f'(x) (b3 = 0; JVP: urinma vektor qatlamma-qatlam uzatiladi).
    Generator: numpy.random.default_rng(seed); tartib W1 ~ N(0,3^2), b1 ~ N(0,1), W2 ~ N(0,1/2), b2 ~ N(0,1/4), W3 ~ N(0,1/2)."""
    rng = np.random.default_rng(seed)
    W1 = [mp.mpf(float(v)) for v in rng.normal(0, masshtab, eni)]
    b1 = [mp.mpf(float(v)) for v in rng.normal(0, 1, eni)]
    W2 = [[mp.mpf(float(v)) for v in r] for r in rng.normal(0, 1 / np.sqrt(eni) * 2, (eni, eni))]
    b2 = [mp.mpf(float(v)) for v in rng.normal(0, 0.5, eni)]
    W3 = [mp.mpf(float(v)) for v in rng.normal(0, 1 / np.sqrt(eni) * 2, eni)]

    def juft(x):
        x = mp.mpf(x)
        a1 = [mp.tanh(W1[i] * x + b1[i]) for i in range(eni)]
        d1 = [(1 - a1[i]**2) * W1[i] for i in range(eni)]                       # urinma
        z2 = [sum(W2[i][j] * a1[j] for j in range(eni)) + b2[i] for i in range(eni)]
        t2 = [sum(W2[i][j] * d1[j] for j in range(eni)) for i in range(eni)]
        a2 = [mp.tanh(v) for v in z2]
        d2 = [(1 - a2[i]**2) * t2[i] for i in range(eni)]
        return sum(W3[i] * a2[i] for i in range(eni)), sum(W3[i] * d2[i] for i in range(eni))
    return juft


def Fdict(juft, nom, vazn=None):
    """Funksiya lug'ati; vazn = Delta bo'lsa integrand e^{-Delta x} m(x)."""
    if vazn is None:
        f = lambda t: juft(t)[0]
        df = lambda t: juft(t)[1]
    else:
        D = mp.mpf(vazn)
        f = lambda t: mp.e**(-D * t) * juft(t)[0]
        df = lambda t: mp.e**(-D * t) * (juft(t)[1] - D * juft(t)[0])
    I = mp.quad(f, mp.linspace(0, 1, 33))
    return dict(nom=nom, f=f, df=df, I=I)


def sigma_xavfsiz(F, y, N):
    """sigma_R(N), agar kesuvchilar usuli yaqinlashsa (qoldiq tekshiriladi) va |sigma| h <= 1 bo'lsa;
    aks holda REML bahosi (|sigma| <= N)."""
    sR, _, ok = kv.sigma_runge_tekshir(F, N)
    if ok and 0 < abs(sR) <= N:
        return sR, "R"
    tor = [mp.mpf(v) / 4 for v in range(-4 * min(N, 40), 4 * min(N, 40) + 1) if v != 0]
    return bq.sigma_reml(y, N, tor)[0], "M"


def q_end(F, N):
    """Juft N: har juft katakda kvintikalarga aniq simmetrik qoida + chetki hosilalar (6-tartib):
    h/15 [7 (f_0 + f_N + 2 sum_{juft} f_j) + 16 sum_{toq} f_j + h (f'_0 - f'_N)]."""
    h = mp.mpf(1) / N
    f = [F["f"](h * j) for j in range(N + 1)]
    juft = sum(f[j] for j in range(2, N, 2))
    toq = sum(f[j] for j in range(1, N, 2))
    return h / 15 * (7 * (f[0] + f[N] + 2 * juft) + 16 * toq + h * (F["df"](0) - F["df"](1)))


def gauss4(F, N):
    """N/4 ta panel, har birida 4 nuqtali Gauss--Lejandr (jami N ta f qiymati)."""
    gx, gw = mp.gauss_quadrature(4, "legendre")
    P = N // 4
    return sum(gw[k] * F["f"]((p + (1 + gx[k]) / 2) / P) for p in range(P) for k in range(4)) / (2 * P)


def T7c():
    """N = 64: ikkala tanlama, V4 (sigma ma'lumotdan), E--M, Q_end, Gauss-4, n_end."""
    q = []
    for kalit, urug in [("T7", "0--19"), ("T7b", "20--39")]:
        for vazn, nom in [(None, r"$m_\theta$"), (4, r"$e^{-4x}m_\theta$")]:
            d = [r for r in NAT[kalit] if r["N"] == 64 and r["vazn"] == vazn][0]
            q.append(f"{urug} & {nom} & {tex(d['RR'])} & {tex(d['Eyler--Makloren'])} & {tex(d['Q_end'])} & "
                     f"{tex(d['Gauss-4'])} & {fx(d['RR'] / d['Q_end'], 2)} & {d['n_end']}/20 \\\\")
    yoz("tab_mlp64.tex", q)


def T7(boshlash=0, jadval=True, kalit="T7"):
    """20 ta tarmoq: numpy.random.default_rng(seed), seed = boshlash..boshlash+19; b3 = 0.
    T7 -- asosiy tanlama (jadval 9), T7b -- ikkinchi mustaqil tanlama (faqat natijalar.json)."""
    print(f"T7: neyron tarmoq integrand (20 ta tasodifiy tarmoq, seed {boshlash}..{boshlash + 19})")
    q = []
    NAT[kalit] = []
    usul = [("Simpson", kv.simpson), ("Gauss-2", kv.gauss2), ("Eyler--Makloren", kv.eyler_makloren),
            ("Q_end", q_end), ("Gauss-4", gauss4)]
    K = 20
    med = lambda v: float(np.median([float(t) for t in v]))
    NAT[kalit + "_tarmoq"] = []
    for vazn, nom, s_fix in [(None, r"$m_\theta(x)$", 1), (4, r"$e^{-4x}m_\theta(x)$", 4)]:
        Fl = [Fdict(mlp(seed=boshlash + k), "mlp", vazn=vazn) for k in range(K)]
        for N in [8, 16, 32, 64]:
            X = {nm: [] for nm, _ in usul}
            Rf, RR, z, zf, nR = [], [], [], [], 0
            for kk, F in enumerate(Fl):
                f, y = tugun(F, N)
                for nm, mm in usul:
                    X[nm].append(abs(F["I"] - mm(F, N)))
                r = abs(F["I"] - Q_opt(F, N, s_fix))
                Rf.append(r)
                zf.append(r / (mp.sqrt(bq.reml(y, s_fix, N)[0]) * norm_k(s_fix, N)))
                sx, tur = sigma_xavfsiz(F, y, N)
                nR += tur == "R"
                r = abs(F["I"] - Q_opt(F, N, sx))
                RR.append(r)
                z.append(r / (mp.sqrt(bq.reml(y, sx, N)[0]) * norm_k(sx, N)))
                NAT[kalit + "_tarmoq"].append(dict(seed=boshlash + kk, vazn=vazn, N=N, sigma=float(sx), tur=tur,
                                                   R=float(r), z=float(z[-1]), R_fix=float(Rf[-1]),
                                                   **{nm: float(X[nm][-1]) for nm, _ in usul}))
            d = dict(vazn=vazn, N=N, **{nm: med(v) for nm, v in X.items()}, Rf=med(Rf), RR=med(RR), nR=nR,
                     zf_med=med(zf), zf_max=float(max(zf)), z_med=med(z), z_max=float(max(z)),
                     qamrov_f=sum(1 for t in zf if t <= 2) / K, qamrov=sum(1 for t in z if t <= 2) / K)
            NAT[kalit].append(d)
            print("   ", d)
            d["n_end"] = sum(1 for k in range(K) if X["Q_end"][k] < RR[k])
            q.append(f"{nom if N == 8 else ''} & {N} & " + " & ".join(tex(d[nm]) for nm, _ in usul)
                     + f" & {tex(d['Rf'])} & {tex(d['RR'])} & {nR}/{K} & {tex(d['z_med'])} & {fx(d['z_max'], 2)} & {int(round(100 * d['qamrov']))}\\% \\\\")
        q.append("\\midrule")
    if jadval:
        yoz("tab_mlp.tex", q[:-1])


# =============================================================================
# T8. Moslashuvchan N: shat ||ell|| < tol
# =============================================================================
def T8():
    print("T8: moslashuvchan N")
    m = mlp()
    Fl = [(kv.Funksiya("1/(1+x)"), r"$1/(1+x)$"), (kv.Funksiya("tan(x)"), r"$\tan x$"),
          (kv.Funksiya("1/(1+25*x**2)"), r"$1/(1+25x^2)$"), (Fdict(m, "mlp"), r"$m_\theta(x)$"),
          (Fdict(m, "exp-mlp", vazn=4), r"$e^{-4x}m_\theta(x)$")]
    q = []
    NAT["T8"] = []
    for F, nom in Fl:
        qat = [nom]
        for tol in [mp.mpf(10)**-6, mp.mpf(10)**-9]:
            N = 4
            while True:
                f, y = tugun(F, N)
                sR, _ = sigma_xavfsiz(F, y, N)
                s2 = bq.reml(y, sR, N)[0]
                std = mp.sqrt(s2) * norm_k(sR, N)
                if s2 == 0:
                    sabab = "zero_scale"            # barcha kontrastlar nol: ogohlantirish bilan to'xtash
                    break
                if std < tol:
                    sabab = "tolerance_met"
                    break
                if N >= 512:
                    sabab = "max_N"
                    break
                N *= 2
            R = abs(F["I"] - Q_opt(F, N, sR))
            # xuddi shu aniqlikka Simpson uchun kerakli N (2 ning darajalari)
            NS = 4
            while abs(F["I"] - kv.simpson(F, NS)) > tol and NS < 2**16:
                NS *= 2
            qat += [str(N), tex(std), tex(R), str(NS)]
            NAT["T8"].append(dict(f=F["nom"], tol=float(tol), N=N, std=float(std), R=float(R), NS=NS, sabab=sabab))
            print("   ", NAT["T8"][-1])
        q.append(" & ".join(qat) + " \\\\")
    yoz("tab_adapt.tex", q)


# =============================================================================
# T9. Bayes kvadraturasi double aniqlikda: zich (klassik) va strukturali hisob
# =============================================================================
def T9():
    print("T9: double aniqlik")
    import math as _m
    import scipy.linalg as sla
    import bq_taqqoslash as bt

    def eng_kichik(fn, k):
        best, r = float("inf"), None
        for _ in range(k):
            t = time.perf_counter(); r = fn(); best = min(best, time.perf_counter() - t)
        return r, best

    s = 1.0
    x8 = np.arange(9) / 8
    bt.klassik_bq(1 / (1 + x8), -1 / (1 + x8)**2, 8, s)            # isitish
    q = []
    NAT["T9"] = []
    for N in [16, 64, 256, 1024, 2048, 4096]:
        x = np.arange(N + 1) / N
        f, df = 1 / (1 + x), -1 / (1 + x)**2
        Ce, _, n2e = bt.etalon(N, s, dps=bt._dps_kerak(N, s) + 25)
        n2e = float(n2e)
        K, tK = eng_kichik(lambda: bt.klassik_bq(f, df, N, s), 3 if N <= 1024 else 1)
        kA = bt.klassik_bq(f, df, N, s, kond=True)["kond_A"] if N <= 2048 else float("nan")
        bt._kesh.clear()
        t = time.perf_counter(); bt.tayyorlash(N, s); tT = time.perf_counter() - t
        O, tO = eng_kichik(lambda: bt.optimal_bq(f, df, N, s), 5)
        dw = np.max(np.abs(K["w"] - Ce)) / np.max(np.abs(Ce))
        dK = K["norma2"] / n2e - 1
        dO = abs(O["norma2"] / n2e - 1)
        stdK = K["std"]
        q.append(f"{N} & {tex(kA) if kA == kA else '--'} & {tex(dw)} & {tex(dK)} & "
                 f"{tex(stdK) if stdK == stdK else 'n/a'} & {tex(tK)} & "
                 f"{tex(dO) if dO > 1e-15 else '$<10^{-15}$'} & {tex(O['std'])} & {tex(tT)} & {tex(tO)} \\\\")
        NAT["T9"].append(dict(N=N, kA=kA, dw=float(dw), dK=float(dK), stdK=stdK, tK=tK, dO=float(dO),
                              stdO=O["std"], tT=tT, tO=tO, IK=abs(K["I"] - _m.log(2)), IO=abs(O["I"] - _m.log(2))))
        print("   ", NAT["T9"][-1])
    yoz("tab_double.tex", q)

    # s_hat(sigma) 40 ta sigma uchun, N = 1024
    N = 1024
    x = np.arange(N + 1) / N
    df = -1 / (1 + x)**2
    sig = [v for v in np.linspace(-4, 4, 41) if abs(v) > 1e-9]

    def sh_K(sg):
        G = sla.toeplitz(bt.G2d(np.arange(N + 1) / N, sg))
        Z = sla.null_space(np.column_stack([np.ones(N + 1), np.exp(-sg * x)]).T)
        z = Z.T @ df
        return _m.sqrt(z @ np.linalg.solve(Z.T @ G @ Z, z) / (N - 1))

    import lokal_yadro as ly

    def sh_O(sg):
        tt = sg / N
        e = _m.exp(-tt)
        mt0, mt1 = ly.M_d(tt)                    # M / h^3
        z = df[2:] - (1 + e) * df[1:-1] + e * df[:-2]
        return _m.sqrt(bt.tomas(mt0, mt1, z) * N**3 / (N - 1))
    t = time.perf_counter(); SK = [sh_K(v) for v in sig]; tk = time.perf_counter() - t
    t = time.perf_counter(); SO = [sh_O(v) for v in sig]; to = time.perf_counter() - t
    NAT["T9grid"] = dict(N=N, n=len(sig), tK=tk, tO=to, farq=float(np.max(np.abs(np.array(SK) / np.array(SO) - 1))))
    print("   ", NAT["T9grid"])

    # neyron tarmoq integrandi (7.7-bo'limdagi tarmoq, seed 0), sigma = 4
    F = Fdict(mlp(seed=0), "exp-mlp", vazn=4)
    NAT["T9mlp"] = []
    for N in [64, 256, 1024]:
        f, y = tugun(F, N)
        f = np.array([float(v) for v in f]); y = np.array([float(v) for v in y])
        K = bt.klassik_bq(f, y, N, 4.0)
        O = bt.optimal_bq(f, y, N, 4.0)
        Ie = float(F["I"])
        NAT["T9mlp"].append(dict(N=N, RK=abs(K["I"] - Ie), RO=abs(O["I"] - Ie), stdK=K["std"], stdO=O["std"],
                                 dn2=float(K["norma2"] / O["norma2"] - 1)))
        print("   ", NAT["T9mlp"][-1])

    # [HP] Teorema 3 oshkor formulasi 15 xonali arifmetikada
    NAT["T9dps"] = []
    for N in [64, 256, 1024, 4096]:
        with mp.workdps(bt._dps_kerak(N, 1) + 25):
            Cr, _ = st._koeff_yopiq(mp.mpf(1), N, "moduli<1")
        with mp.workdps(15):
            C15, _ = st._koeff_yopiq(mp.mpf(1), N, "moduli<1")
        e = max(abs(C15[i] - Cr[i]) for i in range(N + 1)) / max(abs(c) for c in Cr)
        NAT["T9dps"].append(dict(N=N, xato=float(e)))
        print("   ", NAT["T9dps"][-1])


def _json_toza(o):
    """Standart JSON: NaN/inf -> null, numpy sonlari -> float."""
    if isinstance(o, dict):
        return {k: _json_toza(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_toza(v) for v in o]
    if isinstance(o, (bool, str)) or o is None:
        return o
    try:
        v = float(o)
    except (TypeError, ValueError):
        return o
    if isinstance(o, int) and not isinstance(o, bool):
        return o
    return v if math.isfinite(v) else None


if __name__ == "__main__":
    hammasi = dict(T1=T1, T2=T2, T3=T3, T4=T4, T5=T5, T6=T6, T7=T7,
                   T7b=lambda: T7(20, False, "T7b"), T7c=T7c, T8=T8, T9=T9)
    tanlov = sys.argv[1:] or list(hammasi)
    jf = os.path.join(TAB, "natijalar.json")
    if os.path.exists(jf):
        NAT.update(json.load(open(jf)))
    for k in tanlov:
        t0 = time.time()
        hammasi[k]()
        print(f"   ({k}: {time.time() - t0:.0f} s)")
        json.dump(_json_toza(NAT), open(jf, "w"), indent=1, allow_nan=False)
