"""State-space (Kalman) computation of the Bayesian quadrature for the model
g''' + sigma g'' = white noise, flat prior on N_sigma = span{1, x, exp(-sigma x)},
data g'(x_beta), target r = int_0^1 g - T_N(g) (trapezoidal remainder).
State X = (g, g', g'', r).  O(N) operations.
  kalman_exact : augmented (de Jong) filter, the trend is a regression on the
                 initial state -> exact flat prior, no large constants.
  kalman_tau   : ordinary filter with a proper prior tau^2 I on the initial state
                 (the usual way to approximate a flat prior)."""
import numpy as np


def _resp(s, x):
    """Impulse response of (g, g', g'', r) to a unit impulse in g'':
    (F(x), F'(x), F''(x), A(x)), F=(e^{-sx}-1+sx)/s^2, A=int_0^x F; series for small |s x|."""
    x = np.asarray(x, float)
    out = np.empty((4,) + x.shape)
    z = s * x
    small = np.abs(z) < 1.0
    # series: F''=e^{-z}; F' = sum_{k>=1} (-s)^{k-1} x^k/k!; F = sum_{k>=2} (-s)^{k-2} x^k/k!; A = sum_{k>=3} (-s)^{k-3} x^k/k!
    xs = x[small]
    term = np.ones_like(xs)
    Fpp = np.zeros_like(xs); Fp = np.zeros_like(xs); F = np.zeros_like(xs); A = np.zeros_like(xs)
    # e^{-sx} = sum (-sx)^k/k!
    fact = 1.0
    for k in range(0, 40):
        if k > 0:
            fact *= k
        c = (-s) ** k / fact
        Fpp += c * xs ** k
        Fp += c * xs ** (k + 1) / (k + 1)
        F += c * xs ** (k + 2) / ((k + 1) * (k + 2))
        A += c * xs ** (k + 3) / ((k + 1) * (k + 2) * (k + 3))
    out[0][small], out[1][small], out[2][small], out[3][small] = F, Fp, Fpp, A
    xb = x[~small]; zb = s * xb
    out[2][~small] = np.exp(-zb)
    out[1][~small] = -np.expm1(-zb) / s
    out[0][~small] = (np.expm1(-zb) + zb) / s**2
    out[3][~small] = (-np.expm1(-zb) / s - xb + s * xb**2 / 2) / s**2
    return out


def _disc(s, h, m=24):
    """Exact transition matrix and process-noise covariance over one step h."""
    F, Fp, Fpp, A = _resp(s, np.array([h]))[:, 0]
    Phi = np.array([[1, h, F, 0], [0, 1, Fp, 0], [0, 0, Fpp, 0], [h, h * h / 2, A, 1]], float)
    xg, wg = np.polynomial.legendre.leggauss(m)
    xs = h * (xg + 1) / 2; ws = h * wg / 2
    v = _resp(s, xs)
    Q = (v * ws) @ v.T
    return Phi, Q


def kalman_exact(s, N, y):
    h = 1.0 / N
    Phi, Q = _disc(s, h)
    w = np.full(N + 1, h); w[0] = w[-1] = h / 2
    H = np.array([0, 1.0, 0, 0])
    # g(0) does not enter the data or r (T_N is exact for constants), so it is set
    # to 0; g'(0) = y_0 is observed exactly; g''(0) is the one regression unknown.
    a = np.array([0.0, y[0], 0.0, 0.0])
    Ar = np.zeros((4, 1)); Ar[2, 0] = 1
    P = np.zeros((4, 4))
    S = np.zeros((1, 1)); sv = np.zeros(1)
    a[3] -= w[0] * a[0]; Ar[3] -= w[0] * Ar[0]
    for b in range(1, N + 1):
        a = Phi @ a; Ar = Phi @ Ar; P = Phi @ P @ Phi.T + Q
        F = H @ P @ H
        K = P @ H / F
        e = y[b] - H @ a
        E = H @ Ar
        S += np.outer(E, E) / F; sv += E * e / F
        a = a + K * e; Ar = Ar - np.outer(K, E)
        P = P - np.outer(K, K) * F
        a[3] -= w[b] * a[0]; Ar[3] -= w[b] * Ar[0]
        P[3, :] -= w[b] * P[0, :]; P[:, 3] -= w[b] * P[:, 0]
    th = np.linalg.solve(S, sv)
    mean = a[3] + Ar[3] @ th
    var = P[3, 3] + Ar[3] @ np.linalg.solve(S, Ar[3])
    return mean, var


def kalman_tau(s, N, y, tau):
    h = 1.0 / N
    Phi, Q = _disc(s, h)
    w = np.full(N + 1, h); w[0] = w[-1] = h / 2
    H = np.array([0, 1.0, 0, 0])
    m = np.zeros(4)
    P = np.zeros((4, 4)); P[:3, :3] = tau**2 * np.eye(3)
    for b in range(N + 1):
        if b > 0:
            m = Phi @ m; P = Phi @ P @ Phi.T + Q
        F = H @ P @ H
        K = P @ H / F
        m = m + K * (y[b] - H @ m)
        P = P - np.outer(K, K) * F
        m[3] -= w[b] * m[0]
        P[3, :] -= w[b] * P[0, :]; P[:, 3] -= w[b] * P[:, 0]
    return m[3], P[3, 3]
