# Bayesian numerical integration via an optimal quadrature formula: code and data

This repository contains the code and data for the paper

> A. R. Hayotov, S. S. Babayev, S. Z. Polvonov, *Bayesian Numerical Integration via Optimal Quadrature Formula: Error Kernels, Asymptotics, and Stable Computation*, submitted to *Journal of Scientific Computing* (2026).

The paper studies the optimal quadrature formula with derivatives of Hayotov and Polvonov [HP] in the Hilbert space $W_2^{(3,2)}(0,1)$ with the seminorm $\|\varphi'''+\sigma\varphi''\|_{L_2}$:

$$\int_0^1 \varphi(x)\,dx \cong \sum_{\beta=0}^{N} C_{\beta,0}\,\varphi(h\beta) + \sum_{\beta=0}^{N} C_{\beta,1}\,\varphi'(h\beta), \qquad h = 1/N,$$

where $C_{\beta,0}$ are the trapezoidal weights and $C_{\beta,1}$ are optimal. The paper gives the error kernel in closed form, proves the asymptotic formulas conjectured in [HP], shows that the formula is a universal kriging (Bayes–Sard) predictor for a Gaussian process, and gives $O(N)$ algorithms for the weights, the posterior variance and the restricted likelihood that are accurate in double precision.

[HP] A. R. Hayotov, S. Z. Polvonov, *An exponentially fitted optimal quadrature formula with first derivative in the space $W_2^{(3,2)}(0,1)$*, submitted to *Calcolo* (2026). Code: https://github.com/sarvarbek-zafar/w32-optimal-quadrature

## Supplementary material

`supplementary/supplementary_tables.pdf` contains Tables S1–S4 of the paper (source: `supplementary/supplementary_tables.tex`).

## Installation

```bash
pip install -r requirements.txt
```

Tested with Python 3.11, NumPy 2.5, SciPy 1.18, mpmath 1.3, SymPy 1.14, Matplotlib 3.11.

## Reproducing the results of the paper

```bash
cd code
python bayes_tajribalar.py              # all tables and Figure 1 (about 10-15 minutes)
python bayes_tajribalar.py T4 T9        # selected experiments only
python kalman_tajriba.py                # Table 3 (Kalman filter), about 1 minute
python teng_budjet.py                   # Table 9 (equal number of evaluations), from tables/natijalar.json
python chetki_vaznlar_simvolik.py       # Theorem "End weights": symbolic check, prints "OK"
python chetki_vaznlar_sonli.py          # Theorem "End weights": numerical check
```

All outputs are written to `tables/` and `figures/`. The files in these folders are the files used in the paper. All numbers are also stored in `tables/natijalar.json` (standard JSON; undefined values are `null`). The high-precision parts use `mpmath`; the random neural networks use `numpy.random.default_rng(k)`, so the results do not depend on the platform. Only the timings (Table 3 and Table S2) depend on the computer.

| Output | Script | Used in the paper |
|---|---|---|
| `tables/tab_equiv.tex` | `bayes_tajribalar.py T1` | Table 1: kriging predictor = optimal formula (Theorem 1) |
| `tables/tab_double.tex` | `bayes_tajribalar.py T9` | Table 2: dense vs structured Bayesian quadrature in double precision |
| `tables/kalman_natijalar.json` | `kalman_tajriba.py` | Table 3: structured algorithm vs Kalman filters |
| `tables/tab_calib.tex`, `figures/fig_calib.pdf` | `bayes_tajribalar.py T3` | Table 4 and Figure 1: scale estimate and calibration |
| `tables/tab_sigma.tex` | `bayes_tajribalar.py T4` | Table 5: choice of the parameter $\sigma$ (REML, Runge rule) |
| `tables/tab_hermit.tex` | `bayes_tajribalar.py T5` | Table 6: comparison with the full Hermite–Bayes quadrature |
| `tables/tab_mlp.tex` | `bayes_tajribalar.py T7` (and `T7b`) | Table 7: neural-network integrands |
| `tables/tab_mlp64.tex` | `bayes_tajribalar.py T7c` | Table 8: neural-network integrands, $N=64$, both samples |
| `tables/teng_budjet.json` | `teng_budjet.py` | Table 9: equal number of evaluations |
| `tables/tab_tau.tex` | `bayes_tajribalar.py T1` | Table S1 (supplementary): finite prior variance $\tau^2$ |
| `tables/tab_cost.tex` | `bayes_tajribalar.py T2` | Table S2 (supplementary): cost and conditioning |
| `tables/tab_layer.tex` | `bayes_tajribalar.py T6` | Table S3 (supplementary): boundary layer |
| `tables/tab_adapt.tex` | `bayes_tajribalar.py T8` | Table S4 (supplementary): adaptive number of nodes |

## Code

| File | Contents |
|---|---|
| `code/lokal_yadro.py` | Local error kernel (Section 6): optimal weights and norm in high precision (`optimal_mp`), full Hermite norm (`hermit_mp`), and the $O(N)$ double-precision algorithm `optimal_d` |
| `code/bayes_bq.py` | Kriging with a generic Gaussian-process code, finite-$\tau$ prior, tridiagonal REML, full Hermite–Bayes quadrature (dense) |
| `code/bq_taqqoslash.py` | Dense vs structured Bayesian quadrature in double precision |
| `code/kalman_bq.py` | State-space computation: exact diffuse (augmented) Kalman filter and the filter with a proper prior $\tau^2 I$ |
| `code/bayes_tajribalar.py` | Experiments T1–T9 (all tables except Tables 3 and 9, and Figure 1) |
| `code/kalman_tajriba.py`, `code/teng_budjet.py` | Tables 3 and 9 |
| `code/chetki_vaznlar_simvolik.py`, `code/chetki_vaznlar_sonli.py` | Symbolic and numerical checks of the theorem on the end weights |
| `code/kvadratura.py`, `code/sigma_tahlil.py` | Code of [HP] (optimal weights in closed form, classical rules, the parameter $\sigma_R(N)$), with the two changes listed below |

Most file and function names are in Uzbek: *tajriba* = experiment, *taqqoslash* = comparison, *lokal yadro* = local kernel, *chetki vaznlar* = end weights, *simvolik / sonli* = symbolic / numerical, *teng budjet* = equal budget, *natijalar* = results, *jadval* = table.

Quick start:

```python
import numpy as np
import lokal_yadro as ly

sigma, N = 1.0, 64
w, norm2, info = ly.optimal_d(sigma, N)      # optimal derivative weights C_{beta,1} and ||l||^2, O(N), double precision
x = np.linspace(0, 1, N + 1)
f, df = np.sin(3 * x) + x**2, 3 * np.cos(3 * x) + 2 * x
trap = (f.sum() - (f[0] + f[-1]) / 2) / N    # trapezoidal rule
print(trap + w @ df)                          # optimal formula = posterior mean
print(np.sqrt(norm2))                         # posterior standard deviation for the scale s = 1
```

## Notes

* **Changes to the [HP] code** (`kvadratura.py`, `sigma_tahlil.py`):
  * `_dps(s)` adds $|\sigma|/\ln 10$ decimal digits: for large negative $\sigma$ the explicit formulas contain cancelling terms of size $e^{|\sigma|}$.
  * `sigma_runge_tekshir` accepts a secant result as $\sigma_R$ only if $|Q_N(s)-Q_{N/2}(s)| \le 10^{-20}\max(|Q_N(s)|,10^{-30})$ and $s$ differs from both starting values; otherwise it reports no convergence.
* **Range of the double-precision algorithm** `optimal_d`: $\sigma<0$ is reduced to $|\sigma|$ by the reflection $x \to 1-x$; for $|t| = |\sigma| h < 2$ a Bernoulli series is used. The algorithm was validated against a 75-digit reference for $10^{-3} \le |\sigma| h \le 2048$ and $N \in \{8, 64, 1024\}$, both signs of $\sigma$ (weights within $8\cdot10^{-16}$, squared norm within $5\cdot10^{-15}$); it was not tested outside this range.
* `kvadratura.sigma_runge` evaluates the integrand again inside the secant iteration; in an application, store the $N+1$ pairs $(f, f')$.

## License and citation

MIT License (see `LICENSE`). If you use this code, please cite the paper (see `CITATION.cff`).
