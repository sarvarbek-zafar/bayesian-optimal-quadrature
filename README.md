# An exponentially fitted derivative correction of the trapezoidal rule: code and data

This repository contains the code and data for the paper

> A. R. Hayotov, S. S. Babaev, S. Z. Polvonov, *An Exponentially Fitted Derivative Correction of the Trapezoidal Rule: Exact Error Kernel and Norm, Asymptotics, and a Gaussian-Process Interpretation*, manuscript (2026).

The paper studies the optimal quadrature formula with derivatives of Hayotov and Polvonov [HP] in the space $W_2^{(3,2)}(0,1)$ with the seminorm $\|\varphi'''+\sigma\varphi''\|_{L_2}$:

$$\int_0^1 \varphi(x)\,dx \cong \sum_{\beta=0}^{N} C_{\beta,0}\,\varphi(h\beta) + \sum_{\beta=0}^{N} C_{\beta,1}\,\varphi'(h\beta), \qquad h = 1/N,$$

where $C_{\beta,0}$ are the trapezoidal weights and $C_{\beta,1}$ are optimal. The paper gives the error kernel in closed form, the exact norm of the error functional for all $\sigma$ and $N$ (Theorem 3) with its asymptotics in the three regimes $\sigma h\to0$, $\sigma h$ fixed and $|\sigma| h\to\infty$, proves the asymptotic formulas conjectured in [HP], derives the asymptotics of the end weights, shows that the formula is a universal kriging (Bayes–Sard) predictor for a Gaussian process, and gives $O(N)$ algorithms for the weights, the posterior variance and the restricted likelihood that are accurate in double precision.

An earlier version of this work had the title *Bayesian Numerical Integration via Optimal Quadrature Formula: Error Kernels, Asymptotics, and Stable Computation*; the code is the same, with the scripts for the exact norm added.

[HP] A. R. Hayotov, S. Z. Polvonov, *An exponentially fitted optimal quadrature formula with first derivative in the space $W_2^{(3,2)}(0,1)$*, [arXiv:2612.00947](https://arxiv.org/abs/2612.00947) [math.NA] (2026), submitted to *Calcolo*. Code: https://github.com/sarvarbek-zafar/w32-optimal-quadrature

## Supplementary material

`supplementary/supplementary_tables.pdf` contains Tables S1–S4 of the paper (they complement Sections 9.1, 9.2, 9.6 and 9.7) (source: `supplementary/supplementary_tables.tex`).

## Installation

```bash
pip install -r requirements.txt
```

Tested with Python 3.11, NumPy 2.5, SciPy 1.18, mpmath 1.3, SymPy 1.14, Matplotlib 3.11.

## Reproducing the results of the paper

```bash
cd code
python aniq_norma.py                    # Theorem 3 (exact norm): Tables 2 and 3, a few seconds
python psi_simvolik.py                  # Theorem 3: symbolic check of the expansion (5.4), prints "OK"
python chetki_vaznlar_simvolik.py       # Theorem 5 (end weights): symbolic check, prints "OK"
python chetki_vaznlar_sonli.py          # Theorem 5 (end weights): numerical check
python bayes_tajribalar.py              # Tables 1, 4-9, S1-S4 and Figure 1 (about 10-15 minutes)
python bayes_tajribalar.py T4 T9        # selected experiments only
python kalman_tajriba.py                # Kalman-filter comparison of Remark 4 (Section 8), about 1 minute
python teng_budjet.py                   # additional data: equal number of evaluations, from tables/natijalar.json
```

All outputs are written to `tables/` and `figures/`. The files in these folders are the files used in the paper. All numbers are also stored in `tables/natijalar.json` (standard JSON; undefined values are `null`). The high-precision parts use `mpmath`; the random neural networks use `numpy.random.default_rng(k)`, so the results do not depend on the platform. Only the timings (Table S2 and `tables/kalman_natijalar.json`) depend on the computer.

| Output | Script | Used in the paper |
|---|---|---|
| `tables/tab_equiv.tex` | `bayes_tajribalar.py T1` | Table 1: kriging predictor = optimal formula (Section 9.1, Theorem 7) |
| printed | `aniq_norma.py T2` | Table 2: exact norm (5.2) vs independent Peano-kernel minimization; the $h^9$ check for $\sigma=2$ (Section 9.1) |
| printed | `aniq_norma.py T3` | Table 3: $\Psi$, $\bar\kappa$, $\omega_\infty$ (Section 9.1, Remark on monotonicity) |
| printed | `psi_simvolik.py` | Proof of Theorem 3: coefficients of the expansion (5.4) |
| printed | `chetki_vaznlar_simvolik.py`, `chetki_vaznlar_sonli.py` | Theorem 5 (end weights) and its numerical check |
| `tables/tab_double.tex` | `bayes_tajribalar.py T9` | Table 4: dense vs structured Bayesian quadrature in double precision (Section 9.2) |
| `tables/tab_calib.tex`, `figures/fig_calib.pdf` | `bayes_tajribalar.py T3` | Table 5 and Figure 1: scale estimate and calibration (Section 9.3) |
| `tables/tab_sigma.tex` | `bayes_tajribalar.py T4` | Table 6: choice of the parameter $\sigma$ (REML, Runge rule) (Section 9.4) |
| `tables/tab_hermit.tex` | `bayes_tajribalar.py T5` | Table 7: comparison with the full Hermite-type formula (Section 9.5) |
| `tables/tab_layer.tex` | `bayes_tajribalar.py T6` | Table 8 and Table S3: boundary layers (Section 9.6) |
| `tables/tab_mlp.tex` | `bayes_tajribalar.py T7` (and `T7b`) | Table 9: neural-network integrands (Section 9.7) |
| `tables/tab_mlp64.tex` | `bayes_tajribalar.py T7c` | Section 9.7, text: $N=64$, both samples (factors 36/136 and 32/61) |
| `tables/kalman_natijalar.json` | `kalman_tajriba.py` | Remark 4 (Section 8): structured algorithm vs Kalman filters (diffuse filter within $10^{-9}$) |
| `tables/teng_budjet.json` | `teng_budjet.py` | additional data, not reported in the paper: equal number of evaluations |
| `tables/tab_tau.tex` | `bayes_tajribalar.py T1` | Table S1: finite prior variance $\tau^2$ (Section 9.1, Theorem 7(d)) |
| `tables/tab_cost.tex` | `bayes_tajribalar.py T2` | Table S2: cost and conditioning (Section 9.2) |
| `tables/tab_layer.tex` | `bayes_tajribalar.py T6` | Table S3: boundary layer, including $\int u_\varepsilon^2$ and $\sigma_R$ (Section 9.6) |
| `tables/tab_adapt.tex` | `bayes_tajribalar.py T8` | Table S4: the stopping criterion $\hat s\|\mathring\ell\| < \mathrm{tol}$ (Section 9.7) |

The values printed by `aniq_norma.py` agree with Tables 2 and 3 in all printed digits; the last column of Table 2 (relative deviation) is at the level of the working precision, so its exact digits depend on the implementation.

## Code

| File | Contents |
|---|---|
| `code/aniq_norma.py` | Theorem 3: closed form of $\|\mathring\ell\|^2$, $\Psi$, $\bar\kappa$, $\omega_N$, and an independent minimization of the Peano kernel (60 digits) |
| `code/psi_simvolik.py` | Theorem 3: SymPy check of the small-$t$ expansion of $\Psi$ and $\bar\kappa$ |
| `code/lokal_yadro.py` | Local error kernel (Section 4) and the $O(N)$ algorithm (Section 7): optimal weights and norm in high precision (`optimal_mp`), full Hermite norm (`hermit_mp`), and the $O(N)$ double-precision algorithm `optimal_d` |
| `code/bayes_bq.py` | Kriging with a generic Gaussian-process code, finite-$\tau$ prior, tridiagonal REML, full Hermite–Bayes quadrature (dense) |
| `code/bq_taqqoslash.py` | Dense vs structured Bayesian quadrature in double precision |
| `code/kalman_bq.py` | State-space computation: exact diffuse (augmented) Kalman filter and the filter with a proper prior $\tau^2 I$ |
| `code/bayes_tajribalar.py` | Experiments T1–T9 (Tables 1, 4–9, S1–S4 and Figure 1) |
| `code/kalman_tajriba.py`, `code/teng_budjet.py` | Kalman comparison (Remark 4) and equal-budget data |
| `code/chetki_vaznlar_simvolik.py`, `code/chetki_vaznlar_sonli.py` | Symbolic and numerical checks of the theorem on the end weights |
| `code/kvadratura.py`, `code/sigma_tahlil.py` | Code of [HP] (optimal weights in closed form, classical rules, the parameter $\sigma_R(N)$), with the two changes listed below |

Most file and function names are in Uzbek: *tajriba* = experiment, *taqqoslash* = comparison, *lokal yadro* = local kernel, *chetki vaznlar* = end weights, *aniq norma* = exact norm, *simvolik / sonli* = symbolic / numerical, *teng budjet* = equal budget, *natijalar* = results, *jadval* = table.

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
