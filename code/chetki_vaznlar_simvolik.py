"""Theorem "End weights": symbolic check of the expansions used in the proof.

C_{0,1} = d_h + q*alpha_p*(1 - lambda),  C_{N,1} = -d_h + alpha_p*(1 - lambda)
(up to terms of order |lambda|^N), where lambda is the root of
a1*l^2 + a0*l + a1 = 0 with |lambda| < 1 and alpha_p = 2 sigma^3 kbar c / (a0 + 2 a1).
The script expands both weights in powers of h and compares them with
    C_{0,1} =  h^2/12 - sigma(3-sqrt3) h^3/720 - sigma^2(sqrt3-1) h^4/1440 + O(h^5),
    C_{N,1} = -h^2/12 - sigma(3-sqrt3) h^3/720 + sigma^2(sqrt3-1) h^4/1440 + O(h^5).
Run time: about one minute.
"""
import sympy as sp

h, s, r = sp.symbols('h sigma r', positive=True)
t = s * h
q = sp.exp(-t)
F = lambda x: (sp.exp(-s * x) - 1 + s * x) / s**2
A = sp.integrate(F(r), (r, 0, r))
dh = h / (2 * s) * sp.coth(t / 2) - 1 / s**2
k = A - h / 2 * F(r) + dh * sp.diff(F(r), r)          # local error kernel
kbar = sp.integrate(k, (r, 0, h)) / h
c = h * (1 - q) / s
a1 = 1 - sp.exp(-2 * t) - 2 * t * sp.exp(-t)
a0 = 2 * t * (1 + sp.exp(-2 * t)) - 2 * (1 - sp.exp(-2 * t))

ratio = sp.series(a0 / a1, h, 0, 6).removeO()
print('a0/a1   =', sp.simplify(ratio))
lam = sp.series((-ratio + sp.sqrt(ratio**2 - 4)) / 2, h, 0, 5).removeO()
print('lambda  =', sp.simplify(lam))
ap = sp.series(2 * s**3 * kbar * c / (a0 + 2 * a1), h, 0, 8).removeO()
print('alpha_p =', sp.simplify(ap))

C0 = sp.expand(sp.series(dh + q * ap * (1 - lam), h, 0, 5).removeO())
CN = sp.expand(sp.series(-dh + ap * (1 - lam), h, 0, 5).removeO())
r3 = sp.sqrt(3)
C0_th = h**2 / 12 - s * (3 - r3) * h**3 / 720 - s**2 * (r3 - 1) * h**4 / 1440
CN_th = -h**2 / 12 - s * (3 - r3) * h**3 / 720 + s**2 * (r3 - 1) * h**4 / 1440
print('C_{0,1} =', C0)
print('C_{N,1} =', CN)
assert sp.simplify(C0 - C0_th) == 0 and sp.simplify(CN - CN_th) == 0
print('OK: the expansions agree with the theorem up to O(h^5)')
