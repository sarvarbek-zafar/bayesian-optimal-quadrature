"""Theorem "Exact norm": symbolic check of the expansion (5.4) for t -> 0,

    Psi(t)  = 1/30240 - t^2/1209600 + O(t^4),     kbar(t) = -t/720 + O(t^3),

and of the coefficients used in the proof:
    kappa(v;t) = a(v) + t b(v) + t^2 c(v) + O(t^3),
    a = v(v-1)(2v-1)/12,  b = -v^2(v-1)^2/24,  c = v(v-1)(2v-1)(3v^2-3v-1)/720,
    int_0^1 (2ac + b^2) dv = 1/907200,  int_0^1 b dv = -1/720.
Prints "OK" at the end. Run time: a few seconds.
"""
import sympy as sp

v, t = sp.symbols('v t')
q = sp.exp(-t)
kappa = (1 - sp.exp(-t * v)) / (t**2 * (1 - q)) + v**2 / (2 * t) - (2 + t) * v / (2 * t**2)
kbar = sp.coth(t / 2) / (2 * t**2) - 1 / t**3 - 1 / (12 * t)

ks = sp.series(kappa, t, 0, 3).removeO()
a, b, c = (sp.factor(sp.simplify(ks.coeff(t, k))) for k in range(3))
print('a(v) =', a)
print('b(v) =', b)
print('c(v) =', c)
assert sp.simplify(a - v * (v - 1) * (2 * v - 1) / 12) == 0
assert sp.simplify(b + v**2 * (v - 1)**2 / 24) == 0
assert sp.simplify(c - v * (v - 1) * (2 * v - 1) * (3 * v**2 - 3 * v - 1) / 720) == 0

kbs = sp.series(kbar, t, 0, 4).removeO()
print('kbar =', kbs, '+ O(t^4)')
assert sp.simplify(kbs.coeff(t, 1) + sp.Rational(1, 720)) == 0 and kbs.coeff(t, 0) == 0

i2acb2 = sp.integrate(2 * a * c + b**2, (v, 0, 1))
ib = sp.integrate(b, (v, 0, 1))
print('int(2ac+b^2) =', i2acb2, '  int(b) =', ib)
assert i2acb2 == sp.Rational(1, 907200) and ib == sp.Rational(-1, 720)

Psi = sp.expand(sp.integrate(sp.expand((ks - kbs)**2), (v, 0, 1)))
Psi2 = sp.series(Psi, t, 0, 3).removeO()
print('Psi =', Psi2, '+ O(t^3)')
assert sp.simplify(Psi2 - (sp.Rational(1, 30240) - t**2 / 1209600)) == 0
print('OK: the expansion (5.4) for t -> 0 is confirmed')
