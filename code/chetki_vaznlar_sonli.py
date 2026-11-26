"""Theorem (End weights): numerical check of C_{0,1}, C_{N,1} asymptotics."""
import math
import lokal_yadro as ly
r3 = math.sqrt(3)
for s in [0.5, 1, 2, -1]:
    for N in [32, 64, 128, 256]:
        h = 1 / N
        w, _, _ = ly.optimal_d(s, N)
        p0 = h*h/12 - s*(3-r3)*h**3/720
        pN = -h*h/12 - s*(3-r3)*h**3/720
        print(f"sigma={s:5} N={N:4}  (C0-p0)/h^4={(w[0]-p0)/h**4:.4e}  (CN-pN)/h^4={(w[-1]-pN)/h**4:.4e}"
              f"  limit={-(r3-1)*s*s/1440:.4e}")
