"""Remark 4 (Section 8, state-space comparison): structured algorithm vs Kalman filter."""
import json, os, time
import numpy as np
import lokal_yadro as ly
import kalman_bq as kb

df = lambda x: 3 * np.cos(3 * x) + 2 * x      # phi = sin 3x + x^2
rows = []
for s in [1.0, -2.0]:
    for N in [64, 512, 4096, 32768]:
        x = np.linspace(0, 1, N + 1); y = df(x)
        t0 = time.perf_counter()
        w, n2, _ = ly.optimal_d(s, N); mo = w @ y
        ts = time.perf_counter() - t0
        t0 = time.perf_counter()
        me, ve = kb.kalman_exact(s, N, y)
        tk = time.perf_counter() - t0
        rec = dict(sigma=s, N=N, t_struct=ts, t_kalman=tk,
                   mean_exact=abs(me / mo - 1), var_exact=abs(ve / n2 - 1))
        for tau in [1e2, 1e4]:
            mt, vt = kb.kalman_tau(s, N, y, tau)
            rec[f'mean_tau{tau:.0e}'] = abs(mt / mo - 1)
            rec[f'var_tau{tau:.0e}'] = abs(vt / n2 - 1)
        rows.append(rec)
        print(rec)
TAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tables')
os.makedirs(TAB, exist_ok=True)
json.dump(rows, open(os.path.join(TAB, 'kalman_natijalar.json'), 'w'), indent=1)
print('written', os.path.join(TAB, 'kalman_natijalar.json'))
