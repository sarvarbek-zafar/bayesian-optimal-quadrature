"""Equal-budget comparison for the neural-network integrands (data of T7/T7b).
Evaluations: optimal formula with N cells uses N+1 values of f and N+1 of f' (2N+2);
Simpson N+1, Gauss-2 N, Gauss-4 N values of f; Euler--Maclaurin and Q_end N+1 values of f and 2 of f'."""
import json, os
import numpy as np
TAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tables')
d = json.load(open(os.path.join(TAB, 'natijalar.json')))
out = []
for key, urug in [('T7_tarmoq', '0--19'), ('T7b_tarmoq', '20--39')]:
    for vazn in [None, 4]:
        R = [r for r in d[key] if r['vazn'] == vazn]
        for N in [16, 32]:
            opt = [r['R'] for r in R if r['N'] == N]
            oth = {m: [r[m] for r in R if r['N'] == 2 * N] for m in ['Simpson', 'Gauss-2', 'Eyler--Makloren', 'Q_end', 'Gauss-4']}
            rec = dict(urug=urug, vazn=vazn, N=N, opt=float(np.median(opt)),
                       **{m: float(np.median(v)) for m, v in oth.items()})
            out.append(rec); print(rec)
json.dump(out, open(os.path.join(TAB, 'teng_budjet.json'), 'w'), indent=1)
