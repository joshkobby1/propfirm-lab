import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import challenge as ch
from engine import *
m = Mkt("nsxusd"); cut = np.searchsorted(m.days, np.datetime64("2022-01-01")); K = [("candle", dict(w=5, stop=None)), ("orb", dict(t0=570, w=15, stop=.5, rr=None)), ("noise", dict(k=1.25))]
def R(legs): return np.nansum([np.nan_to_num(o[:, 0]/o[:, 2]) for o in legs], 0)/len(legs)
ts = lambda x: f"{x.mean():+.3f}R t={x.mean()/x.std()*len(x)**.5:+.2f}"
print("COST (pts round trip) -> combined avg R/day, 2016-21 | 2022-26")
for c in (1, 2, 3, 4):
    m.cost = c; L = [run(m, f, k) for f, k in K]; x = R(L); print(c, ts(x[15:cut]), "|", ts(x[cut:]))
    if c == 2: base = L
m.cost = 2; x = R(base)[cut:]
for k in (5, 10, 20): print(f"drop best {k} of {len(x)} days:", ts(np.sort(x)[:-k]))
s = pd.read_csv("scan.csv"); q = s[(s.sym == "nsx") & s.fam.isin(["candle", "orb", "noise"])]
print("neighbours: positive avg in IS", (q.IS_R > 0).sum(), "OOS", (q.OOS_R > 0).sum(), "both", ((q.IS_R > 0) & (q.OOS_R > 0)).sum(), "of", len(q)); print(q.round(2).to_string(index=False))
print("\nPASS RATE vs RISK, combined, 2022-26, [5-95% range given edge uncertainty], zero-edge")
for rn, risks in (("Topstep50K", (200, 300, 400, 600)), ("FTMO100K_1step", (500, 750, 1000)), ("FTMO100K_2step", (500, 750, 1000, 1500))):
    for r in risks:
        P, F, T = (z[cut:] for z in ch.dollars(base, r, rn[0] == "T")); n = len(P); H = 500; ph = ch.RULES[rn]
        st, dy = ch.simulate(P, F, T, ch.boot(n, H, 5000), ph); Z = np.where(T, P-P[T].mean(), P); s0, _ = ch.simulate(Z, np.minimum(F, Z), T, ch.boot(n, H, 5000), ph)
        o = []
        for _ in range(60):   # resample the history itself, then rerun the challenge
            j = ch.boot(n, n//5*5, 1)[0]; a, _ = ch.simulate(P[j], F[j], T[j], ch.boot(len(j), H, 500), ph); o.append((a == 1).mean())
        print(f"{rn:15s} ${r:<5d} pass {(st==1).mean():.0%} [{np.quantile(o,.05):.0%}-{np.quantile(o,.95):.0%}] zero-edge {(s0==1).mean():.0%} median days {np.median(dy[st==1]):.0f} traded {T.mean():.0%}")
