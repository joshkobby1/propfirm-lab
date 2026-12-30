"""Monte Carlo of prop challenges. Rules read from official pages Dec 2026 (help.topstep.com, ftmo.com/en/trading-objectives)."""
import numpy as np, pickle, pandas as pd
rng = np.random.default_rng(7)
RULES = {  # target, max loss, trailing(EOD), lock at start balance, daily loss, best-day share of profit, min trading days
 "Topstep50K": [dict(acct=50e3, tgt=3000, ml=2000, trail=True, lock=True, dl=None, best=.55, mind=2)],
 "FTMO100K_1step": [dict(acct=1e5, tgt=10000, ml=10000, trail=True, lock=False, dl=3000, best=.50, mind=0)],
 "FTMO100K_2step": [dict(acct=1e5, tgt=10000, ml=10000, trail=False, lock=False, dl=5000, best=None, mind=4),
                    dict(acct=1e5, tgt=5000, ml=10000, trail=False, lock=False, dl=5000, best=None, mind=4)]}
FUNDED = {k: [dict(v[-1], tgt=.04*v[-1]["acct"], best=None, mind=0)] for k, v in RULES.items()}  # proxy: grow +4% before a breach

def dollars(legs, risk, micro):
    """legs: list of [day,(pnl,float,risk)] in points. Same $ risk split across legs. micro=$2/pt whole MNQ, max 50 in total."""
    P = F = 0; T = False
    for o in legs:
        q = risk/len(legs)/o[:, 2]
        if micro: q = np.minimum(np.floor(q/2), 50//len(legs))*2
        q = np.nan_to_num(q); P = P+q*np.nan_to_num(o[:, 0]); F = F+q*np.nan_to_num(o[:, 1]); T = T | (q > 0)
    return P, np.minimum(F, P), T    # floats summed: assumes worst moments coincide

def simulate(P, F, T, idx, phases):
    n, H = idx.shape; ph = np.zeros(n, int); st = np.zeros(n, int); days = np.full(n, H)   # st 0 live, 1 pass, 2 fail
    bal = np.zeros(n); peak = np.zeros(n); best = np.zeros(n); nt = np.zeros(n, int)
    g = lambda k: np.array([(p[k] if p[k] is not None else np.inf) for p in phases], float)
    tgt, ml, dl, bs, mind, tr, lk = (g(k) for k in ("tgt", "ml", "dl", "best", "mind", "trail", "lock"))
    for t in range(H):
        d = idx[:, t]; a = st == 0; fl = np.where(tr[ph] > 0, peak, 0)-ml[ph]; fl = np.where(lk[ph] > 0, np.minimum(fl, 0), fl)
        bad = a & ((bal+F[d] <= fl) | (F[d] <= -dl[ph])); st[bad] = 2; days[bad] = t+1; a &= ~bad
        bal[a] += P[d][a]; peak = np.maximum(peak, bal); best = np.maximum(best, np.where(a, P[d], 0)); nt += a & T[d]
        ok = a & (bal >= tgt[ph]) & (nt >= mind[ph]) & (np.isinf(bs[ph]) | (best <= bs[ph]*bal))
        fin = ok & (ph == len(phases)-1); st[fin] = 1; days[fin] = t+1
        nx = ok & ~fin; ph[nx] += 1; bal[nx] = peak[nx] = best[nx] = 0; nt[nx] = 0
    return st, days

def boot(n, H, paths, b=5):
    s = rng.integers(0, n-b, (paths, H//b)); return (s[:, :, None]+np.arange(b)).reshape(paths, -1)

if __name__ == "__main__":
    S = pickle.load(open("data/store.pkl", "rb")); g = lambda f, p: S[("nsxusd", f, p)][1]; days = S[("nsxusd", "always", "side=1")][0]
    A, B, C = g("candle", "w=5 stop=None"), g("orb", "t0=570 w=15 stop=0.5 rr=None"), g("noise", "k=1.25")
    # sanity: buy-open/sell-close engine result vs direct arithmetic with no stop hit
    from engine import Mkt
    m = Mkt("nsxusd"); al = g("always", "side=1"); ns = al[:, 0] > -al[:, 2]*.99; print("engine check max diff", np.nanmax(np.abs((m.O[:, 955]-m.do-m.cost-al[:, 0])[ns])))
    strat = {"5-min candle": [A], "15-min ORB": [B], "noise area": [C], "all three": [A, B, C], "always long": [al]}
    cut = np.searchsorted(days, np.datetime64("2022-01-01")); out = []
    for s, legs in strat.items():
        x = np.nansum([np.nan_to_num(o[cut:, 0]/o[cut:, 2]) for o in legs], 0)/len(legs); eq = x.cumsum()
        print(f"{s:13s} OOS avgR/day {x.mean():.3f} t {x.mean()/x.std()*len(x)**.5:.2f} win {np.mean(x[x!=0]>0):.0%} maxDD {np.max(np.maximum.accumulate(eq)-eq):.1f}R by year",
              {int(y): round(float(x[days[cut:].astype('datetime64[Y]').astype(int)+1970 == y].sum()), 1) for y in range(2022, 2027)})
        for rn, ph in RULES.items():
            tp = rn[0] == "T"; grid = np.array([.1, .15, .2, .25, .35, .5])*2000 if tp else np.array([.25, .5, .75, 1, 1.5, 2])*1000
            H = 500; best = (-1, None)
            for r in grid:     # risk size picked on 2016-21 only
                st, _ = simulate(*(z[15:cut] for z in dollars(legs, r, tp)), boot(cut-15, H, 1500), ph); best = max(best, ((st == 1).mean(), r))
            r = best[1]; P, F, T = (z[cut:] for z in dollars(legs, r, tp)); n = len(P); ix = boot(n, H, 6000)
            st, dy = simulate(P, F, T, ix, ph); z = np.where(T, P-P[T].mean(), P); s0, _ = simulate(z, np.minimum(F, z), T, ix, ph)
            k = np.arange(n-250); sr, _ = simulate(P, F, T, k[:, None]+np.arange(250), ph); fu, _ = simulate(P, F, T, ix, FUNDED[rn])
            out.append(dict(strategy=s, firm=rn, risk=r, IS_pass=best[0], OOS_pass=(st == 1).mean(), fail=(st == 2).mean(), zero_edge=(s0 == 1).mean(),
                            med_days=np.median(dy[st == 1]), hist_1yr_pass=(sr == 1).mean(), then_plus4pct=(fu == 1).mean()))
    pd.set_option("display.width", 220); t = pd.DataFrame(out); t.to_csv("challenge.csv", index=False); print(t.round(2).to_string(index=False))
