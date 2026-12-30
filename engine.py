import numpy as np
from pathlib import Path
R = Path(__file__).parent
# round-trip cost in points: spread/slippage both ways + commission (index CFDs and micro futures land in a similar place)
COST = {"nsxusd": 2.0, "spxusd": 0.75, "xauusd": 0.40}

class Mkt:
    def __init__(s, sym):
        z = np.load(R/"data"/f"{sym}.npz"); X = z["X"].astype("float64"); s.sym, s.days, s.cost = sym, z["days"], COST[sym]
        s.O, s.H, s.L, s.C = (X[:, :, i] for i in range(4)); s.n = len(X)
        s.dh, s.dl, s.dc, s.do = s.H[:, 570:960].max(1), s.L[:, 570:960].min(1), s.C[:, 959], s.O[:, 570]
        tr = s.dh - s.dl; s.atr = np.full(s.n, np.nan)
        for i in range(14, s.n): s.atr[i] = tr[i-14:i].mean()          # only past days

def trade(m, d, i, side, px, stop, tgt, end, intrabar):
    """One trade from minute i, flat at open of minute `end`. Returns pnl, worst floating pnl (points, after cost), exit minute.
    Pessimistic: if stop and target are in the same bar the stop counts, gaps fill at the open, no target on an intrabar entry bar."""
    o, hi, lo = m.O[d, i:end], m.H[d, i:end], m.L[d, i:end]
    if side < 0: o, hi, lo = -o, -lo, -hi
    p, s = side*px, side*stop; hs = lo <= s; ks = hs.argmax() if hs.any() else 10**6; kt = 10**6
    if tgt is not None:
        ht = hi >= side*tgt
        if intrabar: ht[0] = False
        if ht.any(): kt = ht.argmax()
    if ks <= kt and ks < 10**6:
        f = s if (ks == 0) else min(s, o[ks]); return f-p-m.cost, min(f-p, 0)-m.cost, i+ks
    if kt < 10**6: return side*tgt-p-m.cost, min(lo[:kt+1].min()-p, 0)-m.cost, i+kt
    return side*m.O[d, end]-p-m.cost, min(lo.min()-p, 0)-m.cost, end

def first_break(m, d, a, b, up, dn):
    """First minute in [a,b) trading through up/dn. (minute, side, fill) or None; bars touching both sides are skipped as ambiguous."""
    x, y = m.H[d, a:b] > up, m.L[d, a:b] < dn; z = x | y
    if not z.any(): return None
    k = z.argmax()
    if x[k] and y[k]: return None
    return (a+k, 1, max(up, m.O[d, a+k])) if x[k] else (a+k, -1, min(dn, m.O[d, a+k]))

# every strategy: f(m, d, **params) -> (pnl, worst floating, risk points) or None
def orb(m, d, t0, w, stop, rr, side=0):
    h, l = m.H[d, t0:t0+w].max(), m.L[d, t0:t0+w].min(); b = first_break(m, d, t0+w, t0+w+150, h, l)
    if b is None or (side and b[1] != side): return None
    i, s, px = b; r = (h-l)*stop + abs(px-(h if s > 0 else l))
    if r < 4*m.cost: return None
    p, f, _ = trade(m, d, i, s, px, px-s*r, None if rr is None else px+s*rr*r, 955, True); return p, f, r

def candle(m, d, w, stop):
    o, c = m.O[d, 570], m.C[d, 569+w]; s = np.sign(c-o); i = 570+w
    if s == 0: return None
    px = m.O[d, i]; r = stop*m.atr[d] if stop else (px-m.L[d, 570:i].min() if s > 0 else m.H[d, 570:i].max()-px)
    if not r > 4*m.cost: return None
    p, f, _ = trade(m, d, i, s, px, px-s*r, None, 955, False); return p, f, r

def noise(m, d, k, look=14):
    """Zarattini/Aziz/Barbon-style 'noise area' momentum: trade when price leaves its normal range for that time of day."""
    if d < look: return None
    ck = np.arange(600, 955, 30); mv = np.abs(m.C[d-look:d][:, ck-1]/m.do[d-look:d, None]-1).mean(0)*k
    up, dn = max(m.do[d], m.dc[d-1])*(1+mv), min(m.do[d], m.dc[d-1])*(1-mv); tw = m.C[d, 570:960].cumsum()/np.arange(1, 391)
    pos, px, tot, worst, any_ = 0, 0., 0., 0., False
    for j, t in enumerate(ck):
        c = m.C[d, t-1]; v = tw[t-571]
        want = 1 if c > max(up[j], v) else -1 if c < min(dn[j], v) else 0
        if pos and want != pos:
            tot += pos*(m.O[d, t]-px)-m.cost; pos = 0
        if want and pos == 0: pos, px, any_ = want, m.O[d, t], True
        if pos:
            e = min(t+30, 955); a = m.L[d, t:e].min() if pos > 0 else m.H[d, t:e].max(); worst = min(worst, tot+pos*(a-px)-m.cost)
    if pos: tot += pos*(m.O[d, 955]-px)-m.cost
    return (tot, min(worst, tot), .5*m.atr[d]) if any_ else None

def late(m, d, ref):
    s = np.sign(m.C[d, ref-1]-m.dc[d-1]); r = .25*m.atr[d]; px = m.O[d, 930]
    if s == 0: return None
    p, f, _ = trade(m, d, 930, s, px, px-s*r, None, 959, False); return p, f, r

def gap(m, d, g, follow):
    x = m.do[d]-m.dc[d-1]
    if abs(x) < g*m.atr[d]: return None
    s = np.sign(x)*(1 if follow else -1); px = m.do[d]; r = max(abs(x), .25*m.atr[d])
    p, f, _ = trade(m, d, 570, s, px, px-s*r, None if follow else m.dc[d-1], 955, False); return p, f, r

def pdhl(m, d, stop):
    if not m.dl[d-1] < m.do[d] < m.dh[d-1]: return None
    b = first_break(m, d, 570, 870, m.dh[d-1], m.dl[d-1])
    if b is None: return None
    i, s, px = b; r = stop*m.atr[d]; p, f, _ = trade(m, d, i, s, px, px-s*r, None, 955, True); return p, f, r

def revert(m, d, k):
    tw = m.C[d, 570:960].cumsum()/np.arange(1, 391); c = m.C[d, 630:870]; z = (c-tw[60:300])/m.atr[d]; h = np.abs(z) > k
    if not h.any(): return None
    j = h.argmax(); s = -np.sign(z[j]); i = 631+j; px = m.O[d, i]; r = .3*m.atr[d]
    p, f, _ = trade(m, d, i, s, px, px-s*r, tw[60+j], 955, False); return p, f, r

def always(m, d, side):
    px = m.do[d]; r = .5*m.atr[d]; p, f, _ = trade(m, d, 570, side, px, px-side*r, None, 955, False); return p, f, r

def configs(sym):
    c = [("orb", dict(t0=t0, w=w, stop=st, rr=rr)) for t0 in ((180, 500, 570) if sym == "xauusd" else (570,)) for w in (5, 15, 30, 60) for st in (1, .5) for rr in (None, 2)]
    c += [("candle", dict(w=w, stop=s)) for w in (5, 15, 30) for s in (None, .25)]
    c += [("noise", dict(k=k)) for k in (.75, 1, 1.25)] + [("late", dict(ref=r)) for r in (600, 930)]
    c += [("gap", dict(g=g, follow=f)) for g in (.2, .4) for f in (False, True)]
    c += [("pdhl", dict(stop=s)) for s in (.25, .5)] + [("revert", dict(k=k)) for k in (.4, .6)]
    if sym == "xauusd": c += [("orb", dict(t0=0, w=180, stop=st, rr=rr)) for st in (1, .5) for rr in (None, 2)]
    return c + [("always", dict(side=1))]

def run(m, fam, kw):
    """Per-day array [pnl, worst floating, risk] in points; nan = no trade."""
    out = np.full((m.n, 3), np.nan); f = globals()[fam]
    for d in range(15, m.n):
        r = f(m, d, **kw)
        if r is not None: out[d] = r
    return out
