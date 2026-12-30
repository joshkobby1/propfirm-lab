import numpy as np, pandas as pd, pickle
from engine import *
rows, store = [], {}
for sym in COST:
    m = Mkt(sym); is_ = m.days < np.datetime64("2022-01-01")
    for fam, kw in configs(sym):
        o = run(m, fam, kw); r = o[:, 0]/o[:, 2]; row = dict(sym=sym[:3], fam=fam, p=" ".join(f"{k}={v}" for k, v in kw.items()))
        for nm, q in (("IS", is_), ("OOS", ~is_)):
            x = r[q & ~np.isnan(r)]; row |= {nm+"_n": len(x), nm+"_R": x.mean(), nm+"_t": x.mean()/x.std()*len(x)**.5}
        rows.append(row); store[(sym, fam, row["p"])] = (m.days, o)
    print(sym, "done", flush=True)
t = pd.DataFrame(rows); t.to_csv("scan.csv", index=False); pickle.dump(store, open("data/store.pkl", "wb"))
pd.set_option("display.width", 200); print(len(t), "configs; IS t>2:", (t.IS_t > 2).sum(), " of those OOS t>1:", ((t.IS_t > 2) & (t.OOS_t > 1)).sum())
print("corr IS_t/OOS_t", t[["IS_t", "OOS_t"]].corr().iloc[0, 1].round(2))
print("\nBEST CONFIG PER FAMILY, CHOSEN ON 2016-21 ONLY"); print(t.loc[t.groupby(["sym", "fam"]).IS_t.idxmax()].sort_values("IS_t", ascending=False).round(3).to_string(index=False))
