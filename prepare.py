"""data_raw/*.zip -> data/<sym>.npz : [day, minute-of-day 00:00..16:59 New York] OHLC matrices.
Verified against the daily market break: raw clock is New York time to 2018, London minus 5h from 2019."""
import zipfile
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).parent; (R/"data").mkdir(exist_ok=True)
for s in ("nsxusd", "spxusd", "xauusd"):
    keep = {}; start = 180 if s == "xauusd" else 570   # gold also needs a clean London morning
    for f in sorted((R/"data_raw").glob(f"{s}_*.zip")):
        z = zipfile.ZipFile(f); n = [x for x in z.namelist() if x.endswith(".csv")][0]
        d = pd.read_csv(z.open(n), sep=";", header=None, names=["t","o","h","l","c"], usecols=range(5), dtype={k: "float32" for k in "ohlc"})
        t = pd.DatetimeIndex(pd.to_datetime(d.pop("t"), format="%Y%m%d %H%M%S"))
        kw = dict(ambiguous="NaT", nonexistent="NaT")
        if t[0].year <= 2018: ny = t.tz_localize("America/New_York", **kw)
        else: ny = (t + pd.Timedelta(hours=5)).tz_localize("Europe/London", **kw).tz_convert("America/New_York")
        d.index = ny.tz_localize(None); d = d[d.index.notna()]; d = d[~d.index.duplicated()].sort_index()
        m = (d.index.hour*60 + d.index.minute).values; day = d.index.normalize(); a = d.values
        ok = (m < 1020) & (day.dayofweek < 5); m, day, a = m[ok], day[ok], a[ok]
        for dd, ix in pd.Series(np.arange(len(m))).groupby(day.values).indices.items():
            mi = m[ix]; q = mi[(mi >= start) & (mi < 960)]
            if len(q) < 100 or q[0] > start+5 or q[-1] < 954 or np.diff(q).max() > 15: continue
            M = np.full((1020, 4), np.nan, "float32"); M[mi] = a[ix]
            c = pd.Series(M[:, 3]).ffill().values; e = np.isnan(M[:, 0]); M[e] = c[e][:, None]
            keep[pd.Timestamp(dd)] = M
    k = sorted(keep); X = np.stack([keep[x] for x in k]); np.savez(R/"data"/f"{s}.npz", X=X, days=np.array(k, dtype="datetime64[D]"))
    print(s, X.shape, pd.Series(k).dt.year.value_counts().sort_index().to_dict(), flush=True)
