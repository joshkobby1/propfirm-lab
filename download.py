"""Polite, resumable download of HistData.com free 1-minute bars (bid, timestamps in fixed EST = UTC-5)."""
import re, time, http.cookiejar, urllib.parse, urllib.request
from pathlib import Path
OUT = Path(__file__).parent / "data_raw"; OUT.mkdir(exist_ok=True)
op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
op.addheaders = [("User-Agent", "Mozilla/5.0")]
jobs = [(p, str(y), str(y)) for p in ("nsxusd", "xauusd", "spxusd") for y in range(2016, 2026)]
jobs += [(p, f"2026/{m}", f"2026{m:02d}") for p in ("nsxusd", "xauusd", "spxusd") for m in range(1, 13)]
for pair, path, tag in jobs:
    f = OUT / f"{pair}_{tag}.zip"
    if f.exists(): continue
    url = f"https://www.histdata.com/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/{pair}/{path}"
    for k in range(3):
        try:
            h = op.open(url, timeout=60).read().decode("utf8", "ignore")
            v = {n: re.search(rf'id="{n}" value="([^"]*)"', h).group(1) for n in ("tk", "date", "datemonth", "platform", "timeframe", "fxpair")}
            b = op.open(urllib.request.Request("https://www.histdata.com/get.php", urllib.parse.urlencode(v).encode(), {"Referer": url}), timeout=180).read()
            if b[:2] != b"PK": raise ValueError(f"not a zip: {b[:60]!r}")
            f.write_bytes(b); print(f.name, len(b), flush=True); break
        except Exception as e: print(pair, tag, repr(e), flush=True)
        time.sleep(3)
    time.sleep(1.5)
