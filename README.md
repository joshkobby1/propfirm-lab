# propfirm-lab

Backtest simple intraday strategies on 1-minute data, then estimate how often they would pass a prop-firm challenge.

A strategy's average return does not tell you whether it survives a trailing drawdown, a daily loss limit or a best-day rule. This project simulates those rules directly, and compares each result with the same strategy after its edge has been removed.

## What it does

- Tests 144 strategy configurations on Nasdaq 100, S&P 500 and gold: opening-range breakout, opening candle, noise-area momentum, gaps, previous-day high/low, mean reversion, late-day momentum and always-long.
- Fills pessimistically: if a stop and target fall in the same bar, the stop counts. Gaps through a stop fill at the open, and round-trip costs are included.
- Chooses strategies and risk sizes on 2016-2021, then evaluates them on 2022-2026.
- Runs block-bootstrap Monte Carlo simulations of Topstep 50K, FTMO 1-step 100K and FTMO 2-step 100K rules.
- Stress-tests costs, dependence on the best days, nearby parameters and risk size.

## Quick start

Requires Python 3.9 or newer.

```bash
git clone https://github.com/joshkobby1/propfirm-lab.git
cd propfirm-lab
pip install -r requirements.txt

python download.py    # fetch 1-minute bars from HistData.com (slow, resumable)
python prepare.py     # convert them to New York time day matrices
python scan.py        # test every configuration, writes scan.csv
python challenge.py   # simulate the challenges, writes challenge.csv
python stress.py      # robustness checks
```

Market data is not included. It comes from [HistData.com](https://www.histdata.com/), whose terms apply. If a month is not available yet, `download.py` prints an error and moves on.

## Results so far

Estimated pass rates for 2022-2026, equal risk split across three Nasdaq strategies (5-minute candle, 15-minute opening range, noise area):

| Challenge | Risk per day | Pass rate | Same strategy, edge removed |
|---|---|---|---|
| Topstep 50K | $200 | 35% | 17% |
| FTMO 100K 1-step | $500 | 69% | 30% |
| FTMO 100K 2-step | $750 | 61% | 26% |

**The evidence for an edge is weak:**

- None of the 144 configurations reached t > 2 on 2016-2021 data.
- The combined strategy has t = 1.91 on 2022-2026.
- Removing its best 20 of 1,099 days makes the average return negative.
- Allowing for uncertainty in the edge, the FTMO 1-step estimate ranges from 38% to 86%.

Full output is in [scan.csv](scan.csv) and [challenge.csv](challenge.csv).

## Limitations

- Index prices are CFD-style bid quotes, not exchange futures data.
- Costs are fixed per trade and do not widen in volatile markets.
- Challenge rules are simplified and were read in December 2026. Check the firm's current rules.
- The combined strategy assumes each leg's worst moment happens at the same time, which is conservative.

## Files

| File | Purpose |
|---|---|
| `download.py` | Download raw data |
| `prepare.py` | Clean the data and align time zones |
| `engine.py` | Trade simulation and strategies |
| `scan.py` | Test all configurations |
| `challenge.py` | Challenge rules and Monte Carlo |
| `stress.py` | Robustness checks |

## Contributing

Issues and pull requests are welcome. Useful additions include other firms' rules, more instruments, and tests for the fill logic.

## Disclaimer

For research and education only. This is not financial advice, and past results do not predict future results. Not affiliated with Topstep, FTMO or HistData.

## License

[MIT](LICENSE)
