"""Regime as a position *sizer* rather than an on/off switch — and its control.

The on/off filter (`demo_hmm_regime.py`) died on turnover: ~500 round trips a
symbol and negative returns after 5bps. A sizer only trades the *delta* in weight,
so cost scales with |dw| instead of with a full round trip.

The control is the whole point of this script. `E` is plain vol-targeting off the
lake's `realized_vol_20` with no HMM anywhere. If the HMM can't beat E, it is not
earning its keep — and it doesn't. See HANDOFF_hmm.md.

Usage:  python demo_hmm_sizer.py
"""

import os
from pathlib import Path
from typing import Any, cast

import pandas as pd
from dotenv import load_dotenv
from vectorbtpro import vbt

from hmm_regime import WARMUP, HMMRegime
from sizing import inverse_vol_weights, no_trade_band, regime_sigma, to_causal

# vbt's `Data.get` and its Portfolio constructors return untyped unions; cast at
# the boundary once rather than scattering ignores through the script.

load_dotenv(Path(__file__).parent / ".env")
LAKE = Path(os.environ.get("LAKE_ROOT", "/mnt/data/lake")) / "min5"
SYMBOLS = ["AAPL", "GOOGL", "NVDA", "AMZN"]
FEES = 0.0005  # per side; the on/off filter was already dead at this level
BAND = 0.20  # no-trade band width

data = vbt.ParquetData.pull(SYMBOLS, paths=[LAKE / f"{s}.parquet" for s in SYMBOLS])
close = cast(pd.DataFrame, data.get("close"))
rv = cast(pd.DataFrame, data.get("realized_vol_20"))

hmm = HMMRegime.run(
    close,
    n_states=2,
    train_size=2000,
    refit_every=390,
    vol_window=78,
    execute_kwargs=dict(engine="threadpool"),
)
regime = hmm.regime.droplevel(list(range(hmm.regime.columns.nlevels - 1)), axis=1)

# Drop the warm-up: bars with no regime label, or no realized vol to size against.
ok = (regime != WARMUP).all(axis=1) & rv.notna().all(axis=1)
close = cast(pd.DataFrame, close[ok])
rv = cast(pd.DataFrame, rv[ok])
regime = cast(pd.DataFrame, regime[ok])

# The HMM's smoothed risk estimate: realized vol pooled within each regime,
# expanding so it never sees the future. `rv` itself is the unsmoothed comparison.
sigma_state = regime_sigma(rv, regime, states=[0, 1])

hmm_sizer = inverse_vol_weights(rv, sigma_state)
vol_target = inverse_vol_weights(rv, rv)

# The band is the diagnostic that settles this script: it barely touches the HMM
# sizer (whose turnover is regime *flips*, too big to sit inside any sane band)
# while cutting the raw vol-target's turnover by ~45% -- and with it, E overtakes D.
strategies = {
    "B hmm on/off": (regime == 0).astype(float),
    "C hmm 1.0/0.3": (regime == 0).astype(float).replace(0.0, 0.3),
    "D hmm inv-vol": hmm_sizer,
    "D hmm inv-vol +band": no_trade_band(hmm_sizer, BAND),
    "E vol-target (no hmm)": vol_target,
    "E vol-target +band": no_trade_band(vol_target, BAND),
}

rows = []
for name, w in strategies.items():
    w = to_causal(w)  # a target set at t's close can only be traded at t+1
    turnover = w.diff().abs().sum()
    # `Any`, not `Portfolio`: vbt generates `total_return`/`sharpe_ratio` at runtime,
    # so no static type can see them and a cast to Portfolio would not help.
    pf: Any = vbt.Portfolio.from_orders(
        close,
        size=w,
        size_type="targetpercent",
        init_cash=10_000,
        fees=FEES,
        freq="5min",
    )
    for sym in SYMBOLS:
        rows.append(
            dict(
                strategy=name,
                symbol=sym,
                ret=pf.total_return[sym],
                sharpe=pf.sharpe_ratio[sym],
                turnover=turnover[sym],
            )
        )

bh: Any = vbt.Portfolio.from_holding(close, init_cash=10_000, fees=FEES, freq="5min")
for sym in SYMBOLS:
    rows.append(
        dict(
            strategy="A buy & hold",
            symbol=sym,
            ret=bh.total_return[sym],
            sharpe=bh.sharpe_ratio[sym],
            turnover=1.0,
        )
    )

df = pd.DataFrame(rows)
print(f"\n=== {len(close)} bars, fees {FEES:.2%}/side ===")
for metric, fmt in (("ret", "{:7.3f}"), ("sharpe", "{:7.2f}"), ("turnover", "{:7.0f}")):
    print(f"\n-- {metric} --")
    print(
        df.pivot(index="strategy", columns="symbol", values=metric)[SYMBOLS].to_string(
            float_format=fmt.format
        )
    )
print("\nBuy & hold wins every column. Once turnover is controlled fairly with a")
print("band, plain vol-targeting (E) beats the HMM sizer (D) on every symbol.")
