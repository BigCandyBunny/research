"""Run the rolling-refit HMM regime indicator on the lake and sanity-check it.

Validation is against `realized_vol_20`, a column the lake ships and the model
never sees -- state 0 should land on the quieter bars.

Usage:  python demo_hmm_regime.py [min5|daily]

Every window parameter is in *bars*, so each resolution needs its own tuning.
The daily numbers do not transfer: `refit_every=20` on 5-min bars means refitting
the model every 100 minutes, which is both meaningless as a regime model and
about 20x more EM fits than the run can afford (~47 min a symbol, vs ~5).
"""

import os
import sys
import time
from pathlib import Path
from typing import Any, cast

import pandas as pd
from dotenv import load_dotenv
from vectorbtpro import vbt

from hmm_regime import WARMUP, HMMRegime

# vbt's `Data.get` is declared as returning a Series|frame|tuple|dict union and its
# Portfolio constructors return a preparer union, so every attribute access
# downstream trips pyright. Casting at the boundary states what we actually get
# back, once, instead of scattering ignores through the script.

# One 6.5h session is 78 bars at 5-min. Windows are chosen in sessions, not bars:
# train on ~25 sessions before the first label, refit weekly, measure vol over a
# session. On daily bars a "session" is one bar, which is where the old defaults
# came from.
RESOLUTIONS = {
    "daily": dict(train_size=120, refit_every=20, vol_window=20, freq="1d"),
    "min5": dict(train_size=2000, refit_every=390, vol_window=78, freq="5min"),
}

res = sys.argv[1] if len(sys.argv) > 1 else "min5"
if res not in RESOLUTIONS:
    sys.exit(f"unknown resolution {res!r}; pick one of {list(RESOLUTIONS)}")
cfg = RESOLUTIONS[res]
freq = cfg.pop("freq")

load_dotenv(Path(__file__).parent / ".env")
LAKE = Path(os.environ.get("LAKE_ROOT", "/mnt/data/lake")) / res
SYMBOLS = ["AAPL", "GOOGL", "NVDA", "AMZN"]

data = vbt.ParquetData.pull(SYMBOLS, paths=[LAKE / f"{s}.parquet" for s in SYMBOLS])
close = cast(pd.DataFrame, data.get("close"))
print(
    f"{res}: {close.shape[0]} bars x {close.shape[1]} symbols "
    f"({close.index[0]:%Y-%m-%d %H:%M} -> {close.index[-1]:%Y-%m-%d %H:%M})"
)
print(f"params: {cfg}\n")

# hmmlearn's EM and Viterbi both release the GIL, so threads actually parallelise
# here; one thread per symbol.
t0 = time.perf_counter()
hmm = HMMRegime.run(close, n_states=2, **cfg, execute_kwargs=dict(engine="threadpool"))
print(f"labelled in {time.perf_counter() - t0:.0f}s\n")

regime = hmm.regime.droplevel(list(range(hmm.regime.columns.nlevels - 1)), axis=1)

print("=== bars per state (-1 = warm-up, 0 = calm, 1 = volatile) ===")
counts = regime.apply(lambda c: c.value_counts()).fillna(0).astype(int)
print(counts.sort_index().to_string(), "\n")

print("=== mean realized_vol_20 by state (the model never sees this column) ===")
rv = cast(pd.DataFrame, data.get("realized_vol_20"))
rows: dict[str, dict[str, float]] = {}
for sym in SYMBOLS:
    r, v = regime[sym], rv[sym]
    rows[sym] = {f"state {s}": v[r == s].mean() for s in (0, 1) if (r == s).any()}
    rows[sym]["ratio"] = rows[sym].get("state 1", float("nan")) / rows[sym]["state 0"]
print(pd.DataFrame(rows).T.to_string(float_format=lambda x: f"{x:.4f}"), "\n")

print("=== last 5 bars ===")
print(regime.tail().to_string(), "\n")

print("=== regime as a filter: buy-and-hold vs hold-only-in-calm ===")
labelled = (regime != WARMUP).all(axis=1)
close_l, regime_l = close[labelled], regime[labelled]

# The regime for bar t is known at bar t's close, so act on it at t+1.
in_calm = (regime_l == 0).shift(1).fillna(False)

# `Any`, not `Portfolio`: vbt generates `total_return`/`sharpe_ratio` at runtime, so
# no static type can see them and a cast to Portfolio would not help.
pf_hold: Any = vbt.Portfolio.from_holding(close_l, init_cash=10_000, freq=freq)
pf_calm: Any = vbt.Portfolio.from_signals(
    close_l,
    entries=in_calm & ~in_calm.shift(1).fillna(False),
    exits=~in_calm & in_calm.shift(1).fillna(False),
    init_cash=10_000,
    freq=freq,
)
comparison = pd.DataFrame(
    {
        "buy & hold": pf_hold.total_return,
        "calm only": pf_calm.total_return,
        "calm-only Sharpe": pf_calm.sharpe_ratio,
        "b&h Sharpe": pf_hold.sharpe_ratio,
    }
)
print(comparison.to_string(float_format=lambda x: f"{x:.3f}"))
print(f"\n({labelled.sum()} labelled bars)")
