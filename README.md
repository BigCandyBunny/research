# research

Quant research and backtesting on a shared market-truth lake, using
[VectorBT PRO](https://vectorbt.pro/).

This repo **reads the lake and does research on it. Nothing else.** It does not
download, ingest, adjust or write market data — that is `trade-flow`'s job (IBKR
ingestion, PostgreSQL, the feature engine, the export).

## Setup

VectorBT PRO is a **private, licensed** package. The install only resolves if you
have SSH access to `polakowo/vectorbt.pro`.

```bash
uv sync                                      # never pip; the vbt rev is pinned
cp .env.example .env                         # LAKE_ROOT defaults to /mnt/data/lake
uv run --frozen python validate_lake.py
```

`validate_lake.py` is the smoke test. If it prints **`CLEAN`** for every resolution,
the environment and the lake are both good.

Python 3.12, pinned by vectorbtpro's numba stack — `uv` will fetch it. Everything
runs through `uv run --frozen`; there is no bare `python` on `$PATH`.

## The lake

27 symbols, one Parquet file per symbol, two resolutions. **78 bars = one 6.5h
session** at 5-min.

| resolution | bars/symbol | span |
| --- | --- | --- |
| `$LAKE_ROOT/daily/` | ~555 | 2024-04 → 2026-07 |
| `$LAKE_ROOT/min5/` | ~43,000 | 2024-04 → 2026-07 |

Eleven columns: OHLCV plus `wap`, `trade_count`, `adj_factor`, and three engineered
features (`fracdiff_close`, `realized_vol_20`, `vwap_dev_20`). Column names are
**lowercase** — deliberately, against vbt's own convention. vbt resolves OHLCV
case-insensitively, so `data.close` works.

`lake/lake_config.json` describes the contract a consumer may rely on. Nothing in it
executes, and editing it changes nothing — **to change the lake, change trade-flow.**

### Two things to know before you build on it

- **`fracdiff_close` is not comparable across resolutions.** It is computed with
  threshold 1e-3 on daily (54-row warm-up) but 1e-4 on min5 (281). `lake_config.json`
  documents only the daily case.
- **Symbol coverage is not aligned.** AAPL runs ahead of the other 26 symbols in both
  resolutions, so `ParquetData.pull` unions the index and NaN-fills the laggards —
  silently shortening any cross-sectional study. `validate_lake.py` reports it.

## What's here

| file | what |
| --- | --- |
| `hmm_regime.py` | rolling-refit HMM regime indicator (hmmlearn in a `vbt.IF`) |
| `sizing.py` | causal position-sizing primitives (no-trade band, inverse-vol, lag) |
| `lake_checks.py` | pure predicates for the lake contract |
| `validate_lake.py` | runs those checks — `validate_lake.py [daily\|min5]` |
| `demo_hmm_regime.py` | regime as an on/off filter — `demo_hmm_regime.py [daily\|min5]` |
| `demo_hmm_sizer.py` | regime as a position sizer, against a no-HMM control |
| [`HANDOFF_hmm.md`](HANDOFF_hmm.md) | full findings and dead ends of the HMM work |

Tests sit beside the module they cover. Scripts pull the lake at import, so logic
worth testing gets extracted into a module first.

## Findings so far

**The HMM regime indicator works as a volatility classifier and fails as a trading
signal.** The second half is the one people waste time rediscovering.

It separates calm from volatile bars cleanly: state 1 carries **2.1–2.2× the realized
volatility** of state 0 on 5-min data, measured against a column the model never sees.
But:

- **As an on/off filter** ("hold only in the calm regime") it fires ~500 round trips
  per symbol over two years and goes **negative on every symbol** at 5bps a side.
- **As a position sizer** it is beaten on every symbol by plain vol-targeting off
  `realized_vol_20` with **no HMM at all** — and beaten at zero fees too, so it is not
  a cost artefact.
- **Buy-and-hold beats all of it.** The sample is a two-year bull run, so anything
  that reduces exposure reduces return.

The reason the sizer fails is the useful part: **a sizer needs the magnitude of risk,
and a 2-state HMM throws the magnitude away** by bucketing it into calm/wild.
`realized_vol_20` keeps it. Discretization is pure information loss for that job.

So — for anything that needs a *number*, use `realized_vol_20` directly. The HMM only
earns its cost where a genuinely **discrete** state is required, such as switching
between two different strategies.

See [`HANDOFF_hmm.md`](HANDOFF_hmm.md) for the numbers and the dead ends.

## Two traps this repo has already paid for

**Every window parameter is in bars, so nothing transfers across resolutions.**
`refit_every=20` is sane on daily and means "refit every 100 minutes" on 5-min bars.
That one mismatch was a ~20× cost blow-up (~47 min/symbol vs ~5). Convert parameters
into *sessions* before reusing them.

**Slowness is almost never VBT's fault.** VBT PRO is Numba-accelerated Python — there
is no Rust version to switch to — and its JIT cost is a few fixed seconds at import
that does not scale with bars. `vbt.IF` dispatches the apply-func once per column;
everything expensive after that is your own code. Measure first.

## Quality

```bash
uv run --frozen pytest              # 47 tests, ~2 min
uv run --frozen ruff format .
uv run --frozen ruff check .
uv run --frozen pyright             # exactly 3 errors, all third-party stub gaps
```

Conventions, and the reasoning behind them, live in [`CLAUDE.md`](CLAUDE.md).
