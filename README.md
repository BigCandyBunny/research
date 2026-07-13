# research

Quant research and backtesting on a shared market-truth lake, using
[VectorBT PRO](https://vectorbt.pro/).

This repo is a **read-only consumer of the lake**. It does not download, ingest,
adjust or write market data — that is `trade-flow`'s job (IBKR ingestion,
PostgreSQL, the feature engine, the export). Here we read Parquet from
`$LAKE_ROOT` and do research on it.

## Setup

VectorBT PRO is a **private, licensed** package. You need SSH access to
`polakowo/vectorbt.pro` for the install to resolve.

```bash
uv sync                    # never pip; the vbt rev is pinned in pyproject.toml
cp .env.example .env       # then set LAKE_ROOT (default: /mnt/data/lake)
uv run --frozen python validate_lake.py
```

`validate_lake.py` is the smoke test: if it prints `CLEAN` for every resolution,
the environment and the lake are both good.

## The lake

27 symbols, one Parquet file per symbol, two resolutions. **78 bars = one 6.5h
session** at 5-min.

| resolution | bars/symbol | span |
| --- | --- | --- |
| `$LAKE_ROOT/daily/` | ~555 | 2024-04 → 2026-07 |
| `$LAKE_ROOT/min5/` | ~43,000 | 2024-04 → 2026-07 |

Eleven columns: OHLCV plus `wap`, `trade_count`, `adj_factor`, and three
engineered features (`fracdiff_close`, `realized_vol_20`, `vwap_dev_20`). Column
names are **lowercase** — deliberately, against vbt's own convention; vbt resolves
OHLCV case-insensitively, so `data.close` works.

`lake/lake_config.json` describes the contract a consumer may rely on. Nothing in
it is executed, and editing it changes nothing — to change the lake, change
trade-flow.

## What's here

| file | what |
| --- | --- |
| `hmm_regime.py` | rolling-refit HMM regime indicator (hmmlearn in a `vbt.IF`) |
| `sizing.py` | causal position-sizing primitives (no-trade band, inverse-vol, lag) |
| `lake_checks.py` | pure predicates for the lake contract |
| `validate_lake.py` | runs those checks over the lake — `validate_lake.py [daily\|min5]` |
| `demo_hmm_regime.py` | regime as an on/off filter — `demo_hmm_regime.py [daily\|min5]` |
| `demo_hmm_sizer.py` | regime as a position sizer, against a no-HMM control |
| [`HANDOFF_hmm.md`](HANDOFF_hmm.md) | full state, findings and dead ends of the HMM work |

Tests sit beside the module they cover. Scripts pull the lake at import, so any
logic worth testing gets extracted into a module first.

## Findings so far

**The HMM regime indicator works as a volatility classifier and fails as a
trading signal.** Both are worth knowing; the second is the one people waste time
rediscovering.

It cleanly separates calm from volatile bars: state 1 carries **2.1–2.2× the
realized volatility** of state 0 on 5-min data, measured against a column the
model never sees. But:

- **As an on/off filter** ("hold only in the calm regime") it fires ~500 round
  trips per symbol over two years and goes **negative on every symbol** at 5bps a
  side.
- **As a position sizer** it is beaten on every symbol by plain vol-targeting off
  `realized_vol_20` with **no HMM at all** — and beaten at zero fees too, so it is
  not a cost artefact. A 2-state HMM buckets risk into calm/wild and throws away
  the magnitude, which is exactly what a sizer needs.
- **Buy-and-hold beats all of it.** The sample is a two-year bull run, so anything
  that reduces exposure reduces return.

So: for anything that needs a *number*, use `realized_vol_20` directly. The HMM is
only worth its cost where a genuinely **discrete** state is required — switching
between two different strategies, say — not where a magnitude is.

See [`HANDOFF_hmm.md`](HANDOFF_hmm.md) for the numbers and the dead ends.

## Two traps this repo has already paid for

**Every window parameter is in bars, so nothing transfers across resolutions.**
`refit_every=20` is sane on daily bars and means "refit every 100 minutes" on
5-min bars. That single mismatch was a ~20× cost blow-up (~47 min/symbol vs ~5).
Convert parameters into *sessions* before reusing them.

**Slowness is almost never VBT's fault.** VBT PRO is Numba-accelerated Python
(there is no Rust version to switch to), and its JIT cost is a fixed few seconds
at import that does not scale with bars. `vbt.IF` dispatches the apply-func once
per column; everything expensive after that is your own code. Measure first.

## Quality

```bash
uv run --frozen pytest            # 47 tests
uv run --frozen ruff format .
uv run --frozen ruff check .
uv run --frozen pyright           # 3 residual errors, all third-party stub gaps
```

Conventions and the reasoning behind them live in [`CLAUDE.md`](CLAUDE.md).
