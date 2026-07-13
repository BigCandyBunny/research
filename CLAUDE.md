# CLAUDE — AI Collaboration Guide

**Project**: vbtpro — quant research and backtesting on the market-truth lake,
using VectorBT PRO.
**Updated**: July 13, 2026

Global working principles: `~/.claude/CLAUDE.md`. This file overrides it on conflict.

## 1. What this repo is — and is not

vbtpro **reads the lake and does research on it. Nothing else.** It does not
download, ingest, adjust or write market data.

The lake is produced by **trade-flow** (`/mnt/projects/trade-flow`), which owns IBKR
ingestion, PostgreSQL, the feature engine and the export. **Any change to the lake's
contents, schema or features belongs in trade-flow, not here.** `lake/lake_config.json`
only *describes* the contract; nothing in it executes, and editing it changes nothing.

There is no Postgres, Redis, IBKR gateway or frontend in this repo. If you are
reaching for one, you are in the wrong checkout.

## 2. Stack

- **Python 3.12**, pinned by **`.python-version`** — which uv honours for `uv venv`,
  `uv sync` and `uv run`. `requires-python = ">=3.12"` is only an honest floor
  (scipy's); **no dependency forbids 3.13**, so nothing but `.python-version` is
  holding the line. Moving interpreters is `uv venv --python 3.13 && uv sync` — do it
  on purpose: the VBT env is the hard thing to rebuild and nothing here needs 3.13.
- **uv** for packages. **Never pip** — not `pip install`, not `uv pip install`.
- **vectorbtpro** — private, licensed, pinned to a git SSH rev (see §7).
- **hmmlearn** (VBT ships no HMM), pandas, numpy `<2.5`.
- **ruff** (lint + format) · **pyright** (types) · **pytest**.

## 3. Rules

✅ **Always**: complete code (no TODOs or placeholders); type hints on every
function; Google docstrings ending `Author: Leif Naess`; specific exceptions;
tests for new logic, regression tests for bug fixes.

❌ **Never**: pip; bare/broad `except:`; partial solutions; emojis or filler in
code and commits; **any mention of AI tools in commits**.

**The commit trailer.** The Claude Code harness appends `Co-Authored-By: Claude` by
default. **Do not.** The never-mention-AI rule above overrides it — global
`~/.claude/CLAUDE.md` says explicit project instruction wins. Use `Reported-by`
(§5).

## 4. Code standards

- **88-char lines**, enforced by `ruff format`. No second limit.
- `snake_case` / `PascalCase` / `SCREAMING_SNAKE_CASE`; imports grouped
  stdlib → third-party → local (ruff sorts them).
- Classes for stateful components; pure functions for logic.
- **Research scripts are code.** A demo producing a number someone will act on gets
  the same type hints, docstrings and quality pass as anything else.

```python
def realized_vol(close: pd.Series, window: int = 20) -> pd.Series:
    """Rolling standard deviation of log returns.

    Args:
        close: Close prices, indexed by datetime.
        window: Lookback in bars. Not annualized.

    Returns:
        Rolling volatility; the leading `window - 1` rows are NaN.

    Author: Leif Naess
    """
```

## 5. Commands

**Everything runs through `uv run --frozen`.** Bare `python` is not on `$PATH`.

```bash
uv add [--dev] <pkg>                        # never pip
uv run --frozen pytest                      # 47 tests, ~100s
uv run --frozen ruff format .
uv run --frozen ruff check . --fix
uv run --frozen pyright
uv run --frozen python validate_lake.py     # [daily|min5]; omit to check both
uv run --frozen python demo_hmm_regime.py   # [daily|min5]
uv run --frozen python demo_hmm_sizer.py

git commit -m "type: description" --trailer "Reported-by: Leif Naess"
# types: feat fix docs refactor test chore perf
```

## 6. Layout

```text
vbtpro/
├── hmm_regime.py        HMM regime indicator (hmmlearn wrapped in a vbt.IF)
├── sizing.py            causal position-sizing primitives (band, inv-vol, lag)
├── lake_checks.py       pure predicates for the lake contract
├── validate_lake.py     runs lake_checks over the lake
├── demo_hmm_regime.py   regime as an on/off filter
├── demo_hmm_sizer.py    regime as a position sizer, vs a no-HMM control
├── test_*.py            one suite per module, beside it
├── HANDOFF_hmm.md   ⭐  state, findings and dead ends of the HMM work
├── lake/lake_config.json  a DESCRIPTION of the lake contract; not executed
└── Analyses/            scratch analysis
```

No application entrypoint — the demos and `validate_lake.py` are what you run.

**Scripts get a testable seam.** `demo_*.py` and `validate_lake.py` pull the lake at
import, so nothing inside them can be tested. Pure logic goes in a module
(`sizing.py`, `lake_checks.py`) with a sibling test; the script stays thin
orchestration. Both modules exist because the logic was inline and had to be
extracted before it could be covered — **do not put it back**.

## 7. The VBT environment

`vectorbtpro` is private and licensed, installed from a git SSH pin in
`pyproject.toml` (`[tool.uv.sources]`). Keep it uv-tracked and keep the rev pinned.

To reach VBT from another repo, use this venv via the **user-level Jupyter kernel**.
Do not install vectorbtpro into other projects.

## 8. Gotchas that have already cost time

- **Every window parameter is in bars, so nothing transfers across resolutions.**
  `daily/` has ~555 bars; `min5/` has ~43,000, and **78 bars = one 6.5h session**.
  A `refit_every=20` tuned on daily means "refit every 100 minutes" on min5 — that
  one mismatch was a ~20x cost blow-up. **Convert params into sessions before
  reusing them.**
- **Slowness is almost never VBT's fault.** VBT PRO is Numba-accelerated Python —
  there is **no Rust version to switch to**. Its JIT cost is a few fixed seconds at
  import and does not scale with bars. `vbt.IF` dispatches the apply-func once per
  column; everything expensive after that is your own code. **Measure first.**
- **`hmmlearn.predict` runs Viterbi over the whole sequence.** Fitting on all
  history and backtesting the labels is look-ahead bias. See `hmm_regime.py`.
- **Lake columns are lowercase**, deliberately, against VBT's own convention. VBT
  resolves OHLCV case-insensitively, so `data.close` works. Do not "fix" them to
  `Close`.

## 9. The quality gate

`ruff check` is **clean** and must stay clean.

`pyright` sits at **exactly 3 errors**, all third-party stub gaps we cannot fix from
here (pandas' `DataFrame` overloads, hmmlearn's `Optional` `covars_`, `str.format`'s
signature). **If the count grows, the new one is yours.** Never silence them with
blanket rule suppressions — that would hide real typos in the same categories.

Three idioms exist because vbt and pandas-stubs are incomplete. All are deliberate:

- **`cast(pd.DataFrame, data.get("close"))`** — `Data.get` returns a
  `Series | frame | tuple | dict` union, so every downstream attribute trips.
- **`pf: Any = vbt.Portfolio.from_orders(...)`** — vbt generates `total_return`,
  `sharpe_ratio` et al. at *runtime*; no static type can see them and casting to
  `Portfolio` does not help. `Any` is the honest annotation for a dynamically-built
  object, not a suppression. Same reason for `HMMRegime: Any`.
- **`cast` around `DatetimeIndex`** — pandas-stubs omits `.time` and `.dayofweek`,
  and types `Index.astype` as returning `Index`. Cast at the call site, with a
  comment. See `lake_checks.rth_issues`.

## 10. Known drift (2026-07-13)

Both belong to **trade-flow**, which owns the lake. This repo can only observe them.

- **`fracdiff_close` uses a different threshold per resolution** — 1e-3 on daily
  (54-row warm-up), 1e-4 on min5 (281). The 1e-3 exists only because the 281-bar FFD
  window exceeded the then-277-day daily history and made the column all-NaN; min5
  has ~43k bars and no such problem. Reasonable, but **`fracdiff_close` is not
  comparable across resolutions**, and `lake_config.json` documents only the daily
  case.
- **Symbol coverage is not aligned.** AAPL runs ahead of the other 26 symbols in
  *both* resolutions. `ParquetData.pull` unions the index and NaN-fills the
  laggards, silently shortening any cross-sectional study. `validate_lake.py` reports
  it.
