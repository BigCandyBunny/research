# CLAUDE — AI Collaboration Guide

**Project**: vbtpro — quant research and backtesting on the market-truth lake,
using VectorBT PRO.
**Updated**: July 13, 2026

Overarching working principles live in the global `~/.claude/CLAUDE.md`.

## 1. What this repo is — and is not

vbtpro is a **read-only consumer of the lake**. It does not download, ingest,
adjust or write market data. It reads Parquet from `$LAKE_ROOT` and does research
on it.

The lake is **produced by trade-flow** (`/mnt/projects/trade-flow`), which owns
IBKR ingestion, PostgreSQL, the feature engine and the export. If the lake's
contents, schema or features need to change, **that change belongs in trade-flow,
not here.** `lake/lake_config.json` in this repo only *describes* the contract a
consumer may rely on; nothing in it is executed, and editing it changes nothing.

So: no Postgres, no Redis, no IBKR gateway, no web frontend in this repo. If you
find yourself reaching for any of those, you are in the wrong checkout.

## 2. Tech stack

- **Python 3.12** (`.python-version`), package manager **`uv` only** (never pip)
- **VectorBT PRO**, pinned to a git SSH rev in `pyproject.toml` — see §7
- **hmmlearn** (VBT has no built-in HMM), pandas, numpy `<2.5`
- **Quality tooling**: **ruff** (lint + format) · **pyright** (types) · **pytest**
- **Shell**: zsh on Ubuntu/Proxmox

Python 3.12, not 3.13: the vectorbtpro pin and its numba stack are the
constraint. Do not bump it to satisfy a version rule — the VBT env is the thing
that is hard to rebuild, and nothing here needs 3.13.

## 3. Rules

✅ **Always**: complete, production-ready code (no TODOs/placeholders); type hints
on every function; specific exceptions (never bare `except:`); `logger.exception()`
in except blocks; Google docstrings with `Author: Leif Naess`; unit tests for
features, regression tests for bug fixes.

❌ **Never**: pip (`pip install`, `uv pip install`, `@latest`); bare/broad
exceptions; incomplete solutions; **mention AI tools in commits**; social filler
or emojis in code/commits.

### The commit trailer — project rule wins

The Claude Code harness defaults to appending `Co-Authored-By: Claude` to commit
messages. **Do not.** The "never mention AI tools in commits" rule above overrides
that default, per the layering rule in the global `~/.claude/CLAUDE.md` ("explicit
project instruction wins"). Use the `Reported-by` trailer in §5 instead.

## 4. Code standards

- **Style**: 88-char lines (max 120); `snake_case` vars, `PascalCase` classes,
  `SCREAMING_SNAKE_CASE` constants; imports sorted/grouped (stdlib/third-party/local).
- **Paradigm**: classes for stateful components; pure single-purpose functions for
  logic.
- **Research scripts are still code.** A demo that produces a number someone will
  act on gets the same type hints, docstrings and quality pass as anything else.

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

```bash
# Packages
uv add [--dev] <pkg>             # install (never pip)
uv run --frozen pytest           # test with locked deps

# Quality pass
uv run --frozen ruff format .
uv run --frozen ruff check . --fix
uv run --frozen pyright

# Lake
python validate_lake.py          # verify the lake against lake/lake_config.json

# Commit
git commit -m "type: description" --trailer "Reported-by: Leif Naess"
# types: feat fix docs refactor test chore perf
```

## 6. Directory map

```text
vbtpro/
├── hmm_regime.py        HMM regime indicator (hmmlearn wrapped in a vbt.IF)
├── sizing.py            causal position-sizing primitives (band, inv-vol, shift)
├── lake_checks.py       pure predicates for the lake contract
├── test_*.py            one suite per module, beside it
├── demo_hmm_regime.py   regime as an on/off filter — `demo_hmm_regime.py [daily|min5]`
├── demo_hmm_sizer.py    regime as a position sizer, vs a no-HMM control
├── HANDOFF_hmm.md   ⭐  state, findings and dead ends of the HMM work
├── validate_lake.py     runs lake_checks over the lake — `validate_lake.py [daily|min5]`
├── lake/
│   └── lake_config.json a DESCRIPTION of the lake contract; not executed
└── Analyses/            scratch analysis
```

There is no application entrypoint. This is a research repo: the demos and
`validate_lake.py` are the things you run.

Tests live beside the module they cover, not in a `tests/` tree — this is a flat
research repo and there is no package to mirror.

**Scripts get a testable seam.** `demo_*.py` and `validate_lake.py` pull the lake at
import, so nothing inside them can be tested. Pure logic belongs in a module
(`sizing.py`, `lake_checks.py`) with a sibling test; the script stays thin
orchestration. Both modules exist because the logic was originally inline and had
to be extracted before it could be covered — don't put it back.

## 7. The VBT environment

`vectorbtpro` is a **private, licensed** package installed from a git SSH pin:

```toml
[tool.uv.sources]
vectorbtpro = { git = "ssh://git@github.com/polakowo/vectorbt.pro.git", rev = "..." }
```

Keep it uv-tracked and keep the rev pinned. To reach VBT from another repo, use
this venv via the **user-level Jupyter kernel** — do not install vectorbtpro into
other projects.

## 8. Gotchas that have already cost time

- **Lake columns are lowercase**, deliberately, against VBT's own capitalized
  convention. VBT resolves OHLCV case-insensitively, so `data.close` and
  `PF.from_holding(data.close)` work. Do not "fix" them back to `Close`.
- **Every window parameter is in bars, so nothing transfers across resolutions.**
  `$LAKE_ROOT/daily/` has ~555 bars; `$LAKE_ROOT/min5/` has ~43,000 (78 bars = one
  6.5h session). A `refit_every=20` tuned on daily means "refit every 100 minutes"
  on min5 — that single mismatch was a ~20x cost blow-up. Convert params into
  *sessions* before reusing them.
- **Slowness here is almost never VBT's fault.** VBT PRO is Numba-accelerated
  Python (there is **no Rust version** to switch to), and its JIT cost is a fixed
  few seconds at import that does not scale with bars. `vbt.IF` dispatches the
  apply-func once per column; everything expensive after that is your own code.
  Measure before blaming the framework.
- **`hmmlearn.predict` runs Viterbi over the whole sequence**, so a model fit on
  all history and then backtested is look-ahead bias. See `hmm_regime.py`.

## 9. Typing at the vbt boundary

`ruff check` is clean and must stay clean. `pyright` sits at **3 residual errors**,
all of them third-party stub gaps we cannot fix from here (pandas' `DataFrame`
constructor overloads, hmmlearn's `covars_` typed `Optional`, `str.format`'s
signature). Do not paper over them with blanket rule suppressions — that would hide
real typos in the same categories. Keep the count at 3; if it grows, the new one is
probably yours.

`pandas-stubs` is also incomplete in places (it omits `DatetimeIndex.time` and
`.dayofweek`, and types `Index.astype` as returning `Index`). `cast` at the call
site with a comment saying why, as in `lake_checks.rth_issues`.

Two idioms exist because vbt is untyped, and both are deliberate:

- **`cast(pd.DataFrame, data.get("close"))`** — `Data.get` is declared as returning
  a `Series | frame | tuple | dict` union, so every attribute access downstream
  trips. Cast once at the boundary.
- **`pf: Any = vbt.Portfolio.from_orders(...)`** — vbt generates `total_return`,
  `sharpe_ratio` and friends at *runtime*, so no static type can see them and a
  cast to `Portfolio` does not help. `Any` is the honest annotation for a
  dynamically-built object, not a suppression. Same reason `HMMRegime: Any`.

## 10. Known drift (as of 2026-07-13)

Not bugs here, but stale or surprising — fix them deliberately, don't trip over
them. The first two belong to **trade-flow**, which owns the lake; this repo can
only observe them.

- **`fracdiff_close` uses a different threshold per resolution.** Daily has a
  54-row warm-up (threshold 1e-3); min5 has **281** (threshold 1e-4). The 1e-3
  value exists only because the 281-bar FFD window was wider than the 277-day
  daily history and made the column all-NaN; min5 has ~43k bars and no such
  problem. Sensible, but it means **`fracdiff_close` is not comparable across
  resolutions**, and `lake_config.json` documents only the daily case.
- **Symbol coverage is not aligned.** AAPL runs ahead of the other 26 symbols in
  *both* resolutions. `ParquetData.pull` unions the index and NaN-fills the
  laggards, which silently shortens any cross-sectional study. `validate_lake.py`
  now reports this.
- `README.md` is **empty**.
