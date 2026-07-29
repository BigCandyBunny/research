# CLAUDE — vbtpro

**Project**: vbtpro — quant research and backtesting on the market-truth lake, using VectorBT PRO.
**Updated**: July 14, 2026

@~/.claude/house/python.md
@~/.claude/house/verification.md
@~/.claude/house/git.md
@~/.claude/house/data.md
@~/.claude/house/enforcement.md

The house rules above are the common denominator across every repo of mine. Everything below is
**specific to this repo**, including — explicitly — where it deviates from them.

## 0. Deviations from the house rules

- **overrides `house/python.md`: Python 3.12**, pinned by `.python-version` (uv honours it for
  `uv venv`, `uv sync`, `uv run`). `requires-python = ">=3.12"` is only an honest floor (scipy's);
  **no dependency forbids 3.13**, so nothing but `.python-version` holds the line. Moving is
  `uv venv --python 3.13 && uv sync` — do it *on purpose*: the VBT env is the hard thing to rebuild
  and nothing here needs 3.13.
- **overrides `house/python.md`: `pyright` sits at exactly 3 errors**, all third-party stub gaps that
  cannot be fixed from here (pandas' `DataFrame` overloads, hmmlearn's `Optional` `covars_`,
  `str.format`'s signature). **If the count grows, the new one is yours.**
- **No `house/sdd.md`** — this repo has no `specs/`. Its state lives in `HANDOFF_hmm.md`.
- **Flat layout**: tests are `test_*.py` **beside** the module, not under `tests/`. `.claude/guard.toml`
  declares `source = ["."]` accordingly.

## 1. What this repo is — and is not

vbtpro **reads the lake and does research on it. Nothing else.** It does not download, ingest, adjust
or write market data. See `house/data.md` for who owns what — the short version is **trade-flow owns
the lake; a change to its contents, schema or features belongs there, not here.**

There is no Postgres, Redis, IBKR gateway or frontend in this repo. If you are reaching for one, you
are in the wrong checkout. `lake/lake_config.json` only *describes* the contract; nothing in it
executes, and editing it changes nothing.

## 2. Stack (project-specific)

- **vectorbtpro** — private, licensed, pinned to a git SSH rev in `[tool.uv.sources]` (see §5).
- **hmmlearn** (VBT ships no HMM), pandas, numpy `<2.5`.

## 3. Commands (project-specific)

```bash
uv run --frozen pytest                      # 47 tests, ~100s
uv run --frozen python validate_lake.py     # [daily|min5]; omit to check both
uv run --frozen python demo_hmm_regime.py   # [daily|min5]
uv run --frozen python demo_hmm_sizer.py
```

## 4. Layout

```text
vbtpro/
├── hmm_regime.py        HMM regime indicator (hmmlearn wrapped in a vbt.IF)
├── sizing.py            causal position-sizing primitives (band, inv-vol, lag)
├── lake_checks.py       pure predicates for the lake contract
├── validate_lake.py     runs lake_checks over the lake
├── demo_hmm_regime.py   regime as an on/off filter
├── demo_hmm_sizer.py    regime as a position sizer, vs a no-HMM control
├── test_*.py            one suite per module, BESIDE it
├── HANDOFF_hmm.md   ⭐  state, findings and dead ends of the HMM work
├── lake/lake_config.json  a DESCRIPTION of the lake contract; not executed
└── Analyses/            scratch analysis
```

No application entrypoint — the demos and `validate_lake.py` are what you run.

**Scripts get a testable seam** (`house/python.md`). `demo_*.py` and `validate_lake.py` pull the lake
at import, so nothing inside them can be tested. `sizing.py` and `lake_checks.py` exist *because* the
logic was inline and had to be extracted before it could be covered — **do not put it back.**

## 5. The VBT environment

`vectorbtpro` is private and licensed, installed from a git SSH pin in `pyproject.toml`. Keep it
uv-tracked and keep the rev pinned. To reach VBT from another repo, use this venv via the
**user-level Jupyter kernel**. Do not install vectorbtpro into other projects.

## 6. Gotchas that have already cost time

- **Every window parameter is in bars, so nothing transfers across resolutions.** `refit_every=20`
  tuned on daily means "refit every 100 minutes" on min5 — that one mismatch was a ~20× cost blow-up.
  **Convert params into sessions before reusing them.** (See `house/data.md`.)
- **Slowness is almost never VBT's fault.** VBT PRO is Numba-accelerated Python — there is **no Rust
  version to switch to**. Its JIT cost is a few fixed seconds at import and does not scale with bars.
  `vbt.IF` dispatches the apply-func once per column; everything expensive after that is your own
  code. **Measure first.**
- **`hmmlearn.predict` runs Viterbi over the whole sequence.** Fitting on all history and backtesting
  the labels is look-ahead bias. See `hmm_regime.py`.

## 7. Deliberate typing idioms

Three exist because vbt and pandas-stubs are incomplete. All are intentional:

- **`cast(pd.DataFrame, data.get("close"))`** — `Data.get` returns a `Series | frame | tuple | dict`
  union, so every downstream attribute trips.
- **`pf: Any = vbt.Portfolio.from_orders(...)`** — vbt generates `total_return`, `sharpe_ratio` et al.
  at *runtime*; no static type can see them, and casting to `Portfolio` does not help. `Any` is the
  honest annotation for a dynamically-built object, not a suppression. Same for `HMMRegime: Any`.
- **`cast` around `DatetimeIndex`** — pandas-stubs omits `.time` and `.dayofweek`. Cast at the call
  site, with a comment. See `lake_checks.rth_issues`.

## 8. Known drift in the lake (2026-07-14)

Both belong to **trade-flow**, which owns the lake. This repo can only observe them.

- **`fracdiff_close` is not comparable across resolutions** — 1e-3 on daily (54-row warm-up), 1e-4 on
  min5 (281). `lake_config.json` documents only the daily case.
- **Symbol coverage is not aligned.** AAPL runs ahead of the other 26 in *both* resolutions.
  `ParquetData.pull` unions the index and NaN-fills the laggards, silently shortening any
  cross-sectional study. `validate_lake.py` reports it.

**Resolved 2026-07-14 in trade-flow** — re-pull the lake before trusting an old checkout: `adj_factor`
is **no longer a column** (it encoded the future; it now lives in `$LAKE_ROOT/adjustments/<res>/`), and
every symbol file carries a `price_basis` stamp in its Parquet footer.
