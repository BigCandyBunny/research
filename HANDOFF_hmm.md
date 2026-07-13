# HMM regime indicator — state as of 2026-07-13

## Verdict

**The indicator works. The trading idea does not — tested twice, both negative.**

As a *volatility classifier* it is good: state 1 carries **2.1–2.2x** the realized
vol of state 0 on min5, measured against `realized_vol_20`, a column the model never
sees. That is better separation than daily ever gave (1.34–1.68x).

As a *trading signal* it fails, and the failures are informative:

- **As an on/off filter** — ~500 round trips a symbol, negative on all four at
  5bps/side.
- **As a position sizer** — beaten on every symbol by plain vol-targeting off
  `realized_vol_20` with **no HMM at all**, and beaten at zero fees too, so it is not
  a cost artefact.

**Why:** a sizer needs the *magnitude* of risk. A 2-state HMM buckets risk into
calm/wild and throws the magnitude away; `realized_vol_20` keeps it. Discretization
is pure information loss for that task.

**Do not tune this further.** `n_states`, stickier transitions and better bands all
attack the *cost* side of a signal whose *information* is already dominated. The one
use left untested is the only one worth time — see [Next](#next).

## Files

| file | what |
|---|---|
| `hmm_regime.py` | the indicator: `rolling_hmm_states()` + `HMMRegime` (a `vbt.IF`) |
| `sizing.py` | causal sizing primitives: `no_trade_band`, `regime_sigma`, `inverse_vol_weights`, `to_causal` |
| `demo_hmm_regime.py` | regime as an on/off filter — `[daily\|min5]` |
| `demo_hmm_sizer.py` | regime as a position sizer, against the no-HMM control |
| `test_hmm_regime.py` · `test_sizing.py` | 11 + 17 tests |

## Results

Every strategy, all four symbols, **5bps/side**. Turnover is `sum |dw|`; buy-and-hold
is 1.0 by definition (buy once, sit).

| | AAPL | GOOGL | NVDA | AMZN | turnover |
|---|---|---|---|---|---|
| A buy & hold | **0.668** | **1.114** | **0.948** | **0.401** | 1 |
| B hmm on/off | -0.110 | -0.043 | -0.315 | -0.258 | ~970 |
| C hmm 1.0/0.3 | 0.083 | 0.224 | -0.044 | -0.091 | ~680 |
| D hmm inv-vol | 0.164 | 0.412 | 0.200 | 0.000 | ~490 |
| D + no-trade band | 0.175 | 0.411 | 0.202 | 0.004 | ~490 |
| E vol-target, **no HMM** | 0.053 | 0.363 | 0.286 | -0.087 | ~660 |
| E + no-trade band | **0.220** | **0.458** | **0.463** | **0.092** | ~370 |

**Buy and hold wins every column, on return and on Sharpe** (b&h Sharpe
2.32/2.93/2.11/1.48 beats everything). This is a two-year bull sample, so any risk
reduction is return reduction — and the vol-targeting is not buying better
risk-adjusted returns either.

### The control is what settles it

`E` is plain vol-targeting off `realized_vol_20`, **no HMM anywhere**. Add a no-trade
band to both, so turnover is controlled fairly, and the ranking inverts:

- The band **barely touches D** (490 → 489). D's turnover is not weight drift, it is
  the regime *flipping* — ~1000 flips in two years, each a jump far too big to sit
  inside any sane band. No band can brake that; you would have to make the regime
  itself stickier.
- The band **cuts E's turnover ~45%** (660 → 370), and E then overtakes D on every
  symbol, on both return and Sharpe.

Before the band, D looked like it was beating E — but only because it happened to
turn over less. **E also beats D at zero fees** (3 of 4 symbols, both metrics). The
information is worse, not just the cost.

## Design choices that are load-bearing

Each was forced by a failing test. **Do not "simplify" them away.**

1. **Expanding fit window, not trailing.** Trailing forgets: once the last crisis
   scrolls out, the model fits two states to one calm regime and its labels turn to
   noise (1.00 vs 0.29 post-switch accuracy).
2. **Features are `[log return, rolling vol]`.** A Gaussian HMM on 1-D returns fits
   "typical vs outlier", not "calm vs wild" (raw returns scored 0.32).
3. **Z-score inside each fit window.** At ~1e-3 return magnitudes EM collapses to a
   degenerate transmat. The scaler is fit on the window only, so it stays causal.
4. **`_repair_degenerate()`.** EM can leave an unvisited state whose transmat row
   sums to 0; `hmmlearn.predict` then rejects the model outright and a violent window
   crashes the backtest instead of being labelled.

**Known limit, by construction:** until the model has *observed* a regime change, its
labels are arbitrary — two states must be assigned to a homogeneous stretch and which
is called 0 is a coin flip. The accuracy test asserts only on post-switch bars.

## The performance problem was parameters, not Numba

Suspicion fell on Numba compilation, and the proposed fix was "the Rust version of
vectorbtpro". Both were wrong. Recorded so nobody re-treads it:

- **There is no Rust vectorbtpro.** VBT PRO is Numba-accelerated Python.
- **No Numba kernel is in the hot loop.** `vbt.IF` dispatches `_hmm_apply` once per
  symbol; everything expensive after that is `hmmlearn` (NumPy/Cython). VBT's JIT cost
  is a few fixed seconds at import and does not scale with bars.

Measured on min5 AAPL (42,989 usable bars) with the old daily-tuned params:

| stage | cost/symbol |
|---|---|
| EM fits (2,143, expanding to 43k bars) | **46.5 min** |
| Viterbi decoding | 2.4 min |

So ~95% was EM. The cause: `refit_every=20` is sane on daily and means **"refit every
100 minutes"** on 5-min bars — meaningless as a regime model, and ~20x more fits than
the run can afford.

This also **retires the O(n²)-decode worry.** The expanding decode *is* O(n²) in
theory, but hmmlearn's Viterbi is Cython and the constant is tiny — 2.4 min across the
whole run. The incremental-delta rewrite would optimise the 5% branch. Don't.

### The fix

Windows chosen in **sessions**, not bars (78 bars = one 6.5h session):

```python
"daily": dict(train_size=120,  refit_every=20,  vol_window=20, freq="1d")
"min5":  dict(train_size=2000, refit_every=390, vol_window=78, freq="5min")
#                    ~25 sessions   ~weekly      1 session
```

Plus `execute_kwargs=dict(engine="threadpool")` — hmmlearn releases the GIL, so
threads genuinely parallelise across symbols.

**4 symbols in 150s**, down from ~3 hours. Most of that is the parameters; threading
is worth ~4x. (An earlier "13.6x" threadpool figure was contaminated benchmark noise —
the serial leg had eaten VBT's import and JIT cost. Warm up before benchmarking.)

## Next

For anything needing a *number* (sizing, risk scaling): **use `realized_vol_20`
directly and skip the HMM.**

The HMM is only worth its cost where a genuinely **discrete** state is required — e.g.
switching between two different *strategies* (trend-following in state 1,
mean-reversion in state 0), where you need a hard decision, not a magnitude. That is
the one untested use, and the only one worth spending time on.

**A caveat that outranks all of the above:** nothing here beat buy-and-hold, and in a
two-year bull run nothing that reduces exposure will. Testing regime ideas on a sample
with no drawdown regime is close to unfalsifiable. Before the next iteration, ask
whether the lake can reach back far enough to include one.

## Verifying

```bash
uv run --frozen pytest test_hmm_regime.py test_sizing.py -q  # 28 tests, ~2 min
uv run --frozen python demo_hmm_regime.py min5               # ~2.5 min
uv run --frozen python demo_hmm_sizer.py                     # ~3 min
```

The look-ahead tests are the ones that matter — in both suites they mutate the tail of
the input and assert every earlier row is byte-identical. Keep them green.
