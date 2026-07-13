# HMM regime indicator — state as of 2026-07-13 (5-min data landed)

The 5-min bars are in the lake and the demo runs on them. The indicator works and
validates better at 5-min than it ever did at daily. **The trading idea it was
built to test does not survive transaction costs.** That is the headline.

## What the lake has now

| dataset | bars/symbol | span |
|---|---|---|
| `$LAKE_ROOT/daily/` | 555 | 2024-04 → 2026-07 |
| `$LAKE_ROOT/min5/` | ~43,000 | 2024-04-24 → 2026-07-13 |

27 symbols, same 11-column schema. **78 bars = one 6.5h session.**

Note: `min5/AAPL` runs 13 bars fresher than GOOGL/NVDA/AMZN. `ParquetData.pull`
unions the index and NaN-fills, which shows up as a mismatched-index warning and
as `-1` (warm-up) labels on the last few bars of the three lagging symbols. It's a
lake ingestion artifact, not a bug here — worth fixing in `trade-flow`.

## Files

| file | what |
|---|---|
| `hmm_regime.py` | the indicator: `rolling_hmm_states()` + `HMMRegime` (a `vbt.IF`). **Unchanged this session.** |
| `test_hmm_regime.py` | 11 tests |
| `demo_hmm_regime.py` | now takes a resolution: `python demo_hmm_regime.py [min5\|daily]` |

## The execution problem was parameters, not Numba

The first suspicion was Numba compilation, and the proposed fix was to move to "a
Rust version of vectorbtpro". Both were wrong, and it's worth recording why so
nobody re-treads it:

- **There is no Rust vectorbtpro.** VBT PRO is Numba-accelerated Python.
- **No Numba kernel is in the hot loop.** `vbt.IF` dispatches `_hmm_apply` once
  per symbol; everything expensive after that is `hmmlearn` (NumPy/Cython). VBT's
  JIT cost is a fixed few seconds at import and does not scale with bars.

Measured on real min5 AAPL (42,989 usable bars), with the old daily-tuned params:

| stage | cost/symbol |
|---|---|
| EM fits (2,143 of them, expanding to 43k bars) | **46.5 min** |
| Viterbi decoding | 2.4 min |

So ~95% was EM. The cause: `refit_every=20` is sane on daily bars and means
**"refit every 100 minutes"** on 5-min bars — both far too often to mean anything
as a regime model, and ~20x more fits than the run can afford.

Note this also **retires the O(n²)-decode worry** from the previous handoff. The
expanding decode *is* O(n²) in theory, but hmmlearn's Viterbi is Cython and the
constant is tiny: 2.4 min across the whole run. Don't spend effort on the
incremental-delta rewrite; it would optimise the 5% branch.

### Resolution-aware params (in `demo_hmm_regime.py`)

Chosen in *sessions*, not bars:

```python
"daily": dict(train_size=120,  refit_every=20,  vol_window=20, freq="1d")
"min5":  dict(train_size=2000, refit_every=390, vol_window=78, freq="5min")
#                       ~25 sessions   ~weekly     1 session
```

Plus `execute_kwargs=dict(engine="threadpool")` — hmmlearn releases the GIL, so
threads genuinely parallelise across symbols.

**Result: 4 symbols in 150s**, down from ~3 hours. The earlier "13.6x" threadpool
figure was contaminated benchmark noise; the honest speedup here is ~4x from
threading, and the rest is from the parameters.

## Results on 5-min

**The indicator validates.** State 0 lands on genuinely quieter bars, against
`realized_vol_20` — a column the model never sees. Separation is *better* than
daily's 1.34–1.68x:

| | AAPL | GOOGL | NVDA | AMZN |
|---|---|---|---|---|
| vol ratio (state 1 / state 0) | 2.16x | 2.10x | 2.24x | 2.12x |

**The strategy does not.** "Hold only in the calm regime" loses to buy-and-hold on
every symbol on both return and Sharpe even at zero cost — and the filter fires
~500 round trips per symbol over ~2 years, so at a modest 5bps/side it goes
outright negative:

| | AAPL | GOOGL | NVDA | AMZN |
|---|---|---|---|---|
| round trips | 485 | 528 | 494 | 434 |
| b&h return | 0.669 | 1.115 | 0.949 | 0.402 |
| calm-only, 0bps | 0.446 | 0.622 | 0.123 | 0.145 |
| calm-only, 5bps/side | **-0.110** | **-0.043** | **-0.315** | **-0.258** |

Read this as: the HMM is a good *volatility* classifier and a bad *direction*
filter. In a bull sample, sitting out the volatile bars mostly means sitting out
upside. This is a real negative result, not a tuning failure — don't try to
rescue it by fiddling with `n_states`.

## Design choices that are still load-bearing

Unchanged and still forced by tests — don't "simplify" them away:

1. **Expanding window, not trailing.** Trailing forgets: once the last crisis
   scrolls out, the model fits two states to one calm regime and its labels turn
   to noise (1.00 vs 0.29 post-switch accuracy).
2. **Features are `[log return, rolling vol]`.** A Gaussian HMM on 1-D returns
   fits "typical vs outlier", not "calm vs wild" (raw returns scored 0.32).
3. **Z-score inside each fit window.** At ~1e-3 return magnitudes EM collapses to
   a degenerate transmat. The scaler is fit on the window only, so it stays causal.

Plus `_repair_degenerate()`: EM can leave an unvisited state whose transmat row
sums to 0, and `hmmlearn.predict` then rejects the model outright.

Known limit, by construction: until the model has *observed* a regime change its
labels are arbitrary. The accuracy test asserts only on post-switch bars.

## Sizer instead of switch — tested, also negative (`demo_hmm_sizer.py`)

Next hypothesis: the on/off switch died on *turnover*, so use the regime to scale
exposure instead. A sizer trades only the delta in weight, so cost scales with
|dw| rather than with a full round trip.

Sizing does rescue it from the on/off disaster. It does not make it work. All at
5bps/side:

| | AAPL | GOOGL | NVDA | AMZN | turnover |
|---|---|---|---|---|---|
| A buy & hold | **0.668** | **1.114** | **0.948** | **0.401** | 1 |
| B hmm on/off | -0.110 | -0.043 | -0.315 | -0.258 | ~970 |
| C hmm 1.0/0.3 | 0.083 | 0.224 | -0.044 | -0.091 | ~680 |
| D hmm inv-vol | 0.164 | 0.412 | 0.200 | 0.000 | ~490 |
| D + no-trade band | 0.175 | 0.411 | 0.202 | 0.004 | ~490 |
| E vol-target, **no HMM** | 0.053 | 0.363 | 0.286 | -0.087 | ~660 |
| E + no-trade band | 0.220 | 0.458 | 0.463 | 0.092 | ~370 |

**Buy and hold wins every column, on return and on Sharpe.** This is a two-year
bull sample, so any risk reduction is return reduction — and the vol-targeting
isn't buying better risk-adjusted returns either (b&h Sharpe 2.32/2.93/2.11/1.48
beats everything above).

### The control is what settles it

`E` is plain vol-targeting off `realized_vol_20` with **no HMM anywhere**. Compare
D to E, and add a no-trade band to control turnover fairly:

- The band **barely touches D** (490 → 489). D's turnover isn't weight drift, it's
  the regime *flipping* — ~1000 flips in two years, and each flip is a jump far too
  big to sit inside any sane band. You cannot brake it with a band; you would have
  to make the regime itself stickier.
- The band **cuts E's turnover ~45%** (660 → 370), and with it E overtakes D on
  every symbol, on both return and Sharpe.

And E beats D **even at zero fees** (3 of 4 symbols, on both metrics), so this
isn't a cost artifact. The information itself is worse.

### Why — and this is the reusable lesson

**The 2-state discretization destroys exactly the information a sizer needs.** A
sizer wants the *magnitude* of risk; the HMM buckets it into "calm" and "wild" and
throws the magnitude away. `realized_vol_20` keeps it. Discretizing is pure
information loss for this task.

So the HMM is a good volatility *classifier* (2.1–2.2x separation, section above)
that is being asked to do a job a continuous vol estimate does strictly better.
Do not tune this further — `n_states`, stickier transitions, and better bands all
attack the cost side of a signal whose *information* is already dominated.

## Where to go next

The honest read: for anything that needs a *number* (sizing, risk scaling), use
`realized_vol_20` directly and skip the HMM. The HMM is only worth its cost where
a **discrete state** is genuinely required — e.g. switching between two different
*strategies* (trend-following in state 1, mean-reversion in state 0), where you
need a hard decision and not a magnitude. That is the one untested use left, and
it is the only one I'd spend time on.

Also note: nothing here beat buy-and-hold, and in a two-year bull run nothing that
reduces exposure will. Testing regime ideas on a sample with no drawdown regime is
close to unfalsifiable. Before the next iteration, consider whether the lake can
reach back far enough to include one.

## Verifying

```bash
.venv/bin/python -m pytest test_hmm_regime.py -q   # ~2 min, 11 tests
.venv/bin/python demo_hmm_regime.py min5           # ~2.5 min, 4 symbols
.venv/bin/python demo_hmm_regime.py daily          # the old run, still works
.venv/bin/python demo_hmm_sizer.py                 # ~3 min, the sizer + control
```
