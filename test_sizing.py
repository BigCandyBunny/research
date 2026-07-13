"""Tests for `sizing`, with causality as the property that actually matters.

The look-ahead tests below are the important ones. They work the same way as the
look-ahead test in `test_hmm_regime.py`: mutate the *tail* of the input, recompute,
and demand every earlier row come back byte-identical. Any use of future
information -- a centred window, a full-sample mean, a `.fillna(method="bfill")` --
shows up immediately, and nothing else catches it, because a peeking backtest
produces beautiful output right up until it is traded.
"""

import numpy as np
import pandas as pd
import pytest

from sizing import inverse_vol_weights, no_trade_band, regime_sigma, to_causal

SYMS = ["AAA", "BBB"]


def _frame(data: list[list[float]], n: int | None = None) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n or len(data), freq="5min", tz="UTC")
    return pd.DataFrame(data, index=idx, columns=SYMS, dtype=float)


# --------------------------------------------------------------------------
# no_trade_band
# --------------------------------------------------------------------------


def test_band_zero_width_is_identity():
    w = _frame([[0.1, 0.9], [0.2, 0.8], [0.7, 0.3]])
    pd.testing.assert_frame_equal(no_trade_band(w, 0.0), w)


def test_band_holds_until_drift_exceeds_width():
    # Column AAA creeps up in steps of 0.1 and should not trade until the
    # cumulative drift from the held 0.0 exceeds 0.25 -- i.e. at 0.3, not 0.2.
    w = _frame([[0.0, 0.0], [0.1, 0.0], [0.2, 0.0], [0.3, 0.0], [0.35, 0.0]])
    got = no_trade_band(w, 0.25)["AAA"].tolist()
    assert got == [0.0, 0.0, 0.0, 0.3, 0.3]


def test_band_does_not_trade_on_a_move_of_exactly_width():
    # The drift test is strict (>). A move of exactly `width` must not trade --
    # otherwise a target oscillating by precisely the band width would churn.
    w = _frame([[0.0, 0.0], [0.2, 0.0]])
    assert no_trade_band(w, 0.2)["AAA"].tolist() == [0.0, 0.0]
    assert no_trade_band(w, 0.19)["AAA"].tolist() == [0.0, 0.2]


def test_band_treats_columns_independently():
    # A rebalance in one symbol must not drag another symbol along with it.
    w = _frame([[0.0, 0.0], [0.9, 0.05]])
    out = no_trade_band(w, 0.5)
    assert out["AAA"].tolist() == [0.0, 0.9]  # moved 0.9 > 0.5 -> trades
    assert out["BBB"].tolist() == [0.0, 0.0]  # moved 0.05      -> holds


def test_band_rejects_negative_width():
    with pytest.raises(ValueError, match="non-negative"):
        no_trade_band(_frame([[0.1, 0.1]]), -0.1)


def test_band_is_causal():
    rng = np.random.default_rng(0)
    w = _frame(rng.random((50, 2)).tolist())
    mutated = w.copy()
    mutated.iloc[-1] = [0.99, 0.01]

    base = no_trade_band(w, 0.1)
    after = no_trade_band(mutated, 0.1)
    pd.testing.assert_frame_equal(base.iloc[:-1], after.iloc[:-1])


# --------------------------------------------------------------------------
# regime_sigma
# --------------------------------------------------------------------------


def test_regime_sigma_is_expanding_mean_within_each_state():
    rv = _frame([[1.0, 1.0], [3.0, 1.0], [5.0, 1.0], [9.0, 1.0]])
    regime = _frame([[0, 0], [1, 0], [0, 0], [1, 0]])
    got = regime_sigma(rv, regime)["AAA"].tolist()
    # state 0 sees rv 1.0 then 5.0 -> means 1.0, then 3.0
    # state 1 sees rv 3.0 then 9.0 -> means 3.0, then 6.0
    assert got == [1.0, 3.0, 3.0, 6.0]


def test_regime_sigma_includes_the_current_bar():
    # The estimate at bar t may use bar t itself -- rv at t is known at t's close.
    # It is only bars *after* t that are forbidden.
    rv = _frame([[2.0, 2.0]])
    regime = _frame([[0, 0]])
    assert regime_sigma(rv, regime)["AAA"].tolist() == [2.0]


def test_regime_sigma_leaves_warmup_labels_nan():
    rv = _frame([[1.0, 1.0], [3.0, 1.0]])
    regime = _frame([[-1, 0], [0, 0]])
    got = regime_sigma(rv, regime)["AAA"]
    assert np.isnan(got.iloc[0])  # WARMUP (-1) is not a regime to pool over
    assert got.iloc[1] == 3.0  # state 0 has only seen rv=3.0 so far


def test_regime_sigma_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="shape mismatch"):
        regime_sigma(_frame([[1.0, 1.0]]), _frame([[0, 0], [0, 0]]))


def test_regime_sigma_is_causal():
    # The one that matters. An expanding mean is causal; a full-sample groupby
    # mean -- the obvious "simplification" -- is not, and this is what catches it.
    rng = np.random.default_rng(1)
    rv = _frame(rng.random((60, 2)).tolist())
    regime = _frame(rng.integers(0, 2, (60, 2)).tolist())

    rv_m, regime_m = rv.copy(), regime.copy()
    rv_m.iloc[-1] = [99.0, 99.0]  # a violent final bar
    regime_m.iloc[-1] = [1, 1]

    base = regime_sigma(rv, regime)
    after = regime_sigma(rv_m, regime_m, states=[0, 1])
    pd.testing.assert_frame_equal(base.iloc[:-1], after.iloc[:-1])


# --------------------------------------------------------------------------
# inverse_vol_weights
# --------------------------------------------------------------------------


def test_inverse_vol_weights_are_capped_and_never_negative():
    rv = _frame([[0.01, 0.01], [0.02, 0.02], [0.04, 0.04]])
    sigma = _frame([[0.001, 0.5], [0.001, 0.5], [0.001, 0.5]])
    w = inverse_vol_weights(rv, sigma, max_weight=1.0)
    assert (w <= 1.0).all().all()  # tiny sigma would imply huge leverage
    assert (w >= 0.0).all().all()


def test_inverse_vol_weights_size_nan_risk_to_zero():
    # A NaN sigma (a warm-up bar) must mean "hold nothing", not "hold NaN" --
    # a NaN weight silently becomes a no-op order rather than a flat position.
    rv = _frame([[0.02, 0.02], [0.02, 0.02]])
    sigma = _frame([[np.nan, 0.02], [0.02, 0.02]])
    assert inverse_vol_weights(rv, sigma)["AAA"].iloc[0] == 0.0


def test_inverse_vol_weights_are_causal():
    rng = np.random.default_rng(2)
    rv = _frame((rng.random((60, 2)) * 0.05 + 0.01).tolist())
    sigma = _frame((rng.random((60, 2)) * 0.05 + 0.01).tolist())

    rv_m, sigma_m = rv.copy(), sigma.copy()
    rv_m.iloc[-1] = [0.99, 0.99]
    sigma_m.iloc[-1] = [0.99, 0.99]

    base = inverse_vol_weights(rv, sigma)
    after = inverse_vol_weights(rv_m, sigma_m)
    pd.testing.assert_frame_equal(base.iloc[:-1], after.iloc[:-1])


# --------------------------------------------------------------------------
# to_causal -- the shift(1) convention both demos depend on
# --------------------------------------------------------------------------


def test_to_causal_lags_by_exactly_one_bar():
    w = _frame([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    got = to_causal(w)
    assert got["AAA"].tolist() == [0.0, 1.0, 0.0]  # bar t holds bar t-1's target
    assert got["BBB"].tolist() == [0.0, 0.0, 1.0]


def test_to_causal_starts_flat():
    # There is no bar -1 to have acted on, so the first bar must be flat, not NaN.
    w = _frame([[1.0, 1.0]])
    assert to_causal(w).iloc[0].tolist() == [0.0, 0.0]


def test_to_causal_never_uses_the_current_bar():
    # The whole point: a target computed at bar t's close cannot be held during
    # bar t. If the shift were dropped, this equality would hold and the backtest
    # would trade on information it did not have.
    w = _frame([[0.3, 0.3], [0.7, 0.7]])
    assert not np.allclose(to_causal(w).to_numpy(), w.to_numpy())
