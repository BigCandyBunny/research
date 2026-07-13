"""Position-sizing primitives for regime research, all strictly causal.

Extracted from `demo_hmm_sizer.py` so the logic can be tested without pulling the
lake and refitting an HMM.

Every function here obeys one rule: the value at bar t may depend on bars <= t and
never on a bar after t. That is not a style preference -- a sizer that peeks is a
backtest that lies, and the mistake is invisible in the output. The tests assert it
directly by mutating the tail of the input and demanding every earlier row come
back byte-identical.

The weights these produce are *targets* for bar t, computed from information known
at t's close. Use `to_causal()` to shift them into tradeable position weights.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd


def no_trade_band(weights: pd.DataFrame, width: float) -> pd.DataFrame:
    """Hold the last traded weight until the target drifts further than `width`.

    A no-trade band is the standard turnover brake: it suppresses the constant
    small rebalances that a continuously-varying target would otherwise generate,
    at the cost of tracking the target less tightly.

    The drift test is strict (`>`), so a move of exactly `width` does not trade.

    Args:
        weights: Target weights, one column per symbol.
        width: Drift required to trigger a rebalance. `0.0` is the identity.

    Returns:
        Weights with each column held flat between rebalances.

    Author: Leif Naess
    """
    if width < 0:
        raise ValueError(f"width must be non-negative, got {width}")
    if width == 0:
        return weights.copy()

    target = weights.to_numpy()
    out = np.empty_like(target)
    held = target[0].copy()
    for i in range(len(target)):
        held = np.where(np.abs(target[i] - held) > width, target[i], held)
        out[i] = held
    return pd.DataFrame(out, index=weights.index, columns=weights.columns)


def regime_sigma(
    rv: pd.DataFrame,
    regime: pd.DataFrame,
    states: Sequence[int] | None = None,
) -> pd.DataFrame:
    """Estimate each bar's risk from the realized vol of its regime, causally.

    For bar t in state s, this is the mean of `rv` over every *earlier or equal*
    bar that was also labelled s -- an expanding mean within the state. It is the
    HMM's smoothed view of risk, as opposed to `rv` itself, which is the raw view.

    Bars whose regime is not in `states` (e.g. the warm-up label -1) come back NaN.

    Args:
        rv: Realized volatility, one column per symbol.
        regime: Integer regime labels, same shape and index as `rv`.
        states: Regime labels to pool over. Defaults to the non-negative labels
            present in `regime`.

    Returns:
        Per-bar volatility estimate, same shape as `rv`.

    Author: Leif Naess
    """
    if rv.shape != regime.shape:
        raise ValueError(f"shape mismatch: rv {rv.shape} vs regime {regime.shape}")
    if states is None:
        present = pd.unique(regime.to_numpy().ravel())
        states = sorted(int(s) for s in present if s >= 0)

    sigma = pd.DataFrame(np.nan, index=rv.index, columns=rv.columns, dtype=float)
    for s in states:
        in_state = regime == s
        # .where() masks other states to NaN and .expanding().mean() skips NaN, so
        # this is the running mean *within* state s, evaluated at every bar.
        running = rv.where(in_state).expanding().mean()
        sigma = sigma.where(~in_state, running)
    return sigma


def inverse_vol_weights(
    rv: pd.DataFrame,
    sigma: pd.DataFrame,
    max_weight: float = 1.0,
) -> pd.DataFrame:
    """Scale exposure inversely with risk, targeting a causal median volatility.

    The target level is `rv`'s expanding median, so the amount of leverage the
    book runs is never set by data from the future. Weights are capped at
    `max_weight` (default: no leverage, so the result is comparable to holding).

    Args:
        rv: Realized volatility, used to set the causal vol target.
        sigma: The risk estimate to size against -- `rv` itself for plain
            vol-targeting, or `regime_sigma(...)` to size off the regime.
        max_weight: Upper bound on any weight.

    Returns:
        Target weights in [0, max_weight]; NaN risk estimates size to 0.

    Author: Leif Naess
    """
    target = rv.expanding().median()
    return (target / sigma).clip(upper=max_weight).fillna(0.0)


def to_causal(weights: pd.DataFrame) -> pd.DataFrame:
    """Shift target weights into position weights that are tradeable.

    A target for bar t is computed from t's close, so it cannot be held *during*
    bar t -- the earliest it can be traded is t+1. Skipping this shift is the
    single easiest way to put look-ahead bias into an otherwise honest backtest.

    Args:
        weights: Target weights, indexed by bar.

    Returns:
        Weights lagged by one bar, with a flat (0.0) first bar.

    Author: Leif Naess
    """
    return weights.shift(1).fillna(0.0)
