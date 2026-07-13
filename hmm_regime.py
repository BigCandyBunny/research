"""Rolling-refit HMM regime detection, safe to use as a backtest filter.

The point of this module is causality. `hmmlearn`'s `predict` runs Viterbi over
the whole sequence, so the label it hands bar t is informed by bars *after* t --
fitting once on all history and then backtesting on the result is look-ahead
bias, and it is the mistake almost everyone makes first. Here the model is refit
periodically and every bar is decoded from a prefix, so the state at bar t
depends only on observations up to and including t.

Three design choices are load-bearing, each one paid for by a test:

* **Expanding window by default.** A trailing window forgets: once the last
  crisis scrolls out of it, the model is left fitting two states to a single
  calm regime, must invent a spurious split, and its labels turn to noise. An
  expanding window remembers what a crisis looked like. On the synthetic
  two-regime series in the tests, expanding scores 1.00 on the post-switch
  stretch where trailing collapses to 0.29.
* **Features are [log return, rolling vol], not raw returns.** A Gaussian HMM on
  1-D returns cannot separate a calm regime from a wild one -- most wild-regime
  returns are small too -- so it splits "typical vs outlier" instead.
* **Features are z-scored inside each fit window.** Raw returns are ~1e-3, and
  EM collapses to a degenerate transition matrix at that magnitude. The scaler
  is fit on the window only, so it stays causal.

Known limit: until the model has actually *observed* a regime change, its labels
are arbitrary. Two states must be assigned to a homogeneous stretch, and which
one is called 0 is a coin flip. Treat early labels as unreliable, and give
`train_size` enough history to plausibly span more than one regime.
"""

import warnings
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from vectorbtpro import vbt

WARMUP = -1

Mode = Literal["expanding", "trailing"]
OrderBy = Literal["var", "mean"]


def returns_vol_features(
    close: npt.ArrayLike, vol_window: int = 20
) -> npt.NDArray[np.float64]:
    """Build the (n_bars, 2) observation matrix: log return and its rolling std.

    Leading rows are NaN (the rolling warm-up) and must be masked off before
    fitting; `HMMRegime` does that for you.

    Args:
        close: Close prices, in bar order.
        vol_window: Lookback for the rolling standard deviation.

    Returns:
        An (n_bars, 2) array of [log return, rolling vol].

    Author: Leif Naess
    """
    log_prices = pd.Series(np.log(np.asarray(close, dtype=float)))
    logret = log_prices.diff()
    vol = logret.rolling(vol_window).std()
    return np.column_stack([logret, vol])


def _repair_degenerate(model: GaussianHMM) -> GaussianHMM:
    """Make a fitted model safe to decode with.

    EM can leave a state that no training bar was assigned to. Its transition row
    (and possibly its start probability) then sums to zero, and `predict` refuses
    the model outright -- which on real data means a violent window crashes the
    backtest rather than labelling it. A state never visited in training has no
    evidence about where it goes next, so uniform is the honest prior.

    Args:
        model: A fitted `GaussianHMM`, mutated in place.

    Returns:
        The same model, with every probability row summing to 1.

    Author: Leif Naess
    """
    for attr in ("transmat_", "startprob_"):
        p = np.asarray(getattr(model, attr), dtype=float)
        p = np.nan_to_num(p, nan=0.0)
        totals = p.sum(axis=-1, keepdims=True)
        p = np.where(
            totals > 0, p / np.where(totals == 0, 1.0, totals), 1.0 / p.shape[-1]
        )
        setattr(model, attr, p)
    return model


def _canonical_order(model: GaussianHMM, order_by: OrderBy) -> npt.NDArray[np.int_]:
    """Map raw hmmlearn state ids to stable ranks.

    Each refit labels its states arbitrarily, so raw ids are not comparable
    across windows -- without this, a refit silently flips the meaning of every
    downstream signal. Ranking by an observable statistic of feature 0 (the log
    return) keeps "state 0" meaning the same thing for the whole run. Both
    statistics are read in scaled space, but the scaler is shared by all states
    within a fit, so the ordering is unaffected.

    Args:
        model: A fitted `GaussianHMM`.
        order_by: Statistic of feature 0 to rank on -- "var" (0 = calmest) or
            "mean" (0 = weakest drift).

    Returns:
        `ranks[raw_state_id] -> canonical_state_id`.

    Raises:
        ValueError: If `order_by` is not "var" or "mean".

    Author: Leif Naess
    """
    if order_by == "var":
        stat = np.array(
            [np.asarray(c).reshape(model.n_features, -1)[0, 0] for c in model.covars_]
        )
    elif order_by == "mean":
        stat = model.means_[:, 0]
    else:
        raise ValueError(f"order_by must be 'var' or 'mean', got {order_by!r}")
    ranks = np.empty(len(stat), dtype=int)
    ranks[np.argsort(stat, kind="stable")] = np.arange(len(stat))
    return ranks


def rolling_hmm_states(
    obs: npt.ArrayLike,
    n_states: int = 2,
    train_size: int = 120,
    refit_every: int = 20,
    mode: Mode = "expanding",
    order_by: OrderBy = "var",
    seed: int = 42,
    _on_fit: Callable[[int], None] | None = None,
) -> npt.NDArray[np.int_]:
    """Label each bar with a regime, using only that bar and the ones before it.

    Args:
        obs: (n_bars, n_features) finite observations, e.g. `returns_vol_features`.
        n_states: Number of hidden states to fit.
        train_size: bars before the first fit; also the window length if trailing.
        refit_every: bars between refits; in between, the standing model decodes.
            Fitting dominates the cost, so this is the main speed dial. It is in
            *bars*, so it must be retuned per resolution -- 20 is sane on daily
            bars and means "refit every 100 minutes" on 5-min bars.
        mode: "expanding" (fit on all history to date, remembers old regimes) or
            "trailing" (fit on the last `train_size` bars, adapts but forgets).
        order_by: statistic of feature 0 that defines state order -- "var" gives
            0 = calmest, "mean" gives 0 = weakest drift.
        seed: `random_state` for each EM fit, so runs are reproducible.
        _on_fit: Test hook, called with `t` on every refit.

    Returns:
        (n_bars,) int array of states, WARMUP (-1) for bars before the first fit.

    Raises:
        ValueError: If there are too few bars, `obs` is not finite, or `mode` is
            not "expanding" or "trailing".

    Author: Leif Naess
    """
    obs = np.asarray(obs, dtype=float)
    if obs.ndim == 1:
        obs = obs.reshape(-1, 1)
    n = len(obs)
    if n <= train_size:
        raise ValueError(
            f"need more than train_size={train_size} bars to label anything, got {n}"
        )
    if not np.isfinite(obs).all():
        raise ValueError("obs contains NaN/inf; mask the warm-up rows off first")
    if mode not in ("expanding", "trailing"):
        raise ValueError(f"mode must be 'expanding' or 'trailing', got {mode!r}")

    states = np.full(n, WARMUP, dtype=int)
    fitted: tuple[GaussianHMM, npt.NDArray[np.int_], np.ndarray, np.ndarray] | None
    fitted = None

    for t in range(train_size, n):
        start = 0 if mode == "expanding" else t - train_size + 1
        window = obs[start : t + 1]  # trailing edge is t: no future bar is visible

        if (t - train_size) % refit_every == 0:
            mu, sd = window.mean(axis=0), window.std(axis=0)
            sd = np.where(sd == 0, 1.0, sd)
            model = GaussianHMM(
                n_components=n_states,
                covariance_type="full",
                n_iter=200,
                random_state=seed,
            )
            with warnings.catch_warnings():
                # non-convergence on a short window is expected and tolerable;
                # the standing model just gets refit a few bars later
                warnings.simplefilter("ignore")
                model.fit((window - mu) / sd)
            _repair_degenerate(model)
            fitted = (model, _canonical_order(model, order_by), mu, sd)
            if _on_fit is not None:
                _on_fit(t)

        if fitted is None:
            # Unreachable today: t starts at train_size, so the refit condition
            # above is 0 % refit_every == 0 on the first pass and always fires.
            # The invariant is a coincidence of the loop bounds, though, so state
            # it -- a future change to `range(...)` should fail here and loudly,
            # not by decoding with a model that was never fitted.
            raise AssertionError("no model fitted before the first decode")

        model, ranks, mu, sd = fitted
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Viterbi over a prefix ending at t uses no future bar, so its last
            # element is a filtered (causal) estimate of the state at t.
            raw = model.predict((window - mu) / sd)[-1]
        states[t] = ranks[raw]

    return states


def _hmm_apply(
    close: npt.ArrayLike,
    n_states: int,
    train_size: int,
    refit_every: int,
    mode: Mode,
    order_by: OrderBy,
    vol_window: int,
    seed: int,
) -> npt.NDArray[np.float64]:
    """Label one symbol's close series; the per-column apply-func behind `HMMRegime`.

    Bars whose features are still in the rolling warm-up cannot be fitted on, so
    they are masked out, labelled, and written back as WARMUP.

    Args:
        close: One symbol's close prices.
        n_states: Number of hidden states.
        train_size: Bars before the first fit.
        refit_every: Bars between refits.
        mode: "expanding" or "trailing".
        order_by: "var" or "mean".
        vol_window: Lookback for the rolling-vol feature.
        seed: `random_state` for each EM fit.

    Returns:
        (n_bars,) float array of states, WARMUP (-1) during the warm-up.

    Author: Leif Naess
    """
    prices = np.asarray(close, dtype=float)
    feat = returns_vol_features(prices, vol_window=vol_window)
    valid = np.isfinite(feat).all(axis=1)
    out = np.full(len(prices), WARMUP, dtype=float)
    out[valid] = rolling_hmm_states(
        feat[valid],
        n_states=n_states,
        train_size=train_size,
        refit_every=refit_every,
        mode=mode,
        order_by=order_by,
        seed=seed,
    )
    return out


# `vbt.IF` builds the indicator class at runtime, so its type is not statically
# knowable -- pyright infers `str` and then rejects `HMMRegime.run(...)`. `Any` is
# the honest annotation for a factory-built class, not a suppression.
HMMRegime: Any = vbt.IF(
    class_name="HMMRegime",
    module_name=__name__,
    short_name="hmm",
    input_names=["close"],
    param_names=[
        "n_states",
        "train_size",
        "refit_every",
        "mode",
        "order_by",
        "vol_window",
        "seed",
    ],
    output_names=["regime"],
).with_apply_func(
    _hmm_apply,
    takes_1d=True,
    n_states=2,
    train_size=120,
    refit_every=20,
    mode="expanding",
    order_by="var",
    vol_window=20,
    seed=42,
)
