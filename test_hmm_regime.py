"""Tests for `hmm_regime`, on a synthetic series with a known regime switch.

The look-ahead test is the one that matters: mutate the tail of the series and
demand every earlier label come back byte-identical. `hmmlearn.predict` runs
Viterbi over the *whole* sequence, so the naive "fit once, predict, backtest"
pipeline is look-ahead bias -- and nothing in the output reveals it.
"""

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from hmm_regime import (
    WARMUP,
    HMMRegime,
    returns_vol_features,
    rolling_hmm_states,
)

TRAIN = 120
N_CALM = 200
N_WILD = 200


def two_regime_series(
    n_calm: int = N_CALM, n_wild: int = N_WILD, seed: int = 0
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int_]]:
    """Synthetic log returns: a calm stretch, then a volatile one.

    Args:
        n_calm: Bars in the calm regime.
        n_wild: Bars in the volatile regime.
        seed: RNG seed.

    Returns:
        The log returns and their ground-truth regime labels.

    Author: Leif Naess
    """
    rng = np.random.default_rng(seed)
    calm = rng.normal(0.001, 0.004, n_calm)
    wild = rng.normal(-0.001, 0.025, n_wild)
    logret = np.concatenate([calm, wild])
    truth = np.concatenate([np.zeros(n_calm, int), np.ones(n_wild, int)])
    return logret, truth


def two_regime_obs(
    **kwargs: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int_], int]:
    """Build the observation matrix the indicator would see, warm-up stripped.

    Args:
        **kwargs: Forwarded to `two_regime_series`.

    Returns:
        The features, the aligned ground truth, and the index of the regime
        switch within the stripped array.

    Author: Leif Naess
    """
    logret, truth = two_regime_series(**kwargs)
    close = 100 * np.exp(np.cumsum(logret))
    feat = returns_vol_features(close)
    valid = np.isfinite(feat).all(axis=1)
    feat, truth = feat[valid], truth[valid]
    switch = int(np.argmax(truth == 1))
    return feat, truth, switch


def test_warmup_bars_are_unlabelled():
    obs, _, _ = two_regime_obs()
    states = rolling_hmm_states(obs, train_size=TRAIN)
    assert (states[:TRAIN] == WARMUP).all()
    assert (states[TRAIN:] != WARMUP).all()


def test_no_lookahead_future_bars_cannot_change_past_labels():
    """Future bars must not change past labels.

    The property that makes this usable in a backtest: mutating the tail of the
    series must leave every earlier label byte-identical.
    """
    obs, _, _ = two_regime_obs()
    tampered = obs.copy()
    tampered[300:] *= 10.0  # a violent future a full-sample fit would peek at

    base = rolling_hmm_states(obs, train_size=TRAIN, refit_every=5)
    after = rolling_hmm_states(tampered, train_size=TRAIN, refit_every=5)

    np.testing.assert_array_equal(base[:300], after[:300])


def test_recovers_the_regime_once_it_has_seen_the_switch():
    """Accuracy is only meaningful after the model has observed both regimes.

    Before the switch the HMM has to split a homogeneous calm stretch into two
    states, so which one it calls 0 is arbitrary -- no causal model can do
    better, and asserting on those bars would be asserting on a coin flip.
    """
    obs, truth, switch = two_regime_obs()
    states = rolling_hmm_states(obs, n_states=2, train_size=TRAIN, refit_every=5)

    post = slice(switch, len(obs))
    accuracy = (states[post] == truth[post]).mean()
    assert accuracy > 0.9


def test_expanding_remembers_a_regime_that_trailing_forgets():
    """Expanding remembers a regime that trailing forgets.

    The reason expanding is the default. Deep into the volatile stretch the
    trailing window holds nothing but wild bars, so the model splits the wild
    regime in two and its labels decay. Expanding still remembers the calm one.
    """
    obs, truth, switch = two_regime_obs()
    late = slice(switch + TRAIN, len(obs))  # trailing window is now all-wild

    expanding = rolling_hmm_states(
        obs, train_size=TRAIN, refit_every=5, mode="expanding"
    )
    trailing = rolling_hmm_states(obs, train_size=TRAIN, refit_every=5, mode="trailing")

    exp_acc = (expanding[late] == truth[late]).mean()
    tra_acc = (trailing[late] == truth[late]).mean()
    assert exp_acc > 0.9
    assert exp_acc > tra_acc


def test_survives_a_degenerate_fit():
    """A degenerate fit must be labelled, not crash the backtest.

    EM can leave a state with no training bars assigned to it, whose transition
    row then sums to zero -- hmmlearn's predict rejects such a model outright.
    """
    obs, _, _ = two_regime_obs()
    obs[300:] *= 10.0

    states = rolling_hmm_states(obs, train_size=TRAIN, refit_every=5)

    assert (states[TRAIN:] != WARMUP).all()


def test_labels_are_canonical_across_refits():
    """State 0 must mean the same thing across every refit.

    Raw HMM state ids are arbitrary per fit. With order_by='var', state 0 must
    always be the calm regime -- otherwise a refit silently flips the meaning of
    every downstream signal.
    """
    obs, _, _ = two_regime_obs()
    states = rolling_hmm_states(
        obs, n_states=2, train_size=TRAIN, refit_every=5, order_by="var"
    )
    labelled = states != WARMUP
    ret = obs[labelled][:, 0]
    calm_vol = ret[states[labelled] == 0].std()
    wild_vol = ret[states[labelled] == 1].std()
    assert calm_vol < wild_vol


def test_order_by_mean_ranks_states_by_drift():
    obs, _, _ = two_regime_obs()
    states = rolling_hmm_states(
        obs, n_states=2, train_size=TRAIN, refit_every=5, order_by="mean"
    )
    labelled = states != WARMUP
    ret = obs[labelled][:, 0]
    assert ret[states[labelled] == 0].mean() < ret[states[labelled] == 1].mean()


def test_refit_every_is_honoured():
    """refit_every=n must fit ceil(labelled / n) models, not one per bar."""
    obs, _, _ = two_regime_obs()
    fits = []
    states = rolling_hmm_states(
        obs, train_size=TRAIN, refit_every=25, _on_fit=fits.append
    )
    n_labelled = int((states != WARMUP).sum())
    assert len(fits) == int(np.ceil(n_labelled / 25))


def test_rejects_series_shorter_than_train_size():
    obs, _, _ = two_regime_obs(n_calm=30, n_wild=30)
    with pytest.raises(ValueError, match="train_size"):
        rolling_hmm_states(obs, train_size=TRAIN)


def test_rejects_unmasked_warmup_rows():
    logret, _ = two_regime_series()
    feat = returns_vol_features(100 * np.exp(np.cumsum(logret)))  # leading NaNs
    with pytest.raises(ValueError, match="NaN"):
        rolling_hmm_states(feat, train_size=TRAIN)


def test_indicator_runs_on_a_close_frame():
    logret, _ = two_regime_series()
    idx = pd.date_range("2024-01-01", periods=len(logret), freq="D", tz="UTC")
    close = pd.DataFrame(
        {
            "A": 100 * np.exp(np.cumsum(logret)),
            "B": 100 * np.exp(np.cumsum(logret[::-1])),
        },
        index=idx,
    )
    ind = HMMRegime.run(close, n_states=2, train_size=TRAIN, refit_every=25)

    assert ind.regime.shape == close.shape
    assert ind.regime.index.equals(close.index)
    assert set(np.unique(ind.regime.values)) <= {WARMUP, 0, 1}
