"""Pure predicates that check a lake parquet against the contract in lake_config.json.

Kept separate from `validate_lake.py` so they can be tested without a lake on disk.
Every function returns a list of human-readable problems -- empty means clean --
rather than raising, so one bad symbol does not hide the rest.

`rth_issues` is the one worth understanding. `lake_config.json` records that
Postgres stores naive Europe/Oslo wall-clock, and that sub-daily resolutions
therefore need an Oslo->UTC conversion on export. A missed or double-applied shift
produces a parquet that is still perfectly well-formed -- right dtypes, sorted,
unique, no NaNs -- but whose bars sit outside the US trading session. Nothing else
in this file would notice.
"""

from datetime import time
from typing import Any, cast

import pandas as pd

EXPECTED_COLS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "wap",
    "trade_count",
    "adj_factor",
    "fracdiff_close",
    "realized_vol_20",
    "vwap_dev_20",
]

# Columns that are raw market data and may never be NaN. The engineered features
# are excluded: their leading warm-up rows are NaN by construction.
RAW_COLS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "wap",
    "trade_count",
    "adj_factor",
]

SESSION_OPEN = time(9, 30)
SESSION_CLOSE = time(16, 0)


def rth_issues(
    index: pd.DatetimeIndex, resolution: str, tz: str = "America/New_York"
) -> list[str]:
    """Check that intraday bars fall inside a US regular trading session.

    Bars are stamped at their *start*, so a bar may open at 15:55 but never at
    16:00 -- the close is exclusive. The comparison is done in `tz`, not UTC, so
    it is correct across DST: 09:30 New York is 13:30 UTC in summer and 14:30 UTC
    in winter, and a check hardcoded to either would reject half the year.

    Daily bars are date markers stamped at 00:00 UTC rather than session
    timestamps, so they are skipped -- an RTH check would flag every one of them.

    Args:
        index: The bar index, timezone-aware.
        resolution: Lake resolution, e.g. "daily" or "min5". "daily" is skipped.
        tz: Exchange timezone the session is defined in.

    Returns:
        A one-element list describing the violation, or [] if clean.

    Author: Leif Naess
    """
    if resolution == "daily" or len(index) == 0:
        return []

    # pandas-stubs omits DatetimeIndex.time / .dayofweek, though both exist.
    local = cast(Any, index.tz_convert(tz))
    in_session = (
        (local.time >= SESSION_OPEN)
        & (local.time < SESSION_CLOSE)
        & (local.dayofweek < 5)
    )
    n_bad = int((~in_session).sum())
    if n_bad == 0:
        return []

    first = local[~in_session][0]
    return [
        f"{n_bad} bars outside the {tz} session "
        f"[{SESSION_OPEN:%H:%M}, {SESSION_CLOSE:%H:%M}) Mon-Fri; "
        f"first is {first} -- was the Oslo->UTC conversion applied on export?"
    ]


def schema_issues(df: pd.DataFrame, label: str) -> list[str]:
    """Check columns, index and layout against the lake contract.

    Args:
        df: One symbol's bars.
        label: Name to prefix problems with, e.g. the symbol.

    Returns:
        A list of problems; empty means clean.

    Author: Leif Naess
    """
    issues = []
    if list(df.columns) != EXPECTED_COLS:
        issues.append(f"{label}: columns {list(df.columns)}")
    if df.index.name != "datetime":
        issues.append(f"{label}: index name {df.index.name!r}")
    if str(df.index.dtype) != "datetime64[ns, UTC]":
        issues.append(f"{label}: index dtype {df.index.dtype}")
    if not (df.index.is_monotonic_increasing and df.index.is_unique):
        issues.append(f"{label}: index not sorted/unique")
    if "symbol" in df.columns:
        # The symbol belongs in the filename. As a column it stops being a
        # dimension, and vbt's pull then returns a flat frame with no symbol axis.
        issues.append(f"{label}: leaked symbol column")
    return issues


def price_issues(df: pd.DataFrame, label: str) -> list[str]:
    """Check OHLC coherence, raw-data completeness and the adjustment factor.

    Args:
        df: One symbol's bars.
        label: Name to prefix problems with, e.g. the symbol.

    Returns:
        A list of problems; empty means clean.

    Author: Leif Naess
    """
    issues = []
    missing = [c for c in RAW_COLS + ["high", "low"] if c not in df.columns]
    if missing:
        return [f"{label}: missing columns {missing}"]

    ohlc = df[["open", "high", "low", "close"]]
    if bool((df.high < df.low).any()) or bool(
        (ohlc.max(axis=1) > df.high + 1e-9).any()
    ):
        issues.append(f"{label}: OHLC violation")
    if bool(df[RAW_COLS].isna().to_numpy().any()):
        issues.append(f"{label}: NaN in raw OHLCV")
    if not bool(df["adj_factor"].between(0.5, 1.0 + 1e-9).all()):
        issues.append(f"{label}: adj_factor outside (0.5, 1.0]")
    if abs(float(df["adj_factor"].iloc[-1]) - 1.0) > 1e-9:
        # Dividend adjustment is retroactive: the factor is 1.0 at the most recent
        # bar and shrinks going back. A last bar != 1.0 means the series is scaled
        # to a stale reference date.
        issues.append(f"{label}: adj_factor must converge to 1.0 at the last bar")
    return issues


def leading_nans_only(s: pd.Series) -> bool:
    """Check that a feature's NaNs are all a leading warm-up, with no interior gap.

    Features are computed over the full history before any slicing, so an interior
    NaN is a real hole in the data rather than a warm-up artefact.

    Args:
        s: One engineered feature column.

    Returns:
        True if every NaN is in a leading run.

    Author: Leif Naess
    """
    isna = s.isna().to_numpy()
    n_leading = int(isna.argmin()) if isna.any() else 0
    if not isna.any():
        return True
    if isna.all():
        return True
    return bool(isna[:n_leading].all() and not isna[n_leading:].any())
