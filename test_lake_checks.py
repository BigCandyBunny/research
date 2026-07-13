"""Tests for `lake_checks`, the pure predicates behind `validate_lake.py`.

The RTH check is the one with teeth. `lake_config.json` warns that Postgres stores
naive Europe/Oslo wall-clock and that sub-daily resolutions therefore need an
Oslo->UTC conversion on export (`research.pipeline.localize_bars`). Nothing in this
repo verified that the conversion actually happened -- a missed or double-applied
shift would land every intraday bar outside the US session, and the parquet would
still look perfectly well-formed. That is what `rth_issues` is for.
"""

from typing import cast

import pandas as pd

from lake_checks import (
    EXPECTED_COLS,
    leading_nans_only,
    price_issues,
    rth_issues,
    schema_issues,
)


def _bars(times: list[str], tz: str = "UTC") -> pd.DatetimeIndex:
    # Force ns: pandas 2 infers `us` from strings, but the lake contract (and the
    # real parquet files) specify datetime64[ns, UTC], and schema_issues enforces it.
    idx = cast(
        pd.DatetimeIndex,
        pd.DatetimeIndex(pd.to_datetime(times), name="datetime").astype(
            "datetime64[ns]"
        ),
    )
    return idx.tz_localize(tz)


def _frame(index: pd.DatetimeIndex) -> pd.DataFrame:
    n = len(index)
    df = pd.DataFrame(
        {c: [1.0] * n for c in EXPECTED_COLS}, index=index, columns=EXPECTED_COLS
    )
    df["trade_count"] = [1] * n
    df["high"] = 2.0
    df["low"] = 0.5
    df["open"] = 1.0
    df["close"] = 1.0
    df["adj_factor"] = 1.0
    return df


# --------------------------------------------------------------------------
# rth_issues -- the Oslo->UTC conversion guard
# --------------------------------------------------------------------------


def test_rth_accepts_bars_inside_the_us_session_in_summer():
    # 13:30 UTC = 09:30 New York during EDT -- the session open.
    idx = _bars(["2026-07-13 13:30", "2026-07-13 15:00", "2026-07-13 19:55"])
    assert rth_issues(idx, "min5") == []


def test_rth_accepts_bars_inside_the_us_session_in_winter():
    # 14:30 UTC = 09:30 New York during EST. A check hardcoded to summer's 13:30
    # would reject every winter bar, so this must pass too.
    idx = _bars(["2026-01-13 14:30", "2026-01-13 20:55"])
    assert rth_issues(idx, "min5") == []


def test_rth_rejects_an_unconverted_oslo_timestamp():
    # The failure this exists to catch: Oslo wall-clock written as if it were UTC.
    # 09:30 Oslo becomes 09:30 UTC = 05:30 New York -- four hours before the open.
    idx = _bars(["2026-07-13 09:30"])
    issues = rth_issues(idx, "min5")
    assert len(issues) == 1
    assert "outside" in issues[0].lower()


def test_rth_rejects_bars_after_the_close():
    # 20:00 UTC = 16:00 New York. The close is exclusive: a bar may *start* at
    # 15:55 but never at 16:00.
    assert rth_issues(_bars(["2026-07-13 19:55"]), "min5") == []
    assert rth_issues(_bars(["2026-07-13 20:00"]), "min5") != []


def test_rth_rejects_weekend_bars():
    idx = _bars(["2026-07-11 14:00"])  # a Saturday, inside session hours
    assert rth_issues(idx, "min5") != []


def test_rth_reports_how_many_bars_are_bad():
    idx = _bars(["2026-07-13 13:30", "2026-07-13 09:30", "2026-07-13 05:00"])
    assert "2" in rth_issues(idx, "min5")[0]


def test_rth_skips_daily_bars():
    # Daily bars are date markers stamped at 00:00 UTC, not session timestamps.
    # Applying an RTH check to them would flag every single bar.
    idx = _bars(["2026-07-13 00:00", "2026-07-14 00:00"])
    assert rth_issues(idx, "daily") == []


# --------------------------------------------------------------------------
# schema_issues
# --------------------------------------------------------------------------


def test_schema_accepts_a_well_formed_frame():
    assert schema_issues(_frame(_bars(["2026-07-13 13:30"])), "AAPL") == []


def test_schema_rejects_a_leaked_symbol_column():
    # The bug the one-file-per-symbol layout exists to prevent: `symbol` as a data
    # column rather than a dimension.
    df = _frame(_bars(["2026-07-13 13:30"]))
    df["symbol"] = "AAPL"
    assert any("symbol" in i for i in schema_issues(df, "AAPL"))


def test_schema_rejects_an_unsorted_index():
    df = _frame(_bars(["2026-07-13 15:00", "2026-07-13 13:30"]))
    assert any("sorted" in i for i in schema_issues(df, "AAPL"))


def test_schema_rejects_a_naive_index():
    df = _frame(_bars(["2026-07-13 13:30"]))
    df.index = cast(pd.DatetimeIndex, df.index).tz_localize(None)
    assert any("dtype" in i for i in schema_issues(df, "AAPL"))


def test_schema_rejects_wrong_columns():
    df = _frame(_bars(["2026-07-13 13:30"])).drop(columns=["wap"])
    assert any("columns" in i for i in schema_issues(df, "AAPL"))


# --------------------------------------------------------------------------
# price_issues
# --------------------------------------------------------------------------


def test_price_accepts_a_well_formed_frame():
    assert price_issues(_frame(_bars(["2026-07-13 13:30"])), "AAPL") == []


def test_price_rejects_high_below_low():
    df = _frame(_bars(["2026-07-13 13:30"]))
    df["high"], df["low"] = 0.5, 2.0
    assert any("OHLC" in i for i in price_issues(df, "AAPL"))


def test_price_rejects_adj_factor_not_converging_to_one():
    # Adjusted prices are restated on every ex-dividend date; the factor must be
    # 1.0 at the last bar or the series is scaled to a stale reference date.
    df = _frame(_bars(["2026-07-13 13:30", "2026-07-13 13:35"]))
    df["adj_factor"] = [0.99, 0.99]
    assert any("converge" in i for i in price_issues(df, "AAPL"))


def test_price_rejects_nan_in_raw_ohlcv():
    df = _frame(_bars(["2026-07-13 13:30"]))
    df.loc[df.index[0], "close"] = float("nan")
    assert any("NaN" in i for i in price_issues(df, "AAPL"))


# --------------------------------------------------------------------------
# leading_nans_only
# --------------------------------------------------------------------------


def test_leading_nans_only_accepts_a_warmup_prefix():
    s = pd.Series([float("nan"), float("nan"), 1.0, 2.0])
    assert leading_nans_only(s)


def test_leading_nans_only_rejects_an_interior_gap():
    # Features are computed over the full history before slicing, so a NaN in the
    # middle means a real hole in the data, not a warm-up.
    s = pd.Series([float("nan"), 1.0, float("nan"), 2.0])
    assert not leading_nans_only(s)


def test_leading_nans_only_accepts_a_series_with_no_nans():
    assert leading_nans_only(pd.Series([1.0, 2.0]))
