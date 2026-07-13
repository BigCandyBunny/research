"""Validate the lake: file layout, schema, completeness, and vbt round-trip.

Reads the canonical lake at $LAKE_ROOT (written by trade-flow), not a copy in
this repo -- vbtpro is a consumer of the lake, not its owner.
"""

import os
from pathlib import Path
from typing import cast

import pandas as pd
import pyarrow.parquet as pq
from dotenv import load_dotenv
from vectorbtpro import vbt

load_dotenv(Path(__file__).parent / ".env")
LAKE_ROOT = Path(os.environ.get("LAKE_ROOT", "/mnt/data/lake"))
LAKE = LAKE_ROOT / "daily"
# Lowercase end to end — project convention (2026-07-12). VBT resolves OHLCV
# case-insensitively, so data.close / data.ohlcv / PF still work.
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

files = sorted(LAKE.glob("*.parquet"))
print(f"=== files: {len(files)} ===")

rows, issues = {}, []
for f in files:
    df = pd.read_parquet(f)
    rows[f.stem] = len(df)
    if list(df.columns) != EXPECTED_COLS:
        issues.append(f"{f.stem}: columns {list(df.columns)}")
    if df.index.name != "datetime":
        issues.append(f"{f.stem}: index name {df.index.name!r}")
    if str(df.index.dtype) != "datetime64[ns, UTC]":
        issues.append(f"{f.stem}: index dtype {df.index.dtype}")
    if not (df.index.is_monotonic_increasing and df.index.is_unique):
        issues.append(f"{f.stem}: index not sorted/unique")
    if "symbol" in df.columns:
        issues.append(f"{f.stem}: leaked symbol column")
    ohlc = df[["open", "high", "low", "close"]]
    if (df.high < df.low).any() or (ohlc.max(axis=1) > df.high + 1e-9).any():
        issues.append(f"{f.stem}: OHLC violation")
    base = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "wap",
        "trade_count",
        "adj_factor",
    ]
    if bool(df[base].isna().to_numpy().any()):
        issues.append(f"{f.stem}: NaN in raw OHLCV")
    if not df["adj_factor"].between(0.5, 1.0 + 1e-9).all():
        issues.append(f"{f.stem}: adj_factor outside (0.5, 1.0]")
    if abs(df["adj_factor"].iloc[-1] - 1.0) > 1e-9:
        issues.append(f"{f.stem}: adj_factor must converge to 1.0 at the last bar")

n = set(rows.values())
print(f"rows per symbol: {n} (identical: {len(n) == 1})")
print(f"schema/index/OHLC issues: {issues if issues else 'none'}")

sample = pd.read_parquet(files[0])
print(f"\n=== {files[0].stem} schema ===")
print(pq.ParquetFile(files[0]).schema_arrow)

print("\n=== warm-up NaNs (expected: fracdiff=54 @ d=0.4/1e-3, rv=20, vwap=19) ===")
nan_counts = {c: int(sample[c].isna().sum()) for c in EXPECTED_COLS[-3:]}
print(nan_counts)
print(
    "all NaNs are leading (warm-up), none interior:",
    all(
        sample[c].isna().to_numpy()[: nan_counts[c]].all()
        and not sample[c].isna().to_numpy()[nan_counts[c] :].any()
        for c in nan_counts
    ),
)

print("\n=== vbt.ParquetData.pull(lake/daily/*.parquet) ===")
data = vbt.ParquetData.pull(paths=str(LAKE / "*.parquet"))
print("symbols:", len(data.symbols), "->", list(data.symbols)[:6], "...")
print(
    "index:",
    data.wrapper.index[0],
    "->",
    data.wrapper.index[-1],
    f"({len(data.wrapper.index)} rows)",
)
print("features:", list(data.features))

close = cast(pd.DataFrame, data.get("close"))
print(f"\nClose frame: {close.shape} (rows x symbols)")
print(close.iloc[-3:, :5].to_string())
print("\nany NaN in Close across the panel:", bool(close.isna().any().any()))
print("\ntail of engineered features (AAPL):")
feat = pd.DataFrame(
    {
        c: cast(pd.DataFrame, data.get(c))["AAPL"]
        for c in ["fracdiff_close", "realized_vol_20", "vwap_dev_20"]
    }
)
print(feat.tail(3).to_string())
