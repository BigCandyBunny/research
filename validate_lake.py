"""Validate the lake: file layout, schema, completeness, session hours, vbt round-trip.

Reads the canonical lake at $LAKE_ROOT (written by trade-flow), not a copy in
this repo -- vbtpro is a consumer of the lake, not its owner. Checks every
resolution present unless one is named.

Usage:  python validate_lake.py [daily|min5]

The predicates live in `lake_checks` so they can be tested without a lake on disk.
"""

import os
import sys
from pathlib import Path
from typing import Any, cast

import pandas as pd
from dotenv import load_dotenv
from vectorbtpro import vbt

from lake_checks import (
    EXPECTED_COLS,
    leading_nans_only,
    price_issues,
    rth_issues,
    schema_issues,
)

load_dotenv(Path(__file__).parent / ".env")
LAKE_ROOT = Path(os.environ.get("LAKE_ROOT", "/mnt/data/lake"))
FEATURES = ["fracdiff_close", "realized_vol_20", "vwap_dev_20"]


def check(resolution: str) -> bool:
    """Validate one resolution of the lake and print a report.

    Args:
        resolution: Subdirectory of $LAKE_ROOT, e.g. "daily" or "min5".

    Returns:
        True if the resolution is clean.

    Author: Leif Naess
    """
    lake = LAKE_ROOT / resolution
    files = sorted(lake.glob("*.parquet"))
    print(f"\n{'=' * 70}\n=== {resolution}: {len(files)} files\n{'=' * 70}")
    if not files:
        print("  no parquet files -- nothing to check")
        return False

    rows: dict[str, int] = {}
    issues: list[str] = []
    for f in files:
        df = pd.read_parquet(f)
        rows[f.stem] = len(df)
        issues += schema_issues(df, f.stem)
        issues += price_issues(df, f.stem)
        issues += rth_issues(cast(pd.DatetimeIndex, df.index), resolution)

    counts = set(rows.values())
    aligned = len(counts) == 1
    print(f"rows per symbol: {sorted(counts)} (identical: {aligned})")
    if not aligned:
        # Not fatal, but it means vbt will union the index and NaN-fill the
        # laggards, which silently shortens any cross-sectional study.
        longest = max(rows.values())
        behind = sorted(s for s, n in rows.items() if n < longest)
        print(f"  symbols behind the leader: {behind}")

    sample = pd.read_parquet(files[0])
    feat = {c: cast(pd.Series, sample[c]) for c in FEATURES}
    interior = [c for c, s in feat.items() if not leading_nans_only(s)]
    nan_counts = {c: int(s.isna().sum()) for c, s in feat.items()}
    print(f"warm-up NaNs ({files[0].stem}): {nan_counts}")
    print(f"  all leading (no interior gaps): {not interior}")
    if interior:
        issues.append(f"{files[0].stem}: interior NaNs in {interior}")

    print(f"schema/OHLC/session issues: {issues if issues else 'none'}")

    data: Any = vbt.ParquetData.pull(paths=str(lake / "*.parquet"))
    close = cast(pd.DataFrame, data.get("close"))
    idx = data.wrapper.index
    print(
        f"vbt pull: {len(data.symbols)} symbols, close {close.shape} (rows x symbols)"
    )
    print(f"  index: {idx[0]} -> {idx[-1]}")
    print(f"  features: {list(data.features)}")
    if list(data.features) != EXPECTED_COLS:
        issues.append(f"{resolution}: vbt sees features {list(data.features)}")

    ok = not issues
    print(f"\n  {resolution}: {'CLEAN' if ok else f'{len(issues)} ISSUE(S)'}")
    return ok


wanted = sys.argv[1:] or sorted(d.name for d in LAKE_ROOT.iterdir() if d.is_dir())
results = {r: check(r) for r in wanted}

print(f"\n{'=' * 70}")
for r, ok in results.items():
    print(f"  {r:<8} {'CLEAN' if ok else 'ISSUES'}")
sys.exit(0 if all(results.values()) else 1)
