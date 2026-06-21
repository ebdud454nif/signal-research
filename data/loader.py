"""
data/loader.py
==============
下载并缓存日频价格（需联网）。

缓存到本地 parquet -> 研究可复现 (reproducible)。
依赖：pip install yfinance pyarrow
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

CACHE_DIR = Path(__file__).parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)


def load_prices(
    tickers: list[str],
    start: str = "2015-01-01",
    end: str | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """返回 DataFrame：index=日期，每列一只标的的复权收盘价。"""
    import yfinance as yf

    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    key = f"{'_'.join(sorted(tickers))}_{start}_{end}"
    cache_path = CACHE_DIR / f"{key}.parquet"
    if use_cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    px = raw["Close"].copy()
    if isinstance(px, pd.Series):
        px = px.to_frame(tickers[0])
    px = px.dropna(how="all").ffill().dropna()
    px.to_parquet(cache_path)
    return px


# 起步用的小标的池：流动性好、历史长，单资产时序研究够用。
DEFAULT_UNIVERSE = ["SPY", "QQQ", "AAPL", "MSFT", "XOM", "JPM"]


if __name__ == "__main__":
    px = load_prices(["SPY"], start="2015-01-01")
    print(px.tail())
    print(f"\n共 {len(px)} 个交易日，已缓存到 {CACHE_DIR}")
