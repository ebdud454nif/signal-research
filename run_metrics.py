"""
run_metrics.py
==============
用 metrics.py 解剖真实 SPY 上的反转策略：
不止看"赚多少"，而是看"赚得值不值(夏普)、扛不扛得住(回撤)、稳不稳(样本外)、
和大盘是不是反着走(相关性)"。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data"))

from backtest import backtest_reversal                         # noqa: E402
from metrics import performance, correlation, in_out_sample_sharpe  # noqa: E402
from loader import load_prices                                 # noqa: E402

prices = load_prices(["SPY"], start="2015-01-01")["SPY"]
bh_ret = prices.pct_change()  # 买入持有的每日收益

print("=" * 55)
print("基准：买入持有 SPY")
print("=" * 55)
performance(bh_ret).show()

for cost in (0.0, 1.0):
    print("\n" + "=" * 55)
    print(f"反转策略 lookback=1, 成本={cost}bp")
    print("=" * 55)
    net_ret = backtest_reversal(prices, lookback=1, cost_bps=cost)["net_ret"]
    performance(net_ret).show()
    corr = correlation(net_ret, bh_ret)
    print(f"与大盘相关性  : {corr:+.2f}   <- 负=危机里反向(对冲价值)")
    i, o = in_out_sample_sharpe(net_ret)
    print(f"样本内/外 夏普 : {i:+.2f} / {o:+.2f}   <- 后半段没崩=较稳健")
