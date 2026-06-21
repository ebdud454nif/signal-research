"""
run_real_backtest.py
====================
把反转策略放到真实 SPY 数据上跑 —— 真正的考验。

人工数据上策略赚 3000%+，因为那是"纯净无杂质的反转"。
真实市场会残酷得多：边际很薄，且很可能被交易成本吃光。
这一步就是要亲眼看到"理想"和"现实"的差距。
"""

from __future__ import annotations

import sys
from pathlib import Path

# 让脚本能找到 src/ 和 data/ 两个目录里的模块
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data"))

from backtest import backtest_reversal, summarize          # noqa: E402
from signals import past_return_signal, forward_return, information_coefficient  # noqa: E402
from loader import load_prices                             # noqa: E402

# 1) 加载真实 SPY 价格（已缓存到 data/cache，无需重新联网）
px = load_prices(["SPY"], start="2015-01-01")
prices = px["SPY"]
print(f"SPY: {len(prices)} 个交易日, {prices.index[0].date()} ~ {prices.index[-1].date()}\n")

# 2) 先看预测力：真实 SPY 的 1 日反转 IC 还在吗？
sig = past_return_signal(prices, lookback=1)
fwd = forward_return(prices, horizon=1)
ic = information_coefficient(sig, fwd)
print("=== 预测力 (signals.py) ===")
print(f"1日信号 -> 1日未来:  IC = {ic.ic:+.3f}, t = {ic.t_stat:+.1f}, "
      f"显著={ic.is_significant}")
print("(对照：人工数据 IC=-0.139。真实市场弱得多)\n")

# 3) 再看净值：1 日反转策略在不同成本下的真实表现
print("=== 净值 (backtest.py)，反转策略 lookback=1 ===")
for cost in (0.0, 1.0, 5.0):
    ledger = backtest_reversal(prices, lookback=1, cost_bps=cost)
    print(f"--- 单边成本 = {cost} bp ---")
    summarize(ledger).show()
    print()
