"""
plot_drawdown.py
================
"水下回撤图" (underwater plot)：净值相对历史最高点回撤了多少。
曲线沉得越深 = 当时亏得越惨、越难扛。直观回答"扛不扛得住"。
输出：results/drawdown.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data"))

from backtest import backtest_reversal       # noqa: E402
from metrics import drawdown_series           # noqa: E402
from loader import load_prices               # noqa: E402

prices = load_prices(["SPY"], start="2015-01-01")["SPY"]

# 两条收益序列：买入持有 vs 反转策略(1bp 成本)
bh_ret = prices.pct_change()
strat_ret = backtest_reversal(prices, lookback=1, cost_bps=1.0)["net_ret"]

dd_bh = drawdown_series(bh_ret) * 100        # 转成百分数
dd_strat = drawdown_series(strat_ret) * 100

fig, ax = plt.subplots(figsize=(11, 5.5))

# fill_between: 从回撤曲线填到 0，形成"水下"阴影
ax.fill_between(dd_bh.index, dd_bh.values, 0,
                color="black", alpha=0.25,
                label=f"买入持有 SPY (最深 {dd_bh.min():.0f}%)")
ax.fill_between(dd_strat.index, dd_strat.values, 0,
                color="#d62728", alpha=0.40,
                label=f"反转策略 @1bp (最深 {dd_strat.min():.0f}%)")

ax.axhline(0, color="gray", lw=1)
ax.set_title("水下回撤图 —— 距历史最高点的跌幅（越深越难扛）\n"
             "真实 SPY (2015–2026)：反转策略回撤更深,却换不来更高收益",
             fontsize=13)
ax.set_xlabel("日期")
ax.set_ylabel("回撤 (%)")
ax.legend(loc="lower left", framealpha=0.9)
ax.grid(True, alpha=0.3)
fig.tight_layout()

out_path = ROOT / "results" / "drawdown.png"
fig.savefig(out_path, dpi=120)
print(f"已保存水下回撤图 -> {out_path}")
