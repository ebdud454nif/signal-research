"""
plot_equity.py
==============
把回测净值画成图：策略(不同成本) vs 买入持有 SPY。
一张图胜过一堆数字 —— 直观看到"成本如何把曲线一层层压下去"。
输出：results/equity_curve.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无界面后端：只存文件、不弹窗，适合脚本/服务器
import matplotlib.pyplot as plt  # noqa: E402

# Windows 中文字体，否则中文会显示成方块
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False  # 负号正常显示

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data"))

from backtest import backtest_reversal  # noqa: E402
from loader import load_prices          # noqa: E402

# 1) 真实 SPY 价格
prices = load_prices(["SPY"], start="2015-01-01")["SPY"]

# 2) 画布
fig, ax = plt.subplots(figsize=(11, 6))

# 3) 基准：买入持有（价格归一化到从 1 出发，才能和策略净值同图对比）
buy_hold = prices / prices.iloc[0]
ax.plot(buy_hold.index, buy_hold.values,
        label="买入持有 SPY", color="black", lw=2.2)

# 4) 不同成本下的策略净值曲线
colors = {0.0: "#2ca02c", 1.0: "#ff7f0e", 5.0: "#d62728"}
for cost, color in colors.items():
    ledger = backtest_reversal(prices, lookback=1, cost_bps=cost)
    final = ledger["equity"].iloc[-1] - 1.0
    ax.plot(ledger.index, ledger["equity"].values,
            label=f"反转策略 @ {cost:.0f}bp 成本  (净 {final:+.0%})",
            color=color, lw=1.5)

# 5) 本金水平线 + 标注
ax.axhline(1.0, color="gray", ls="--", lw=1, alpha=0.7)
ax.set_title("短期反转策略 vs 买入持有 —— 真实 SPY (2015–2026)\n"
             "成本越高，曲线被压得越低；5bp 时策略亏穿本金",
             fontsize=13)
ax.set_xlabel("日期")
ax.set_ylabel("净值（本金=1）")
ax.legend(loc="upper left", framealpha=0.9)
ax.grid(True, alpha=0.3)
fig.tight_layout()

# 6) 存图
out_path = ROOT / "results" / "equity_curve.png"
fig.savefig(out_path, dpi=120)
print(f"已保存净值曲线图 -> {out_path}")
