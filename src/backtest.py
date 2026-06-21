"""
backtest.py
===========
把"最强信号"变成真实持仓,跑出一条净值曲线 (equity curve)。

研究流程到这一步的逻辑：
    signals.py 告诉我们 *哪个* 信号有预测力（短期反转最强，IC<0）。
    backtest.py 回答 *那又怎样* —— 如果真按它交易，账户会变成什么样？

一条回测流水线只有四个环节：
    信号 signal  ->  持仓 position  ->  每日盈亏 P&L  ->  净值 equity
                                            ^
                                        扣掉交易成本

三条不能破的纪律（也是最常见的三个 bug）：
  1) 绝不偷看未来：t 日持仓只能用截至 t 的信号定，赚的是 t -> t+1 的钱。
  2) 换仓才花钱：成本按"持仓变化量(换手)"收，不是每天固定收。
  3) 净值是复利累乘 (1+r).cumprod()，不是简单累加。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# signals.py 和本文件同在 src/ 下，运行 `python src/backtest.py` 时可直接导入
from signals import past_return_signal


# ---------------------------------------------------------------------------
# 回测引擎：信号 -> 持仓 -> 净值
# ---------------------------------------------------------------------------
def backtest_reversal(
    prices: pd.Series,
    lookback: int = 1,
    cost_bps: float = 1.0,
) -> pd.DataFrame:
    """
    对单一资产跑一个"短期反转"策略，返回一张逐日账本 (DataFrame)。

    参数
    ----
    prices   : 价格序列（index=日期）
    lookback : 信号回看天数。研究结论里 lookback=1 反转最强。
    cost_bps : 单边交易成本，单位"基点"(basis point, 1bp = 0.01%)。
               换手 1.0 个单位的仓位收 cost_bps 个基点。

    返回一张表，每天一行，含 signal/position/gross_ret/net_ret/equity 等列。
    """
    # 1) 信号：过去 lookback 天的累计收益（正=过去在涨，负=过去在跌）
    signal = past_return_signal(prices, lookback)

    # 2) 信号 -> 持仓：反转策略，逆着最近涨跌下注。
    #    过去涨(signal>0) -> 做空(-1)；过去跌 -> 做多(+1)。
    #    这个负号就是"反转"的灵魂；若是动量信号则不加负号。
    position = -np.sign(signal)

    # 3) 资产每日真实涨跌（用简单收益 pct_change 算"真金白银"的盈亏）
    asset_ret = prices.pct_change()

    # 4) 今天实际持有的仓位：昨天收盘就定好的 -> shift(1)。
    #    *** 这一步严防未来函数：今天赚的钱只能用昨天就持有的仓位。***
    held = position.shift(1)

    # 5) 策略毛收益 = 持有的仓位 × 当天资产涨跌
    gross_ret = held * asset_ret

    # 6) 交易成本：只有换仓才花钱。
    #    换手 turnover = |今天持仓 - 昨天持仓|；从 +1 翻到 -1 换手=2。
    turnover = held.diff().abs().fillna(0.0)  # 先把开头的 NaN 填 0，否则 NaN*0 仍是 NaN
    cost = turnover * (cost_bps / 1e4)        # 基点 -> 小数
    net_ret = gross_ret - cost                # 扣成本后的净收益

    # 7) 净值曲线：每日净收益复利累乘（起点=1，即 1 块钱本金）
    equity = (1.0 + net_ret.fillna(0.0)).cumprod()

    return pd.DataFrame(
        {
            "price": prices,
            "signal": signal,
            "position": position,
            "asset_ret": asset_ret,
            "turnover": turnover,
            "gross_ret": gross_ret,
            "net_ret": net_ret,
            "equity": equity,
        }
    )


# ---------------------------------------------------------------------------
# 回测小结：把一张账本压缩成几个关键数字
# ---------------------------------------------------------------------------
@dataclass
class BacktestSummary:
    n_days: int             # 交易日数
    buy_hold_return: float  # 同期"买入持有"总收益（对照基准）
    gross_return: float     # 策略毛收益（未扣成本）
    net_return: float       # 策略净收益（扣成本后）—— 真正落袋的
    avg_turnover: float     # 平均每日换手（衡量交易有多频繁）

    def show(self) -> None:
        print(f"交易日数            : {self.n_days}")
        print(f"买入持有 总收益     : {self.buy_hold_return:+.1%}   (基准对照)")
        print(f"策略 毛收益(无成本) : {self.gross_return:+.1%}")
        print(f"策略 净收益(扣成本) : {self.net_return:+.1%}   <- 真正落袋")
        print(f"平均每日换手        : {self.avg_turnover:.2f}   "
              f"(越高=交易越频繁=越怕成本)")


def summarize(ledger: pd.DataFrame) -> BacktestSummary:
    """从逐日账本里提炼出关键绩效数字。"""
    gross_equity = (1.0 + ledger["gross_ret"].fillna(0.0)).cumprod()
    bh_equity = (1.0 + ledger["asset_ret"].fillna(0.0)).cumprod()
    return BacktestSummary(
        n_days=int(ledger["net_ret"].notna().sum()),
        buy_hold_return=float(bh_equity.iloc[-1] - 1.0),
        gross_return=float(gross_equity.iloc[-1] - 1.0),
        net_return=float(ledger["equity"].iloc[-1] - 1.0),
        avg_turnover=float(ledger["turnover"].mean()),
    )


if __name__ == "__main__":
    # 用和 signals.py 自检里一样的"人工反转数据"先验证引擎：
    # 已知这段数据里埋了反转(phi<0)，所以反转策略的净值曲线应当向上。
    # —— 先在"已知答案"的数据上验证工具，再用到真实数据，是研究员的标准做法。
    rng = np.random.default_rng(0)
    n, phi = 3000, -0.15
    r = np.zeros(n)
    eps = rng.normal(0, 0.01, n)
    for t in range(1, n):
        r[t] = phi * r[t - 1] + eps[t]
    prices = pd.Series(100 * np.exp(np.cumsum(r)))

    print("=== 人工反转数据上的反转策略 (lookback=1) ===\n")
    for cost in (0.0, 1.0, 5.0):
        ledger = backtest_reversal(prices, lookback=1, cost_bps=cost)
        print(f"--- 单边成本 = {cost} bp ---")
        summarize(ledger).show()
        print()
