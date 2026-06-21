"""
metrics.py
==========
绩效评估工具箱：把一条收益序列压缩成几个"研究员真正在看"的数字。

核心信念：**单看总收益会骗人。** 高收益但巨幅回撤的策略，现实里拿不住。
风险调整后收益 (Sharpe) 和最大回撤 (max drawdown) 才是评判的核心。

约定：传入的是"每日收益率"序列(simple return)，一年按 252 个交易日折算。
为简化，无风险利率取 0（研究阶段常见做法；要严谨可减去当期短债利率）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


# ---------------------------------------------------------------------------
# 绩效指标容器
# ---------------------------------------------------------------------------
@dataclass
class PerfMetrics:
    n_days: int
    ann_return: float    # 年化收益 (CAGR)
    ann_vol: float       # 年化波动率
    sharpe: float        # 夏普比率（风险调整后收益）—— 头号指标
    max_drawdown: float  # 最大回撤（负数，越接近 0 越好）
    hit_rate: float      # 胜率（赚钱天数占比）

    def show(self, name: str = "") -> None:
        tag = f"[{name}] " if name else ""
        print(f"{tag}交易日数      : {self.n_days}")
        print(f"{tag}年化收益      : {self.ann_return:+.1%}")
        print(f"{tag}年化波动率    : {self.ann_vol:.1%}")
        print(f"{tag}夏普比率      : {self.sharpe:+.2f}   <- 风险调整后,越高越好")
        print(f"{tag}最大回撤      : {self.max_drawdown:.1%}   <- 最惨跌幅")
        print(f"{tag}胜率          : {self.hit_rate:.1%}")


# ---------------------------------------------------------------------------
# 主函数：一条收益序列 -> 全套指标
# ---------------------------------------------------------------------------
def performance(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> PerfMetrics:
    """从每日收益率序列算出全套绩效指标。"""
    r = returns.dropna()           # 去掉开头的 NaN
    n = len(r)
    if n == 0:
        return PerfMetrics(0, np.nan, np.nan, np.nan, np.nan, np.nan)

    # 净值曲线：复利累乘
    equity = (1.0 + r).cumprod()

    # 年化收益 (CAGR)：把总收益按"每年"几何折算
    total_growth = equity.iloc[-1]
    ann_return = total_growth ** (periods_per_year / n) - 1.0

    # 年化波动率：日波动 × sqrt(252)（方差随时间线性增长,标准差按根号）
    ann_vol = r.std() * np.sqrt(periods_per_year)

    # 夏普比率：年化超额收益 / 年化波动。无风险利率取 0,所以分子=年化平均收益。
    sharpe = (r.mean() / r.std()) * np.sqrt(periods_per_year) if r.std() > 0 else np.nan

    # 最大回撤：净值相对"历史最高水位"的最大跌幅
    running_max = equity.cummax()            # 到当前为止的历史最高净值
    drawdown = equity / running_max - 1.0    # 每天距高点回撤了多少（<=0）
    max_drawdown = drawdown.min()            # 最惨的那一刻

    # 胜率：赚钱天数占比
    hit_rate = float((r > 0).mean())

    return PerfMetrics(n, float(ann_return), float(ann_vol),
                       float(sharpe), float(max_drawdown), hit_rate)


# ---------------------------------------------------------------------------
# 回撤序列（给画图用）
# ---------------------------------------------------------------------------
def drawdown_series(returns: pd.Series) -> pd.Series:
    """返回逐日回撤序列（<=0），可用于画"水下曲线"。"""
    equity = (1.0 + returns.fillna(0.0)).cumprod()
    return equity / equity.cummax() - 1.0


# ---------------------------------------------------------------------------
# 与基准的相关性（回答"危机对冲"那个问题）
# ---------------------------------------------------------------------------
def correlation(returns_a: pd.Series, returns_b: pd.Series) -> float:
    """两条收益序列的相关系数（按日期对齐后计算）。"""
    df = pd.concat([returns_a, returns_b], axis=1).dropna()
    if len(df) < 2:
        return np.nan
    return float(df.iloc[:, 0].corr(df.iloc[:, 1]))


# ---------------------------------------------------------------------------
# 样本内 / 样本外稳定性检查（防过拟合的底线）
# ---------------------------------------------------------------------------
def in_out_sample_sharpe(
    returns: pd.Series, split: float = 0.5, periods_per_year: int = TRADING_DAYS
) -> tuple[float, float]:
    """
    把序列按时间切成前后两段，各算一次夏普。
    若"样本外"(后半段)夏普和"样本内"(前半段)差不多,说明结果较稳健;
    若后半段崩了,要警惕前半段是过拟合/运气。
    """
    r = returns.dropna()
    k = int(len(r) * split)
    in_sharpe = performance(r.iloc[:k], periods_per_year).sharpe
    out_sharpe = performance(r.iloc[k:], periods_per_year).sharpe
    return in_sharpe, out_sharpe


if __name__ == "__main__":
    # 自检：造两条已知性质的收益序列，确认指标合理。
    rng = np.random.default_rng(0)
    n = 252 * 5

    # A) 稳定上涨、低波动 -> 应当高夏普、小回撤
    good = pd.Series(rng.normal(0.0005, 0.008, n))
    # B) 零漂移纯噪声 -> 夏普应当接近 0
    noise = pd.Series(rng.normal(0.0, 0.012, n))

    print("=== 自检：高质量收益 vs 纯噪声 ===\n")
    performance(good).show("好策略")
    print()
    performance(noise).show("纯噪声")
    print(f"\n两者相关性: {correlation(good, noise):+.2f}  (应当接近 0)")
    i, o = in_out_sample_sharpe(good)
    print(f"好策略 样本内/样本外 夏普: {i:+.2f} / {o:+.2f}  (应当都为正且接近)")
