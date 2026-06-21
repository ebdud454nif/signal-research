"""
signals.py
==========
收益可预测性研究的核心工具箱。

研究的问题只有一个、但很本质：
    "过去的收益，能不能预测未来的收益？"

如果过去涨得多 -> 未来更可能涨，叫 **动量 (momentum)**；
如果过去涨得多 -> 未来更可能跌，叫 **反转 (reversal / mean reversion)**。
本质上，这就是在问"收益序列的自相关 (autocorrelation) 结构是怎样的"——
正是时间序列分析的核心。

衡量"预测力"的标准工具是 **信息系数 (Information Coefficient, IC)**：
信号值与未来收益之间的（秩）相关系数。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# 1. 收益率
# ---------------------------------------------------------------------------
def log_returns(prices: pd.Series) -> pd.Series:
    """
    对数收益率 r_t = ln(P_t / P_{t-1})。
    量化里普遍用 log return：可加（多期收益直接相加）、且更接近正态。
    """
    return np.log(prices / prices.shift(1))


# ---------------------------------------------------------------------------
# 2. 信号构建：过去 lookback 天的累计收益
# ---------------------------------------------------------------------------
def past_return_signal(prices: pd.Series, lookback: int) -> pd.Series:
    """
    signal_t = 过去 lookback 天的累计对数收益。
    这是最朴素的动量/反转信号：信号为正=过去在涨，为负=过去在跌。
    """
    r = log_returns(prices)
    return r.rolling(lookback).sum()


# ---------------------------------------------------------------------------
# 3. 未来收益：接下来 horizon 天的收益（我们想预测的对象）
# ---------------------------------------------------------------------------
def forward_return(prices: pd.Series, horizon: int) -> pd.Series:
    """
    fwd_t = 从 t 到 t+horizon 的对数收益。
    用 shift(-horizon) 把未来收益对齐到当前时点 t。

    *** 这里是未来函数 (lookahead bias) 最容易出错的地方：***
    信号 signal_t 只能用截至 t 的信息；它要预测的是 t 之后才发生的 fwd_t。
    二者在时间上必须严格"信号在前、收益在后"，绝不能重叠。
    """
    fwd = np.log(prices.shift(-horizon) / prices)
    return fwd


# ---------------------------------------------------------------------------
# 4. 信息系数 IC
# ---------------------------------------------------------------------------
@dataclass
class ICResult:
    ic: float          # 信号与未来收益的相关系数（正=动量，负=反转）
    n: int             # 有效样本数
    t_stat: float      # 显著性（粗略）
    method: str

    @property
    def is_significant(self) -> bool:
        return abs(self.t_stat) > 2.0


def information_coefficient(
    signal: pd.Series, fwd_ret: pd.Series, method: str = "spearman"
) -> ICResult:
    """
    IC = corr(signal_t, fwd_ret_t)。
      - 'spearman'（秩相关，默认）：对异常值稳健，更常用；
      - 'pearson'：线性相关。

    粗略 t 统计量：t = IC * sqrt(n-2) / sqrt(1 - IC^2)，|t|>2 约等于 5% 显著。

    *** 注意：当 horizon>1 时，相邻的 fwd_ret 在时间上重叠，
        会人为放大显著性。严谨做法是用不重叠样本，或 Newey-West 调整标准误。
        本函数返回朴素 t 值，使用时需注意此局限。 ***
    """
    df = pd.concat([signal, fwd_ret], axis=1).dropna()
    df.columns = ["sig", "fwd"]
    if len(df) < 10:
        return ICResult(np.nan, len(df), np.nan, method)

    if method == "spearman":
        ic, _ = stats.spearmanr(df["sig"], df["fwd"])
    else:
        ic, _ = stats.pearsonr(df["sig"], df["fwd"])

    n = len(df)
    t_stat = ic * np.sqrt(n - 2) / np.sqrt(1 - ic**2) if abs(ic) < 1 else np.nan
    return ICResult(float(ic), n, float(t_stat), method)


# ---------------------------------------------------------------------------
# 5. IC 表：扫描多个 (lookback, horizon) 组合，看预测力的全貌
# ---------------------------------------------------------------------------
def ic_table(
    prices: pd.Series,
    lookbacks: list[int],
    horizons: list[int],
    method: str = "spearman",
) -> pd.DataFrame:
    """
    返回一张 IC 矩阵：行=信号回看窗口，列=预测未来的天数。
    解读：
      - 短回看 + 短未来 多为负 IC -> 短期反转；
      - 长回看 + 中长未来 转正 IC -> 中期动量。
    这张表直观呈现了可预测性随时间尺度的结构。
    """
    out = pd.DataFrame(index=lookbacks, columns=horizons, dtype=float)
    for lb in lookbacks:
        sig = past_return_signal(prices, lb)
        for h in horizons:
            fwd = forward_return(prices, h)
            out.loc[lb, h] = information_coefficient(sig, fwd, method).ic
    out.index.name = "lookback"
    out.columns.name = "horizon"
    return out


if __name__ == "__main__":
    # 自检：人工造一段"有反转结构"的收益序列，确认 IC 能识别出来。
    # 用 AR(1)：r_t = phi * r_{t-1} + eps；phi<0 => 反转 => 短期 IC 应为负。
    rng = np.random.default_rng(0)
    n, phi = 3000, -0.15
    r = np.zeros(n)
    eps = rng.normal(0, 0.01, n)
    for t in range(1, n):
        r[t] = phi * r[t - 1] + eps[t]
    prices = pd.Series(100 * np.exp(np.cumsum(r)))

    sig1 = past_return_signal(prices, 1)
    fwd1 = forward_return(prices, 1)
    res = information_coefficient(sig1, fwd1)
    print(f"内置 phi = {phi} (负=反转)")
    print(f"1日信号 -> 1日未来:  IC = {res.ic:.3f}, t = {res.t_stat:.1f}, "
          f"显著={res.is_significant}  (IC 应为负)")
    print("\nIC 矩阵（行=回看, 列=未来）:")
    print(ic_table(prices, lookbacks=[1, 5, 20], horizons=[1, 5, 20]).round(3))
