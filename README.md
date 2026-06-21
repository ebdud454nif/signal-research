# 收益可预测性研究：短期反转 vs 时序动量

> Return Predictability Study — Short-term Reversal vs Time-series Momentum

一个聚焦、轻量的量化研究项目，只研究一个本质问题：

> **过去的收益，能不能预测未来的收益？**

如果过去涨 → 未来更可能涨，是**动量 (momentum)**；
如果过去涨 → 未来更可能跌，是**反转 (reversal)**。
本质上是在研究**收益序列的自相关结构**——时间序列分析的核心。

不依赖配对、协整搜索或 Kalman 滤波，基础设施轻量、结果可复现。

---

## 研究流程

| 阶段 | 做什么 | 代码 | 状态 |
|------|--------|------|------|
| 1. 数据 | 小型流动性标的池，复权价，本地缓存 | `data/loader.py` | ✅ |
| 2. 信号 | 过去 N 日累计收益作为动量/反转信号 | `src/signals.py` | ✅ |
| 3. 预测力分析 | IC（信息系数）+ 显著性，扫描多个回看/未来窗口 | `src/signals.py` | ✅ |
| 4. 回测 | 把最强信号变成持仓 → 净值曲线 + 交易成本 | `src/backtest.py` | ✅ |
| 5. 评估与证伪 | Sharpe / 回撤 / 样本外 / 策略弱点 | `src/metrics.py` | ✅ |

> 核心结论：1 日反转在 SPY 上 IC 统计显著但边际很薄，扣交易成本后样本外几乎归零，
> 且在风险调整收益（Sharpe）与回撤上均被买入持有压制——**具研究价值，但非可直接部署的策略**。
> 完整结论见 [`FINDINGS.md`](FINDINGS.md)。

---

## 快速开始

```bash
pip install -r requirements.txt

# 跑通研究核心（用人工反转数据自检，无需联网）
python src/signals.py

# 拉取真实数据（需联网）
python data/loader.py

# 真实数据上的回测与评估
python run_real_backtest.py
python run_metrics.py

# 生成图表到 results/
python plot_equity.py
python plot_drawdown.py
```

运行 `python src/signals.py` 会输出：内置的反转结构被 IC 准确识别，
并打印一张 IC 矩阵（短周期反转最强、随周期衰减）。

---

## 方法论要点

1. **IC 与秩相关 (Spearman)**：IC = 信号与未来收益的相关系数；秩相关对肥尾/异常值稳健，是预测力的标准度量。
2. **未来函数 (lookahead bias)**：信号只能使用 t 时刻及以前的信息，预测对象是 t 之后的收益，二者在时间上不能重叠。代码用 `shift` 在结构上保证这一点。
3. **horizon > 1 时显著性被高估**：相邻的未来收益在时间上重叠 → 自相关 → 朴素 t 值偏大。严谨做法是用不重叠样本或 Newey-West 调整标准误。
4. **动量与反转的本质**：收益序列的正/负自相关，与 AR(1) 模型的 φ 符号直接对应。
5. **样本外验证**：用历史区间确定方法，在未见过的区间验证收益，以防过拟合。
6. **策略失效情形**：交易成本吞噬短周期反转的薄收益、结构随市场状态变化、被广泛交易后衰减。主动识别失效情形是研究的组成部分。

---

## 项目结构

```
signal-research/
├── README.md             # 本文件
├── FINDINGS.md           # 研究结论摘要
├── requirements.txt      # 依赖清单
├── data/
│   └── loader.py         # 数据获取与本地缓存
├── src/
│   ├── signals.py        # 信号构建 + IC 预测力分析
│   ├── backtest.py       # 信号 → 持仓 → 净值曲线 + 交易成本
│   └── metrics.py        # Sharpe / 回撤 / 样本外 / 相关性
├── run_real_backtest.py  # 真实数据上的 IC 与回测
├── run_metrics.py        # 真实数据上的绩效评估
├── plot_equity.py        # 净值曲线图
├── plot_drawdown.py      # 水下回撤图
└── results/              # 图表输出（equity_curve.png / drawdown.png）
```
