# 代码导读

先看 `README.md` 的结论，再看代码。阅读顺序建议：

1. `engine.py` —— 看懂回测是怎么"记账"的，这是地基
2. `strategies.py` —— 两个策略，各 60 行
3. `data.py` —— 数据从哪来、怎么对齐
4. `run.py` / `sweep.py` / `robust.py` / `verify.py` —— 四个实验脚本

---

## engine.py：回测记账

核心就一个类和一个函数。

**`Broker`** —— 模拟券商。字段很少：`cash`（现金）、`pos`（币本位持仓，负数=空）、
`price`（当前 mark 价）。三个关键方法：

- `equity()` = `cash + pos*price`。**浮盈浮亏全部计入**，所以回撤是真实的，
  不是"只算已平仓"那种作弊算法。
- `trade(qty, price, t, maker=)` —— 成交。市价单吃滑点，限价单（maker=True）不打滑；
  手续费按 maker/taker 分开。`qty` 正买负卖，同一个函数搞定开平仓。
- `apply_funding(rate)` —— 永续资金费。多头付给空头，每 8 小时一次。

**`run(df, strategy, broker, funding)`** —— 逐 bar 主循环：

```
for i in range(len(df)):
    broker.price = close[i]
    if strategy.ready(i): strategy.on_bar(...)   # 策略做决定
    在 idx[i] 有结算点时 apply_funding            # 扣资金费
    equity[i] = broker.equity()                  # 记一笔权益
```

有两点值得注意：

1. **资金费是精确查表的**（`fmap.get(idx[i])`），不是 ffill。我第一版写错了，
   ffill 后每小时扣一次，等于放大 8 倍，直接把买入持有的 +260% 算成 -626%。
   这个 bug 很容易犯，改数据对齐逻辑时盯着点。
2. **`metrics()` 里的年化按实际 bar 间隔算**（`bpy`），所以 1h 和 4h 数据都能用，
   Sharpe 不会被时间尺度骗。

策略接口只有四个方法：`name`、`ready(i)`、`on_start(df)`、`on_bar(...)`。
`on_start` 里可以做向量化指标预计算（均线、ATR 都在这算），`on_bar` 里只做决策。

---

## strategies.py：两个策略

### `Grid`（网格）

一句话：在 `[lo, hi]` 等距布 n 档，跌破一档买一份，涨回上一档卖掉那一份。

- `_setup()`：区间取**过去 warmup 根 K 线**的高低点 —— 只用历史，不看未来。
  然后按当前价把下方档位市价建仓（`init_frac` 控制建仓比例）。
- `on_bar()`：先检查是否突破区间（超 `stop_breakout` 就全平 + 停摆），
  再遍历所有档位做买卖。卖出用 `maker=True`（限价单），所以不打滑点。
- 成本基准 `slot_px[k]`：**初始建仓记的是市价 `c`，不是档位价**。
  这是故意的——不能假装自己买在更低的档位。

### `EMACross`（双均线）

- `bias = EMA(fast)/EMA(slow) - 1`，大于 `band` 做多，小于 `-band` 做空。
  `band` 是滞回带，减少震荡里的来回打脸。
- `delay=True`：**这根 bar 收盘算信号，下一根开盘才成交**。所以不存在
  "用收盘价信号又按收盘价成交"的偷价。实测对结果几乎无影响（267.5%→267.2%）。
- ATR 止损：`atr_mult` 为 0 就不止损。XRP 的教训就在这——10 倍暴涨里
  止损价可能根本来不及成交，1 倍杠杆也可能被打穿。

---

## data.py：数据

- `load_klines()` / `load_funding()`：按月下载 zip、解析、缓存成 `data/*.csv.gz`。
  缓存存在就直接读，删掉就会重新下。
- 数据源是 Binance 公开归档，**不是 OKX**——本机连不上 OKX，README 里写了原因。
- 资金费时间戳做了 `floor("h")`：归档里有几毫秒偏移，不对齐到整点就匹配不上 K 线。

---

## 四个实验脚本

| 脚本 | 回答什么问题 |
|---|---|
| `run.py` | 全样本 / 样本内 / 样本外，各策略表现如何 |
| `sweep.py` | 换参数会怎样，**按样本外排序**避免过拟合 |
| `robust.py` | 好结果是尖刺还是高原？换币种还成立吗？ |
| `verify.py` | 换成交价假设，结果会不会崩 |

跑一次大概 30 秒到 2 分钟，主要花在 `robust.py`（6 币种 × 5 参数）。

---

## 改代码时的三个坑

1. **别在 `on_bar` 里用 `df.iloc[i+1]` 之类未来数据**。指标一律在 `on_start`
   里向量化算好，`on_bar` 只读 `self.xxx[i]`。
2. **别用 ffill 对齐低频数据到高频**。资金费踩过坑了，以后加别的低频序列
   （比如日线信号）也一样，用时间戳精确匹配。
3. **改完跑一遍冒烟测试**，对照这两个数字：
   BTC 4h 48/144+2ATR ≈ **+244.7%**，BTC 1h 网格24档 ≈ **-54.6%**。
   对不上说明改坏了。

---

## 想扩展时改哪里

- **接 OKX 实盘**：新写一个 `okx_broker.py`，把 `Broker` 的 `trade()` / `equity()`
  换成真实 API 调用。策略层一行不用动——这是当初把 broker 和 strategy 分开的原因。
- **加风控**：在 `run()` 循环里加一层 `risk.check(broker)`，
  或者在 `Broker.trade()` 入口拦截超限订单。建议后者，所有策略都覆盖到。
- **加新策略**：照着 `EMACross` 实现 `name` / `ready` / `on_start` / `on_bar` 四个方法即可。
