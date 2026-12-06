# plugins/ — 插件层设计说明

> 目标：在不碰「下单正确性」的前提下，把**更快处理 / 更好决策 / 信号监控 / 分析能力**
> 四类能力挂到同一个交易进程上，任何一块都可以单独关掉。

## 为什么插件化

`trader.py` 1400 行 + `m15_live.py` 370 行，每次加一个「过滤 / 统计 / 告警」就要往
`run_once` 里插一段。12-06 那次「watch.py 和 run_once 两套出场逻辑打架、16 分钟
开了又平 4 轮、亏 15%」就是这种堆积的后果。

插件层把**观测**（漏斗、归因、告警）和**执行**（开仓、挂止盈止损）分开：

- 执行路径永远不依赖插件。`m15_live` 里所有插件调用都有 `if fast is not None` /
  `P.get(...)` 的空值分支，关掉插件就走原来的直算代码。
- 插件抛异常由 `Bus.emit` 吞掉并计数，绝不上抛到交易循环。
- 插件只写 `state.json` 里的 `radar / alerts / analysis / think` 命名空间，
  不碰 `pos / trades / halted` 这些交易状态。

## 四个插件

| 插件 | 能力 | 主要钩子 | 落地后发生什么 |
|---|---|---|---|
| `fast` | **更快处理** | `start` + 被 m15_live 直接调用 | 30 币 × 3 周期 K 线并行抓 + 缓存到下一根收线；合约参数缓存 5 分钟；大盘宽度 1 次 tickers 算完；m15 模式跳过老的 4H 全池扫描 |
| `think` | **更好决策** | `need` / `decide` | 震荡市门槛 6/7→7/7；同向仓 ≥4 否决；滚动期望 <0 仓位减半、<-0.2R 暂停；单币 3 笔均 <-0.6R 停 24 小时 |
| `radar` | **信号监控** | `candidate` / `cycle_end` / `status` / `tick` | 每个币被哪道闸挡住、漏斗计数、差 1 票的近失机会及后续 4h/24h 走势、数据停更/裸仓/回撤/手续费告警 |
| `analysis` | **分析能力** | `status` / `trade_closed` | 真实成交的 R 分布、期望 R、t 值、Wilson 胜率下界、盈亏比、手续费占毛利、跳空/滑点、最大回撤、按币/小时/方向/票数/大盘分组、日报 markdown |
| `indicators` | **可配置策略** | 被 `m15_live` 直接调用 | 36 个指标（OKX 指标设置那一套）每个一个投票；`signal_set: "ind"` 时接管开仓信号，指标/权重/门槛全是配置 |

## 两套信号引擎（`CFG["m15"]["signal_set"]`）

| 值 | 引擎 | 说明 |
|---|---|---|
| `"m15"`（默认） | `m15_sig.py` 的 7 因子投票 | 有 2 年 12 币回测证据，扣 9bp 成本 +6.07bp/笔、t=1.92、前后半段同号、6/6 币为正 |
| `"ind"` | `plugins/indicators.py` 的指标投票 | 36 个指标可自由组合权重/门槛；默认那组实测 **-2.4bp/笔**（比 7 因子差），换它要自己回测过 |

换引擎只改一个字段，开仓、止损、雷达、日志、分析全部复用同一套代码。

## 指标插件（plugins/indicators.py）

- `I.build(df)` → 78 列指标（MA/EMA/WMA/VWMA/BOLL/SAR/超级趋势/唐奇安/VWAP/包络线/AVL/
  斜率、MACD/PMO/TSI/ROC/MTM/KST/BBP/SMI/RCI/QQE、RSI/KDJ/SKDJ/StochRSI/CCI/WR/PSY、
  OBV/MFI/PVT/NVI/VR/BRAR/EMV/Mass index、ATR/ADX/DMI）
- `I.VOTES` → 每个指标一个投票函数，返回 -1/0/+1，按趋势/动量/摆动/量能分组带默认权重
- `I.evaluate(F, cfg)` → 和 `m15_sig.evaluate` 同结构的信号 dict
- `I.side_array(F, cfg)` → 回测用的逐 bar 方向数组
- **因果性有测试**：用前 N 根算出的最后一行必须等于全量算出的第 N 行（`plugins_test_ind.py`）

## 事件与钩子

```
start        插件加载完成                参数 cfg/api
cycle_start  一轮扫描开始                参数 now
need         扫信号前定门槛              参数 base/breadth → {"need": 7, "why": "..."}
candidate    每个币的评估（含被过滤的）   参数 inst/ev/frames/ret24
decide       开单前最后裁决              参数 inst/side/score/equity/pos/state/atr_pct → {"veto"/"size_mult"}
opened       开仓成功                    参数 inst/side/detail/score
trade_closed 平仓记录生成                参数 trade
tick         常驻循环心跳                参数 ok/pos/equity/rounds
status       推送 status.json 之前       参数 payload/state/pos/equity → 直接往 payload 加字段
exit         进程退出                    参数 reason
```

合并规则：`need` 取最大值（只会更严）；`decide` 任一插件 veto 即否决，
`size_mult` 相乘；`status` 各插件往同一个 payload 里加自己的块。

## 开关

`trader.py` 的 `CFG["plugins"]`（默认参数在 `plugins/__init__.py: DEFAULT_CFG`）：

```python
"plugins": {
    "enabled": ["fast", "think", "radar", "analysis"],
    "fast":  {"workers": 8, "skip_legacy_scan": True},
    "think": {"max_same_side": 4, "chop_need": 7, "edge_halt_r": -0.20},
    "radar": {"near_miss": True, "followup_bars": [16, 96]},
}
```

- 只留 `enabled: []` → 完全回到改造前的行为（串行取数、无闸门、无雷达）。
- 只关 `fast` → `m15_live` 退回串行取数，`trader.run_once` 走老的 4H 全池扫描。
- `skip_legacy_scan: False` → 保留老的 4H 扫描（只为了对比）。

## 验证

```bash
python3 plugins_test.py       # 50 项离线自测（假 API，不联网不下单）
python3 bench_fast.py         # 串行 vs 并行 加速对比
python3 m15_smoke.py          # 原有的 12 场景执行链路测试（已适配新 evaluate）
python3 trader.py --plugins   # 打印已启用插件和参数
python3 -m plugins.analysis   # 从 state.json 生成战绩报告
```

实测（`bench_fast.py`）：

| 场景 | 串行 | 并行 + 限速 | 加速 |
|---|---|---|---|
| 30 币 × 3 周期 = 90 次请求，单次 400ms（接近真实） | 36.2s | **7.8s** | **4.6×** |
| 15 币 × 3 周期 = 45 次请求，单次 150ms | 6.9s | 3.8s | 1.8× |

低延迟时慢在**限速器**上（12 次/秒），这是有意的：OKX 行情接口约 20 次/秒，
真撞上 429 会让整轮扫描缺币。真实网络延迟越高，并行收益越大。

## 手机端（dsh-go 原生插件）

`local-signal-radar`（面板 `radar-panel` + 输入框上方 `radar` 胶囊）读的就是
`status.json` 里的 `radar / alerts / health / analysis`，字段契约：

| status.json 字段 | 手机端展示 |
|---|---|
| `radar.funnel` | 本轮扫了多少、开没开、被什么挡了几次（top 3） |
| `radar.top[]` | 候选榜：币 / long·short / 票数 x/y / ADX / 卡在哪 |
| `radar.near_miss[]` | 差 1 票的机会 + 缺哪个指标 |
| `radar.followups[]` | 这些近失后来 4h/24h 涨了还是跌了（门槛严不严的实证） |
| `alerts[]` | 停更 / 裸仓 / 回撤 / 当日亏损 / 手续费 / 接口连续报错 |
| `analysis` | 笔数 / 胜率 / 期望 R / 盈亏比 / 手续费占比 / 滑点 / 最大回撤 |
| `health` | 数据年龄、推送年龄、接口错误数、本轮耗时、插件异常 |

约定：`side` 对外一律 `"long"/"short"`（内部计算仍用 ±1）；
`analysis.slippage_bps` 与 `entry_gap_bps` 同义（前者给面板，后者给回测口径）。

## 口径说明（避免自欺）

- **R** = 盈亏 ÷ 开仓时算好的止损金额（`sl_loss`）。1R = 打到止损亏掉的钱。
- **胜率** 用 Wilson 95% 下界看，3 笔里 2 笔赚不等于 67%。
- **手续费占比** = |手续费| ÷ |毛利|，> 60% 说明在为交易所打工。
- 样本 < 5 笔时 `analysis` 只报笔数，不给结论。
