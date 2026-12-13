"""15m 多指标共振信号：**回测和实盘共用这一份代码**。

为什么要共用：以前 4H EMA 那套，回测脚本和实盘脚本各写一遍，
很容易出现「回测算的是 A、实盘跑的是 B」，而你从日志里看不出来。
这里把「指标怎么算、几个指标算同向、止损多宽、杠杆给多少」全部收在一个文件，
回测（m15_final.py）和实盘（m15_live.py）都调它。

红线对照（用户 2026-12-07 定）：
  1. 15 分钟 K 线       → 信号只用已收线的 15m bar，入场在下一根开盘
  2. 多指标同时满足      → 7 个指标投票，默认要求至少 5 个同向（valid ≥ 5）
  3. 杠杆 30~75         → lev 由止损宽度反推，夹在 [30,75]，保证止损 ≈ 保证金 30%
  4. 止盈止损必须做好    → plan() 必然同时给出 SL/TP 距离，缺一个就拒绝开仓
"""
import numpy as np
import pandas as pd

# 部署参数（和 m15_final.py 验证过的那组保持一致）
P = dict(
    # 2026-12-07 06:45 用户要求「更多开单频率」：7/7 → 6/7，量能 1.3 → 1.2。
    # 12 币 2 年回测：6/7 笔数 12224（×2.01）、每笔 +3.31bp；7/7 是 6075 笔 / +1.54bp。
    # 5/7 笔数涨到 15520 但每笔掉回 +1.59bp——多出来的量不赚钱，所以停在这。
    need=6,
    min_valid=6,
    # ADX 拆成两个：投票时要求 >25 才算「趋势明确」，但**入场过滤降到 15**
    # 依据 2026-12-07 ind_backtest：6 币 2 年，adx>25 均值 +0.86bp/笔（t=0.24），
    # adx>15 均值 +5.62bp（t=1.74，前后半段同号，5/6 币为正）。
    # 也就是说 adx>25 这个门槛把好单也筛掉了。
    adx_min=12.0,       # 入场过滤：趋势强度下限
    adx_vote=25.0,      # 投票：ADX 低于这个值时「ADX方向」这一票弃权
    vol_min=1.2,        # 量能下限（相对 20 根均量）
    htf4_align=True,    # 4H 方向必须一致（htf_mode="4h" 时）
    # "4h"     = 只要求 4H 方向一致（旧口径）
    # "either" = 1H 或 4H 有一个方向一致就放行（用户 2026-12-07 要求）
    # 2026-12-09 默认 both：1H 和 4H 必须同时同向（sync15 5/6 回测最佳档）
    htf_mode="both",
    # 2026-12-07 用户反馈「止损太紧被波动扫掉」，12 币 2 年扫描（sweep_sl.py）：
    #   2.5×ATR / 上限 1.2% → 净期望 -0.016R、胜率 28.3%、止损出场 70.7%
    #   3.5×ATR / 上限 2.0% → 净期望 +0.030R（t=1.95，前后两段同号 +0.029/+0.031），
    #                         止损出场降到 62.3%、止盈出场 19.4%；4.0×ATR 反而回落 +0.020R
    # 所以默认放宽到 3.5×ATR、上限 2.0%；杠杆按「止损打掉 = 保证金 30%」反推，
    # 止损放宽 → 杠杆自然降下来（多数落在 30x），单笔权益风险不变。
    sl_mult=3.5,        # 止损 = 3.5 × ATR(14)
    # 2026-12-12 用户定「赚1亏2 + 满足赚1移动分批止盈」：
    #   1 单位 = 权益 0.2%（= 止损 0.4% 的一半），止损 = 2 单位、第一目标 = +1 单位。
    #   到 +1 单位（= 0.5R）先平 50% 并把剩余止损移到保本，余仓交给移动止盈跑，
    #   所以硬止盈设到 2.5R（=5 单位）基本不会先触发，等于「让利润跑」。
    # 实现点在 plugins/trail.py 的 partial（at_r=0.5）+ 杠杆分档移动止盈。
    tp_r=2.5,
    hold_bars=96,       # 持满 24 小时（96 根 15m）无条件平仓
    sl_lo=0.006,        # 止损下限 0.6%（2026-12-08：高杠杆哪怕用 50x，0.6% 以下也容易被插针扫）
    sl_hi=0.020,        # 止损上限 2.0%（全局兜底，分档见 lev_tiers）
    sl_margin_frac=0.30,  # 止损打掉 = 保证金的 30%（← 由它反推杠杆）
    # 2026-12-08 用户：币种杠杆 10~100x 都要能做（雷达里 10 个 7/6 票的候选被「杠杆不足」挡住）。
    # 实际下单杠杆 = 0.30/止损%（止损保底 0.6% → 最高 50x）；100x 的币照样可做，只是不会用满。
    lev_min=10, lev_max=100,
    # 2026-12-12 用户要求「杠杆拉满（必须）」：
    # lev_mode="max" → 每笔直接取该币的最大杠杆，再把止损压到「止损距离×杠杆 ≤ 0.45」
    # 对应的宽度（强平距离约 1/lev，留 2 倍以上安全垫；100x 时止损 ≈0.45%）。
    # 风险口径不变：每笔止损亏损仍是权益 × risk_pct，杠杆只决定占用多少保证金；
    # 代价是杠杆越高止损越窄、越容易被 15m 波动扫掉（回测/影子账本会给出数字）。
    # "sl" = 老口径（由止损宽度反推杠杆），保留一键回退。
    lev_mode="max",
    # 按杠杆分档的止盈止损 + 移动止盈起点（用户 2026-12-08）：
    #   sl_lo/sl_hi = 该档允许的止损价格距离（0.6% 保底，防插针扫）
    #   tp_r        = 止盈 = 止损 × 倍数（高杠杆档给更大倍数，价格距离才不至于太近）
    #   trail_start_roi = 保证金收益率到这条线 → 止损上移到该线；之后每 +10% 再上移一档
    #   例：30x 到 35% 设 35%，涨到 45% 设 45%，回落到 45% 就平仓（只抬不降）
    lev_tiers=[
        {"lo": 10, "hi": 19, "sl_lo": 0.006, "sl_hi": 0.030, "tp_r": 2.5, "trail_start_roi": 0.20},
        {"lo": 20, "hi": 29, "sl_lo": 0.006, "sl_hi": 0.025, "tp_r": 2.5, "trail_start_roi": 0.28},
        {"lo": 30, "hi": 40, "sl_lo": 0.006, "sl_hi": 0.020, "tp_r": 2.5, "trail_start_roi": 0.35},
        {"lo": 41, "hi": 55, "sl_lo": 0.006, "sl_hi": 0.014, "tp_r": 2.5, "trail_start_roi": 0.45},
        {"lo": 56, "hi": 70, "sl_lo": 0.006, "sl_hi": 0.010, "tp_r": 2.5, "trail_start_roi": 0.55},
        {"lo": 71, "hi": 85, "sl_lo": 0.006, "sl_hi": 0.008, "tp_r": 2.5, "trail_start_roi": 0.65},
        {"lo": 86, "hi": 100, "sl_lo": 0.006, "sl_hi": 0.007, "tp_r": 2.5, "trail_start_roi": 0.75},
    ],
    trail_step_roi=0.10,   # 移动止盈步长：保证金 ROI 每 +10% 上移一档
    risk_pct=0.006,     # 每笔最多亏权益的 0.6%
    # 2026-12-13 用户口径改「按开仓金额」：每单保证金 = 权益 × margin_pct（2%）。
    # >0 时代替 risk_pct 决定张数（止损亏损 = 保证金 × 杠杆 × 止损%）；0 = 退回按风险定仓。
    margin_pct=0.0,
    max_gap_min=8.0,    # 信号 bar 收盘超过 8 分钟就不追（半根 bar 的容忍）
    # 同向敞口护栏：笔数不限（用户 2026-12-07），但同一方向名义敞口 ≤ 权益 × 倍数
    max_side_gross_mult=8.0,
    max_open_per_cycle=3,   # 单轮最多开几笔（同一根 bar 批量下单历史会被扫）
    hours=(0, 24),      # 全时段可开（用户 2026-12-07 要求）
    # 小时黑名单：这几个 UTC 整点的历史边际显著为负，用户 2026-12-07 选择「只砍最差的 4 个」
    # 22:00 -31.7bp(t=-2.95)、01:00 -20.7、23:00 -17.1、13:00 -16.0（6 币 2 年，扣 9bp）
    # 想恢复全时段：把 hours_skip 设成 () 即可
    hours_skip=(22, 23, 1, 13),
    max_trades_day=0,   # 0 = 每日不限（用户 2026-12-07 要求）；总上限靠 max_pos=10
    # ===== 2026-12-07 22:56 用户选定「A+C」=====
    # A 部分止盈：浮盈到 1R 先平掉一半，剩余仓位止损移到开仓价（锁利润，别再全吐回去）
    # 回测（12 币 2 年、成本 4.5bp、按 0.42% 权益风险/笔）：
    #   纯 3R：期望 +0.060R、胜率 33%、最长连亏 18 笔、回撤 22%
    #   A 方案：期望 +0.021R、胜率 51%、最长连亏 13 笔、回撤 19%
    # 也就是用 2/3 的期望换一半的止损次数和更短的连亏——用户明确选了「先要体验」。
    # 2026-12-08 起不再市价平一半：改成「全仓移动止盈」，止盈点等于锁定位（见 trail_start_roi）
    # C 同向闸门：治「一天 11 个多单一起被扫」。
    # 2026-12-07 实盘：11 多 1 空，一段下跌里 10 笔全打 1R 止损，一天 -328U。
    # 回测无法模拟「同时持仓的相关性」，所以这条是结构性风控，不改单笔期望。
    max_same_side=3,      # 同方向最多同时持几个仓（0 = 不限）
    side_loss_stop=3,     # 同方向连续止损几笔 → 该方向冷却
    side_cool_hours=2.0,  # 冷却小时数
    # 模拟盘（OKX_DEMO=1）自动放开上面两道「同向」护栏（用户 2026-12-08：
    # 模拟盘先要成交样本，同向集中/连亏都是真钱才需要防的）。换真钱自动恢复。
    demo_relax=True,
    # taker 兜底（2026-12-09 B 档）：maker 追不到时是否允许转市价单补上。
    # 真钱默认关（taker 5bp vs maker 2bp，成本更高）；模拟盘默认开——先把成交率
    # 拉满、拿到足够样本，否则「信号准不准」永远被「没成交」污染。
    taker_fallback=False, taker_fallback_demo=True,
    # maker 追单力度：真钱 3 次 × 4 秒（快、省请求）；模拟盘 6 次 × 6 秒
    # （用户 2026-12-08 决定：模拟盘先把成交率拉上去拿样本，真钱自动回 3×4）。
    maker_chase=3, maker_wait_sec=4,
    maker_chase_demo=6, maker_wait_sec_demo=6,
    # 进攻型 maker：追不到时从第 maker_aggr_after 次起挂到价差内侧一档
    # （买=卖一−1tick，卖=买一+1tick），仍是 post_only。真钱默认关、模拟盘默认开。
    maker_aggr=False, maker_aggr_demo=True, maker_aggr_after=2,
    # 满仓「弱仓让位」：2026-12-09 复盘发现换仓样本几乎全亏（换完不如旧仓），
    # 真钱、模拟盘都默认关；要再验证就显式打开。
    swap_enabled=False, swap_enabled_demo=False, swap_max_per_round=1,
    swap_min_hold_min=15.0, swap_weak_upl_roi=0.10,
    swap_min_score_gap=0.0, swap_cooldown_min=30.0,
    swap_max_per_hour=1, swap_max_per_day=4,
    # 单轮开仓「尝试下单」的时间预算（秒）。6×6 秒一笔要 ~40 秒，
    # 不设预算 10 个候选能把主循环堵 6 分钟；预算用完就把剩余候选放下。
    order_budget_sec=180,
    # ===== 2026-12-09 信号引擎切换 =====
    # "m15"    = 现役 7 票（含 1H 方向票）——回测无显著边际，但留作对照
    # "sync15" = 同周期 6 票：所有票都在 15m 上算，1H/4H 只做「方向放行」闸门，
    #            不再计入票数；RSI 不再投票，只做「不追高/不杀低」门。
    #            依据：v 7 票里 4 票同质（趋势），RSI 是回归口径混在趋势票里，
    #            且 1H 方向参与票数会把入场拖到行情后段（2026-12-09 用户指出）。
    # 2026-12-09 用 12 币 2 年回测选定（out/sync15_lab.log，统一 t 口径）：
    #   现役 7 票 6/6        n=105643  R=+0.040  t_daysum=+0.98  半年折叠 +0.107/+0.009/+0.041/+0.003
    #   sync15 5/6           n= 90893  R=+0.028  t_daysum=+0.75
    #   sync15 5/6 +HTF双向  n= 59139  R=+0.078  t_daysum=+1.65  半年折叠 +0.094/+0.061/+0.135/+0.018
    # 半仓换两倍单笔期望、四段同号 → 默认切 sync15；想回退改回 "m15" 即可（引擎不变，只换投票集）。
    signal_set="sync15",
    sync15_need=5,          # sync15 的票数门槛（6 票制）
    sync15_min_valid=5,     # sync15 至少几票有方向
    sync15_rsi_max=72.0,    # 多单：RSI 高于这里不追（不追高）
    sync15_rsi_min=28.0,    # 空单：RSI 低于这里不追（不杀低）
    # 每币/每组的参数覆盖（空 = 不启用）：{"major": {...}, "alt": {...}, "meme": {...}}
    # 键由 strategies/m15.py 按 universe.classify/is_major 选，覆盖 need/vol_min/adx_min 等。
    profiles={},
    # ===== 2026-12-13 用户要求「开单逻辑只做反转单」=====
    # 逆势抄底/摸顶的判定参数（signal_set="rev" 时生效，不投票、不走日线闸门）。
    # 回测（rev_lab.py，12 币 2 年 15m、同出场、扣 9bp）结果并不好看：
    #   bb 回带回归  n=6641 R=-0.057 t=-2.38（前 -0.069 / 后 -0.044）
    #   wick 影线拒绝 n=1729 R=-0.063 t=-1.87
    #   stretch 乖离回归 n=3575 R=-0.096 t=-2.78
    #   EMA 反转确认  n=3021 R=-0.053 t=-1.79
    #   同期基线 sync15 趋势单 n=40556 R=+0.045 t=+1.56
    # 多头（抄底）明显更差、空头接近 0。仍按用户要求保留开关，先小样本跑起来看实盘。
    rev=dict(kind="bb", stretch=0.02, adx_max=25.0, lo=28.0, hi=72.0),
    # ===== 2026-12-13 晚 用户硬要求：取消分批止盈 + 固定「止盈 1% / 止损 2%」=====
    # 目标：不论杠杆多少，价格止盈永远是 +1%、止损永远是 -2%（保证金 ROI 随杠杆放大：
    # 10x→10%/20%、20x→20%/40%、30x→30%/60%、45x→45%/90%）。
    # lev_safe_frac=0.9：止损打掉最多亏 90% 保证金，避免还没到止损先被强平
    # （所以 2% 止损下杠杆上限 = 0.9/0.02 = 45x；50x/100x 的 2% 止损在强平距离之外）。
    fixed_tp_pct=0.0,
    fixed_sl_pct=0.0,
    lev_safe_frac=0.9,
)

VOTE_NAMES = ["EMA12/48", "MACD", "RSI", "ADX方向", "布林位置", "1H方向", "量能"]

# sync15（同周期 6 票）：RSI 不投票（换成门），1H 方向不投票（换成放行闸门），
# 空出来的两票用 15m 自己的结构：EMA200 斜率。
VOTE_NAMES_SYNC = ["EMA12/48", "MACD", "ADX方向", "布林位置", "EMA200斜率", "量能"]


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(50)


def build(df, htf=None, htf4=None):
    """df 需要 open/high/low/close/volume 五列，索引是时间（UTC）。全部只用已收线数据。

    回测时 htf/htf4 传 None，由 15m 重采样出 1H/4H 方向序列；
    实盘时传「1H / 4H 已收线 K 线算出来的方向」（标量），
    这样两边用的是同一套判断，只是数据来源不同（实盘拿不到 2 年历史）。
    """
    d = df.rename(columns={"open": "o", "high": "h", "low": "l", "close": "c", "volume": "v"})
    c, h, l, v = d["c"], d["h"], d["l"], d["v"]
    f = pd.DataFrame(index=d.index)
    f["o"], f["h"], f["l"], f["c"], f["v"] = d["o"], h, l, c, v
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    f["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    f["atr_pct"] = f["atr"] / c
    f["ema12"], f["ema48"] = ema(c, 12), ema(c, 48)
    # 2026-12-09 同周期信号（sync15）用：15m EMA200 + 斜率，替代「1H 方向票」
    f["ema200"] = ema(c, 200)
    f["slope200"] = f["ema200"].diff(10)
    macd = ema(c, 12) - ema(c, 26)
    f["hist"] = macd - ema(macd, 9)
    f["rsi"] = rsi(c, 14)
    up, dn = h.diff(), -l.diff()
    plus = np.where((up > dn) & (up > 0), up, 0.0)
    minus = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = f["atr"]
    pdi = 100 * pd.Series(plus, index=f.index).ewm(alpha=1 / 14, adjust=False).mean() / a
    mdi = 100 * pd.Series(minus, index=f.index).ewm(alpha=1 / 14, adjust=False).mean() / a
    f["pdi"], f["mdi"] = pdi, mdi
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    f["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean().fillna(0)
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    f["bb_pos"] = (c - (mid - 2 * sd)) / (4 * sd).replace(0, np.nan)
    f["vol_r"] = v / v.rolling(20).mean().replace(0, np.nan)
    f["ret1"] = c.pct_change()
    if htf is None or htf4 is None:
        o1 = d.resample("1h").agg({"o": "first", "h": "max", "l": "min", "c": "last", "v": "sum"}).dropna()
        d1 = np.sign(ema(o1["c"], 20) - ema(o1["c"], 50)).shift(1)
        f["htf"] = d1.reindex(f.index, method="ffill").fillna(0)
        o4 = d.resample("4h").agg({"o": "first", "h": "max", "l": "min", "c": "last", "v": "sum"}).dropna()
        d4 = np.sign(ema(o4["c"], 12) - ema(o4["c"], 48)).shift(1)
        f["htf4"] = d4.reindex(f.index, method="ffill").fillna(0)
    else:
        f["htf"] = float(htf)
        f["htf4"] = float(htf4)
    return f


def dir_from(df_htf, fast, slow):
    """从更高周期的**已收线** K 线算方向（+1/-1）。"""
    c = df_htf["close"]
    return float(np.sign(ema(c, fast).iloc[-1] - ema(c, slow).iloc[-1]))


def vote_matrix(f, vol_min=None, adx_vote=None):
    """7 个指标各自的方向票：+1 / -1 / 0（弃权）。

    vol_min / adx_vote 必须能由调用方传进来：2026-12-07 之前 evaluate() 只拿
    P 里的模块级默认值，导致 cfg["m15"]["vol_min"]（以及 adx_vote）改了实盘也不生效，
    回测和实盘会静默地对不上。现在由 evaluate() 把 cfg 里的值传进来，缺省才回落到 P。
    """
    vm = P["vol_min"] if vol_min is None else float(vol_min)
    av = P.get("adx_vote", 25.0) if adx_vote is None else float(adx_vote)
    M = np.vstack([
        np.sign((f["ema12"] - f["ema48"]).values),
        np.sign((f["hist"].values)),
        np.where(f["rsi"].values > 52, 1.0, np.where(f["rsi"].values < 48, -1.0, 0.0)),
        np.where(f["adx"].values > av,
                 np.sign((f["pdi"] - f["mdi"]).values), 0.0),
        np.sign(f["bb_pos"].values - 0.5),
        f["htf"].values,
        np.where(f["vol_r"].values > vm, np.sign(f["ret1"].values), 0.0),
    ])
    return np.nan_to_num(M, nan=0.0)


def vote_matrix_sync15(f, vol_min=None, adx_vote=None):
    """同周期 6 票（2026-12-09）：全部在 15m 上算，1H/4H 只做闸门、不投票。

    - EMA12/48、MACD、ADX 方向、布林位置：趋势票
    - EMA200 斜率（10 根）：15m 自己的大结构，替代「1H 方向」那一票
    - 量能：有量才追
    RSI 不在这里投票（旧版 RSI 52/48 是均值回归口径，混在趋势票里自相矛盾），
    改由 evaluate() 做「不追高 / 不杀低」的门。
    """
    vm = P["vol_min"] if vol_min is None else float(vol_min)
    av = P.get("adx_vote", 25.0) if adx_vote is None else float(adx_vote)
    M = np.vstack([
        np.sign((f["ema12"] - f["ema48"]).values),
        np.sign((f["hist"].values)),
        np.where(f["adx"].values > av,
                 np.sign((f["pdi"] - f["mdi"]).values), 0.0),
        np.sign(f["bb_pos"].values - 0.5),
        np.sign(f["slope200"].values),
        np.where(f["vol_r"].values > vm, np.sign(f["ret1"].values), 0.0),
    ])
    return np.nan_to_num(M, nan=0.0)


def _votes_of(f, cfg):
    """按 signal_set 选投票集合，返回 (矩阵, 名字, need, min_valid)。"""
    if str(cfg.get("signal_set") or "m15") == "sync15":
        M = vote_matrix_sync15(f, vol_min=cfg.get("vol_min"),
                               adx_vote=cfg.get("adx_vote"))
        return M, VOTE_NAMES_SYNC, int(cfg.get("sync15_need", 4)), \
            int(cfg.get("sync15_min_valid", 4))
    M = vote_matrix(f, vol_min=cfg.get("vol_min"), adx_vote=cfg.get("adx_vote"))
    return M, VOTE_NAMES, int(cfg["need"]), int(cfg["min_valid"])


def rev_side_at(f, cfg, i=-1):
    """第 i 根 bar 的反转方向（+1 抄底 / -1 摸顶 / 0 无形态）。

    形态和 rev_lab.py 里回测的那几种逐条对应，保证回测=线上：
      bb      收盘从布林带外回到带内 + 24h 偏离超阈值
      rsi     RSI 从超卖区回升穿过阈值 + 24h 偏离超阈值
      wick    创 24 根新低但收盘回到 bar 上半部（长下影拒绝）
      stretch 相对 EMA48 乖离 ≥ 阈值 + 当根收阳（乖离回归）
      xcross  EMA12/48 刚金叉（反转确认）+ 24h 偏离超阈值
    """
    rc = cfg.get("rev") or {}
    kind = str(rc.get("kind") or "bb")
    st = float(rc.get("stretch") or 0.02)
    c = f["c"].values
    h = f["h"].values
    l = f["l"].values
    e12 = f["ema12"].values
    e48 = f["ema48"].values
    rsi = f["rsi"].values
    bb, ap = f["bb_pos"].values, f["atr_pct"].values
    n = len(c)
    if i < 0:
        i = n + i
    if i < 96:
        return 0, "数据不足"
    if not np.isfinite(ap[i]) or ap[i] <= 0:
        return 0, "ATR异常"
    ret96 = c[i] / c[i - 96] - 1.0

    def _long():
        if kind == "bb":
            return bb[i - 1] < 0 and bb[i] > 0 and ret96 < -st
        if kind == "rsi":
            lo = float(rc.get("lo") or 28.0)
            return rsi[i - 1] < lo and rsi[i] >= lo and ret96 < -st
        if kind == "wick":
            rng = h[i] - l[i]
            pos = (c[i] - l[i]) / rng if rng > 0 else 0.5
            return (l[i] <= l[i - 24:i].min() and pos > 0.6
                    and ret96 < -st and c[i] < c[i - 1])
        if kind == "stretch":
            return c[i] / e48[i] - 1.0 <= -st and c[i] > c[i - 1]
        if kind == "xcross":
            return e12[i] > e48[i] and e12[i - 1] <= e48[i - 1] and ret96 < -st
        return False

    def _short():
        if kind == "bb":
            return bb[i - 1] > 1 and bb[i] < 1 and ret96 > st
        if kind == "rsi":
            hi = float(rc.get("hi") or 72.0)
            return rsi[i - 1] > hi and rsi[i] <= hi and ret96 > st
        if kind == "wick":
            rng = h[i] - l[i]
            pos = (c[i] - l[i]) / rng if rng > 0 else 0.5
            return (h[i] >= h[i - 24:i].max() and pos < 0.4
                    and ret96 > st and c[i] > c[i - 1])
        if kind == "stretch":
            return c[i] / e48[i] - 1.0 >= st and c[i] < c[i - 1]
        if kind == "xcross":
            return e12[i] < e48[i] and e12[i - 1] >= e48[i - 1] and ret96 > st
        return False

    if _long():
        return 1, ""
    if _short():
        return -1, ""
    return 0, "无反转形态"


def _eval_rev(f, cfg, ev):
    """反转单完整判定：形态 → ADX（无强趋势）→ 时段 → ATR。"""
    rc = cfg.get("rev") or {}
    side, why = rev_side_at(f, cfg)
    i, adx = -1, float(f["adx"].iloc[-1])
    ev.update({"adx": adx, "vol_r": float(f["vol_r"].iloc[-1]),
               "atr": float(f["atr"].iloc[-1]), "atr_pct": float(f["atr_pct"].iloc[-1]),
               "bar_ts": int(f.index[-1].timestamp()),
               "bar_close_utc": f.index[-1].strftime("%Y-%m-%d %H:%M"),
               "price": float(f["c"].iloc[-1]), "rsi": float(f["rsi"].iloc[-1]),
               "need": 1})
    if side == 0:
        ev["blocked"] = why
        return ev
    ev.update({"side": side, "score": float(side), "valid": 1,
               "detail": {"反转": int(side)},
               "rev_kind": str(rc.get("kind") or "bb")})
    adx_max = float(rc.get("adx_max") or 25.0)
    if adx >= adx_max:
        ev["blocked"] = "ADX强趋势"
        return ev
    # 反转单不做时段过滤（rev_lab 回测口径里就没有时段门，否则线上和回测不一致）
    atr_pct = ev["atr_pct"]
    if not np.isfinite(atr_pct) or atr_pct <= 0:
        ev["blocked"] = "ATR异常"
        return ev
    if atr_pct > 0.03:
        ev["blocked"] = "波动过大"
        return ev
    ev["ok"] = True
    return ev


def evaluate(f, cfg=None):
    """对最后一根已收线 bar 做完整判定，**并且把「被哪一道闸挡住」也说出来**。

    为什么不再直接返回 None：信号是黑的，只看得到「候选 0 个」。
    雷达插件要统计「30 个币各自卡在哪」，所以这里把 failed gate 的名字带出来。
    返回 dict（永远不返回 None），字段：
      ok / blocked / side / score / valid / need / detail / adx / atr / atr_pct / ...
    blocked 取值：数据不足 / 票数不足 / ADX<25 / 4H方向不符 / 时段外 / ATR异常 / 波动过大
    """
    cfg = {**P, **(cfg or {})}
    need = int(cfg["need"])
    ev = {"ok": False, "blocked": "", "side": 0, "score": 0.0, "valid": 0,
          "need": need, "detail": {}, "adx": None, "vol_r": None,
          "atr": None, "atr_pct": None, "bar_ts": None, "price": None,
          "bar_close_utc": "", "signal_set": str(cfg.get("signal_set") or "m15")}
    if f is None or len(f) < 250:
        ev["blocked"] = "数据不足"
        return ev
    if str(cfg.get("signal_set") or "m15") == "rev":
        return _eval_rev(f, cfg, ev)
    M, names, need, minv = _votes_of(f, cfg)
    i = -1
    score = float(M[:, i].sum())
    valid = int((M[:, i] != 0).sum())
    side = 0
    if score >= need and valid >= minv:
        side = 1
    elif score <= -need and valid >= minv:
        side = -1
    ev.update({"score": score, "valid": valid, "side": side, "need": need,
               "detail": {names[k]: int(M[k, i]) for k in range(len(names))},
               "adx": float(f["adx"].iloc[i]), "vol_r": float(f["vol_r"].iloc[i]),
               "atr": float(f["atr"].iloc[i]), "atr_pct": float(f["atr_pct"].iloc[i]),
               "bar_ts": int(f.index[i].timestamp()),
               "bar_close_utc": f.index[i].strftime("%Y-%m-%d %H:%M"),
               "price": float(f["c"].iloc[i]),
               "rsi": float(f["rsi"].iloc[i])})
    if side == 0:
        ev["blocked"] = "票数不足"
        return ev
    # sync15：RSI 不投票，但当「不追高 / 不杀低」的门（旧版 RSI 52/48 是回归口径，
    # 混在趋势票里自相矛盾——2026-12-09 复盘）。
    if ev["signal_set"] == "sync15":
        rsi_last = float(f["rsi"].iloc[i])
        ev["rsi"] = rsi_last
        if side > 0 and rsi_last > float(cfg.get("sync15_rsi_max") or 100.0):
            ev["blocked"] = "RSI追高"
            return ev
        if side < 0 and rsi_last < float(cfg.get("sync15_rsi_min") or 0.0):
            ev["blocked"] = "RSI杀低"
            return ev
        # RSI 位置过滤（2026-12-13 联合回测）：多单要动量（RSI≥55）、
        # 空单只在还没进超卖区时追（RSI≤45）。
        lo_min = float(cfg.get("rsi_long_min") or 0.0)
        sh_max = float(cfg.get("rsi_short_max") or 100.0)
        if side > 0 and rsi_last < lo_min:
            ev["blocked"] = "RSI偏弱"
            return ev
        if side < 0 and rsi_last > sh_max:
            ev["blocked"] = "RSI偏强"
            return ev
    # 闸门顺序 = 历史回测验证过的顺序，改顺序不影响结果，只影响「归因归到哪一条」
    if ev["adx"] <= cfg["adx_min"]:
        ev["blocked"] = "ADX<25"
        return ev
    if cfg.get("htf_mode") in ("either", "both"):
        h1, h4 = float(f["htf"].iloc[i]), float(f["htf4"].iloc[i])
        if cfg["htf_mode"] == "both":
            # 2026-12-09 回测：sync15 5/6 + 1H&4H 同时同向，R 从 +0.028 → +0.078，
            # 且 4 个半年折叠全为正（out/sync15_lab.log）。
            if (side > 0 and not (h1 > 0 and h4 > 0)) or \
               (side < 0 and not (h1 < 0 and h4 < 0)):
                ev["blocked"] = "1H/4H不同向"
                return ev
        elif side > 0 and not (h1 > 0 or h4 > 0):
            ev["blocked"] = "1H/4H都不符"
            return ev
        elif side < 0 and not (h1 < 0 or h4 < 0):
            ev["blocked"] = "1H/4H都不符"
            return ev
    elif cfg["htf4_align"]:
        h4 = float(f["htf4"].iloc[i])
        if (side > 0 and h4 <= 0) or (side < 0 and h4 >= 0):
            ev["blocked"] = "4H方向不符"
            return ev
    hr = f.index[i].hour
    if cfg.get("hours_skip") and hr in cfg["hours_skip"]:
        ev["blocked"] = "跳过时段"
        return ev
    if cfg.get("hours"):
        if not (cfg["hours"][0] <= hr < cfg["hours"][1]):
            ev["blocked"] = "时段外"
            return ev
    atr, atr_pct = ev["atr"], ev["atr_pct"]
    if not np.isfinite(atr) or atr <= 0 or not np.isfinite(atr_pct) or atr_pct <= 0:
        ev["blocked"] = "ATR异常"
        return ev
    if atr_pct > 0.03:      # 太妖的币，0.4~1.2% 的止损等于送
        ev["blocked"] = "波动过大"
        return ev
    ev["ok"] = True
    return ev


def last_signal(f, cfg=None):
    """对最后一根**已收线**的 bar 做判断。返回 dict 或 None。

    返回的 detail 里带每个指标的票，日志/状态里能看出「到底几个指标同意」。
    需要「为什么没成立」时用 evaluate()。
    """
    ev = evaluate(f, cfg)
    if not ev.get("ok"):
        return None
    return {k: ev[k] for k in ("side", "score", "valid", "atr", "atr_pct", "bar_ts",
                               "bar_close_utc", "price", "detail", "adx", "vol_r")}


def _lev_of(cfg, sl_pct):
    """由止损距离反推杠杆：止损打掉 = 保证金 × sl_margin_frac。"""
    if sl_pct <= 0:
        return int(cfg["lev_min"])
    lev = int(round(cfg["sl_margin_frac"] / sl_pct / 5.0) * 5)
    return max(int(cfg["lev_min"]), min(int(cfg["lev_max"]), lev))


def _tier_of(cfg, lev):
    for t in (cfg.get("lev_tiers") or []):
        if int(t.get("lo", 0)) <= lev <= int(t.get("hi", 10 ** 6)):
            return t
    return {}


def sl_tp_of(atr_pct, cfg=None):
    """按杠杆分档算止损/止盈/杠杆。返回 (sl_pct, tp_pct, lev, tier)。"""
    cfg = {**P, **(cfg or {})}
    fsl, ftp = float(cfg.get("fixed_sl_pct") or 0), float(cfg.get("fixed_tp_pct") or 0)
    if fsl > 0 and ftp > 0:
        # 用户红线：不同币种自动用该币最高杠杆，止盈/止损按杠杆倍数对应
        # （10x→10%/20%、20x→20%/40%、…、100x→100%/200%，等价于价格 +1%/-2%）。
        lev = max(int(cfg["lev_min"]), int(cfg["lev_max"]))
        return fsl, ftp, lev, {}
    tiers = cfg.get("lev_tiers") or []
    sl0 = min(max(cfg["sl_mult"] * atr_pct, cfg["sl_lo"]), cfg["sl_hi"])
    lev = _lev_of(cfg, sl0)
    tier = {}
    sl = sl0
    tp = cfg["tp_r"] * sl
    for _ in range(3):
        t = _tier_of(cfg, lev) if tiers else {}
        sl_hi = float(t.get("sl_hi", cfg["sl_hi"]))
        sl_lo = float(t.get("sl_lo", cfg["sl_lo"]))
        sl = min(max(cfg["sl_mult"] * atr_pct, sl_lo), sl_hi)
        tp = float(t.get("tp_r", cfg["tp_r"])) * sl
        new_lev = _lev_of(cfg, sl)
        if t:
            new_lev = max(int(t["lo"]), min(int(t["hi"]), new_lev))
        tier = t
        if new_lev == lev:
            break
        lev = new_lev
    return sl, tp, lev, tier


def plan(side, price, atr_pct, equity, meta, cfg=None):
    """算张数/杠杆/止盈止损。任何一项算不出来就返回 (None, 原因)，绝不下裸单。"""
    cfg = {**P, **(cfg or {})}
    if side == 0 or price <= 0 or equity <= 0:
        return None, "参数异常"
    sl_pct, tp_pct, lev, tier = sl_tp_of(atr_pct, cfg)
    # 币种自身杠杆上限：低于 30 就没法满足「杠杆 30~75」，直接放弃这笔
    max_lev = int(meta.get("maxLev") or 100)
    if max_lev < cfg["lev_min"]:
        return None, f"该币杠杆上限 {max_lev}x < {cfg['lev_min']}x（不符合红线3）"
    fixed = float(cfg.get("fixed_sl_pct") or 0) > 0 and float(cfg.get("fixed_tp_pct") or 0) > 0
    if fixed:
        # 固定止盈 1% / 止损 2%：杠杆只决定保证金占用，不再用 ATR 算止损宽度
        sl_pct, tp_pct = float(cfg["fixed_sl_pct"]), float(cfg["fixed_tp_pct"])
        # 直接顶到该币最高杠杆（不超过 lev_max=100），不做强平距离折减（用户红线）
        lev = int(min(max_lev, int(cfg["lev_max"])))
        lev = max(int(cfg["lev_min"]), lev)
        tier = {}
    elif str(cfg.get("lev_mode") or "sl") == "max":
        # 杠杆拉满：先定杠杆，再把止损压进「强平距离的 45%」以内
        lev = int(min(max_lev, int(cfg["lev_max"])))
        cap = 0.45 / lev                     # 止损距离上限（价格百分比）
        sl_pct = min(sl_pct, cap)
        if sl_pct <= 0.0005:
            return None, f"止损太窄（{sl_pct*100:.3f}%）"
        _t = _tier_of(cfg, lev) or {}
        tier = _t or tier
        tp_pct = float(_t.get("tp_r", cfg["tp_r"])) * sl_pct
    else:
        lev = min(lev, max_lev)
        # 强平距离必须远大于止损（保守要 2 倍以上）
        if sl_pct * lev > 0.45:
            lev = max(cfg["lev_min"], int(0.45 / sl_pct / 5.0) * 5)
    mp = float(cfg.get("margin_pct") or 0.0)
    if mp > 0:
        # 用户 2026-12-13：每单开仓金额（保证金）= 总权益 × 2%，张数 = 保证金 × 杠杆 / 价格
        risk = equity * mp * lev * sl_pct
        target = equity * mp * lev
    else:
        risk = equity * cfg["risk_pct"]
        target = risk / sl_pct
    ctval, lotsz, minsz = meta["ctVal"], meta["lotSz"], meta["minSz"]
    need = minsz * ctval * price
    if need > target * 1.0:
        # 最小合约就超过目标仓位：如果按最小合约开，止损亏损仍 ≤ 2×risk 就接受
        if need * sl_pct <= risk * 2.0:
            target = need
        else:
            return None, f"最小下单 {need:.2f}U 会超风险({need*sl_pct:.3f}U>{risk*2:.3f}U)"
    q = T_rnd_down(target / (price * ctval), lotsz)
    if q < minsz:
        q = minsz
    notional = q * ctval * price
    if q <= 0 or notional <= 0:
        return None, "张数为 0"
    return {"sig": int(side), "sz": q, "lev": lev, "notional": notional,
            "margin": notional / lev, "sl_pct": sl_pct, "tp_pct": tp_pct,
            "sl_dist": price * sl_pct, "tp_dist": price * tp_pct,
            "sl_roi": sl_pct * lev, "tp_roi": tp_pct * lev,
            "sl_loss": notional * sl_pct, "kind": "m15", "price": price,
            "lev_tier": {k: tier[k] for k in ("lo", "hi", "sl_hi", "tp_r") if k in tier}}, ""


def T_rnd_down(x, step):
    if step <= 0:
        return x
    return int(x / step) * step if step >= 1 else round(int(x / step) * step, 8)
