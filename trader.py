"""多币种执行器 v2 —— 按硬性要求实现：

  1. 每次开单重新计算余额，仓位 = 当前权益 × 5%（全仓 cross）
  2. 每单必须挂止盈 + 止损（attachAlgoOrds，交易所侧执行）
  3. 出场条件：到达止盈，或信号反转（bot 每次运行检查）
  4. 多种信号模式：trend / breakout / meanrev
  5. 最多 10 个仓位
  6. 杠杆按波动率+信号强度动态算，夹在 3-100 倍

杠杆公式：lev = (0.40 / (2ATR/price)) × 信号强度加成，再 clamp(3, lev_max)
  含义：止损打满时亏掉保证金的约 40%，永远先止损、后爆仓。
  50 倍是上限（原 100 倍，按要求减半）。

止盈止损按「保证金收益率」定（v3）：
  止损亏掉保证金的 60%–120%（按 ATR 在这区间里取，波动越大给越宽）
  止盈赚 75%–150%（= 止损 × 1.25），50 倍下对应价格 1.2%–3.0%
"""
import argparse
import json
import os
import re
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import factors
import plugins as P
import universe as U
from okx import Okx, OkxError
import shadow as SH

BAR = "4H"

BAR_SEC = 4 * 3600
STOP_FILE = "STOP_TRADING"
STATE_FILE = "state.json"


def _env_int(name, default):
    try:
        return int(os.getenv(name) or default)
    except (TypeError, ValueError):
        return int(default)


CFG = {
    # ===== 策略插件（strategies/ 注册表）=====
    "strategy": "m15",          # 主动略：m15 = 15m 多指标共振；ema = 4H EMA48/144
    "shadow": ["ema"],          # 影子策略：只记账、不下单，用来和主动略同屏对比
    # 信号出场影子（2026-12-11 用户要求）：同 xsm 入场，出场按实时排名信号；
    # 回测里它比现状差（+19.2→+9.3bp/日），先纸面跑两周看实时是否同号。XSM_SIG_SHADOW=0 关。
    "shadow_sig": (os.getenv("XSM_SIG_SHADOW") or "1").strip().lower() not in ("0", "false", "no"),
    # 2026-12-12 用户要求：影子账本 100u（跟现役 15m 信号模拟开/平，只记账）。
    # 关掉：GitHub 仓库变量 SHADOW100=0（watch.yml 透传）。
    "shadow100": (os.getenv("SHADOW100") or "1").strip().lower() not in ("0", "false", "no", "off"),
    # 2026-12-07 用户要求：雷达 5 分钟扫一次**全部** USDT 永续（只剔除股票代币），
    # 不再只取成交额前 100 个。K 线有「缓存到下一根收线」，大部分周期是缓存命中。
    "scan_all": True,
    # 2026-12-12 用户要求「只做主流币（知名）和知名山寨币」：
    # 只交易 universe.WELL_KNOWN 里的 65 个知名品种，新币/土狗/股票代币一律不进池。
    # 一键关掉：GitHub 仓库变量 OKX_WELL_KNOWN=0（watch.yml 透传）。
    "well_known_only": (os.getenv("OKX_WELL_KNOWN") or "1").strip().lower()
                       not in ("0", "false", "no", "off"),
    "top_n": 50,
    # 扫描/交易池上限（用户 2026-12-12：知名币 + meme，最多 50 个）
    "pool_cap": 50,
    "n_major": 8,           # 主流几个
    "n_alt": 92,            # 山寨几个（合计 100 个，只剔除股票代币；用户 2026-12-07 要求扫前 100）
    "max_daily_loss": 0.20,      # 当日亏 20% 停止开新单（用户 2026-12-07 要求，原 10%）
    "require_1h_confirm": True,  # 1H 动量必须和 4H 方向一致才开仓
    "fast_bar": "15m",           # 择时用的短周期
    "max_atr_pct": 0.08,         # 4H ATR 超过 8% 不开（止损必被扫）
    # 主流：重趋势和相对强弱；山寨：重动量和量能
    "w_major": {"trend": 0.28, "momentum": 0.12, "structure": 0.18,
                "volume": 0.05, "rs": 0.20, "strend": 0.12, "smomo": 0.05},
    "w_alt": {"trend": 0.15, "momentum": 0.20, "structure": 0.10,
              "volume": 0.13, "rs": 0.15, "strend": 0.17, "smomo": 0.10},
    "max_pos": 10,          # 最多同时持仓（用户 2026-12-07 要求，原 6）
    # 主动略：m15 = 老的 15m 多指标共振（实盘已证负期望）；xsm = 横截面动量（候选）
    # 切换方式：GitHub 仓库变量 OKX_STRATEGY=xsm（watch.yml 已透传），不用改代码。
    "strategy": os.getenv("OKX_STRATEGY") or "m15",
    # ===== xsm 空仓整点补位（2026-12-09 用户要求）=====
    # 日频调仓之外，整点 bar 还有空名额就补 1 多 1 空。回测（refill_test.py，12 币 2 年）：
    #   补位到 10 仓 +19.2bp/日 t=+2.26 前后 +18/+20bp 回撤 -30%
    #   2026-12-10：补位检查从整点（60 分钟）改成每根 15m K 收线（15 分钟），
    #   空窗从最多 60 分钟压到 15 分钟；<15 分钟没有意义（信号只在 K 收线后变）。
    #   日频只开 2 仓 +37.4bp/日 t=+1.95（单仓期望更高，但 8 个名额闲置）
    #   同 10 仓日频  +3.8bp/日 t=+0.45（同时点建仓，远不如错开整点）
    "xsm": {
        "refill": (os.getenv("XSM_REFILL") or "1").lower()
                  not in ("0", "false", "no", "off"),
        "refill_min": _env_int("XSM_REFILL_MIN", 15),
    },
    # 池子门槛：合约最大杠杆低于这个值的品种不进池。0 = 不过滤（默认）。
    # 2026-12-07 09:40 实测：OKX 现在有 406 个币的最大杠杆 <30x（多数山寨只给 20x），
    # 一过滤池子从 497 掉到 74，雷达「扫全部永续」就名存实亡了。
    # 所以默认不过滤池子，改在**候选排序前**把 <30x 的踢掉（m15_live 的 low_lev 预筛），
    # 这样开单只落在能做 30~75x 的币上，雷达的全局视野也还在。
    "pool_min_max_lev": 0.0,
    # ===== 币种准入（2026-12-09）=====
    # 「什么币满足信号都可以开」是亏损复盘的明确问题：
    #   * 薄盘币市价止损的滑点会吃穿计划止损（2026-12-08 NAVER 滑出 1.6%）；
    #   * 新上市币前 30 天没有足够历史，指标都在拟合上市初期的噪音。
    # 0 = 不过滤；顺手把长期负期望的币写进 coin_block 即可剔除。
    "min_quote_vol_24h": 3_000_000.0,   # 24h 成交额下限（USDT）
    "min_list_days": 30.0,              # 上市天数下限
    "coin_block": (),                   # 币种黑名单：("BTCUSDT", "BTC") 之类
    "reentry_cool_min": 120, # 同一个币平仓后 120 分钟内不再进（手续费吃人）
    "min_hold_min": 60,     # 信号反转也要先持有 60 分钟，否则手续费吃光
    "margin_pct": 0.05,     # 每单保证金 = 权益 × 5%（用户硬上限，实际常更低）
    "lev_stop_frac": 0.40,  # 止损打满 = 保证金的 40%
    "lev_min": 30,
    "lev_max": 50,          # 30–50 动态：波动越低、信号越强给越高
    "lev_boost": 0.30,      # 信号越强，杠杆最多加 30%
    "lev_mode": "max",      # atr=按波动率反推 | max=尽量用满（取币种上限）
    # 止盈止损 = 保证金收益率（不是价格涨跌幅）
    "sl_roi_min": 0.60,     # 止损下限：亏掉 60% 保证金
    "sl_roi_max": 0.80,     # 止损上限：亏掉 80% 保证金（降风险，原 120%）
    "tp_roi_min": 0.20,     # 止盈下限：赚 20%（反转单快进快出）
    "tp_roi_max": 1.20,     # 止盈上限：赚 120%
    # 老路径（补挂止盈 / reset_tpsl / plan_trade 的 max 分支）用的默认赔率：
    # 止盈 = 止损 × 1.25。2026-12-07 改成 lev_tiers 后这个 key 漏在 CFG 外面，
    # 结果「裸仓巡检」每次抛 KeyError('tp_sl_ratio')，补挂止盈止损整整失效了几小时。
    "tp_sl_ratio": 1.25,
    "min_hits": 3,          # 多信号组合：至少几个条件同时成立
    "liq_guard": 0.95,      # 止损价不得超过强平距离的 95%
    # 实测 24 小时 100 笔成交里 maker 只占 4%：post_only 挂在买一卖一，
    # 10 秒不成交就转市价，等于白等 10 秒还照付 taker 费。
    # 开了这条就「要么挂成 maker，要么放弃这一笔」，不追价。
    "maker_only": True,
    # ===== 开仓信号来源 =====
    # "multi" = 老的 7 因子条件数；"ema_trend" = 4H EMA48/144 交叉（edge_check 之后
    # 唯一在组合口径下样本内外同号的候选，见 NOTES 2026-12-07 02:45）
    "entry_mode": "m15",
    "ema_lev": 5,               # 固定低杠杆：每仓名义 = 权益/6，5 倍下保证金约 3.3%
    "ema_notional_pct": 1.0 / 6,
    "ema_sl_pct": 0.08,         # 价格止损 8%（≈ 40% 保证金）
    "ema_tp_pct": 0.12,         # 价格止盈 12%（≈ 60% 保证金）
    "ema_hold_h": 24,           # 持满 24 小时无条件平仓（和回测一致）
    # ===== 15m 多指标共振（用户 2026-12-07 四条红线：15m / 多指标 / 30-75x / 必有止盈止损）=====
    # 参数含义和回测见 m15_sig.py、m15_final.py、m15_opt.py（12 币 × 2 年）
    "m15": {
        # 2026-12-07 06:45 用户要求「更多开单频率」：7/7 → 6/7，量能门槛 1.3 → 1.2。
        # 依据（12 币 2 年、maker+maker 成本 4.5bp，m15_final 同口径）：
        #   7/7        6075 笔  每笔 +1.54bp  前半 +5.31 / 后半 -2.23
        #   6/7       12224 笔  每笔 +3.31bp  前半 +5.99 / 后半 +0.54   ← 笔数×2.01，期望还更高
        #   5/7       15520 笔  每笔 +1.59bp  后半 -0.11（多出来的量不赚钱）
        #   6/7+1.2   12401 笔  每笔 +3.44bp  前半 +5.68 / 后半 +1.12   ← 现在用的
        # 注意：实盘成本比回测高（72% 的出场是止损 taker 5bp，往返约 6.2bp），
        # 所以 6/7 的真实期望 ≈ +1.6bp。先提频率，下一轮专门降成本。
        "need": 6,
        "min_valid": 6,
        # 方向过滤：1H 或 4H 有一个一致就放行（旧口径是必须 4H 一致）
        # 2026-12-09：htf_mode 改成 "both"（1H 和 4H 必须同时同向）——sync15 5/6
        # 回测里这一档 R=+0.078 / t=+1.65，比 either 好一倍，4 个半年折叠全正。
        "htf_mode": "both",
        # 信号引擎："m15" = 旧 7 票；"sync15" = 同周期 6 票 + HTF 双闸门；
        # "rev" = 只做反转单（2026-12-13 用户要求，实验性）。
        # 2026-12-13 傍晚用户：「信号不优秀，正常应该开单又多、正确率也高」+「查优秀策略」。
        # 复测结论（rev_lab.py / rev_sweep.py / bt_lit.py，12 币 2 年 15m，同口径扣 9bp）：
        #   * 反转单 48 组参数全负：最好 stretch@2%+quick4h R=-0.033（胜率 62.5%、3.6 万笔）
        #   * 文献高胜率策略搬到本数据也全负：Connors RSI2 胜率 57.8% → R=-0.047；
        #     Double7 胜率 58.6% → R=-0.041；RSI19+布林恐慌 RSI 19 n=2712 R=-0.115
        #     （高胜率靠「赚小亏大」，扣掉手续费就是负期望，和公开研究结论一致）
        #   * 唯一稳定正期望仍是趋势共振。提频用降门槛，而不是换形态：
        #       sync15 need5 + RSI位置  n=24519 R=+0.1385 t=2.36 四折+0.191/+0.061/+0.191/+0.111
        #       sync15 need4 + RSI位置  n=43535 R=+0.1269 t=2.33 四折+0.149/+0.021/+0.221/+0.116
        #     （sig_combo_lab.csv，12/12 币正，验证段 +0.169 > 训练段 +0.085）
        # 所以恢复 sync15，门槛 5→4：笔数 ×1.77，单笔期望只从 +0.139 掉到 +0.127。
        # 2026-12-13 深夜 用户定「两个全部实盘」：signal_set="combo"
        #   = 趋势共振（sync15，含日线闸门）优先，趋势不成立时再用反转单（rev，逆大周期）。
        #   两种单走同一套固定止盈 +1% / 止损 -2%、同样 2% 保证金下注，只按形态区分。
        "signal_set": "combo",
        "rev": {"kind": "bb", "stretch": 0.02, "adx_max": 25.0},
        "sync15_need": 4, "sync15_min_valid": 4,
        # ADX 拆开：投票仍要求 >25 才算「趋势明确」，但入场过滤降到 12。
        # 依据 ind_backtest（6 币 2 年、扣 9bp 成本）：adx>25 均值 +0.86bp/笔 t=0.24，
        # adx>12 均值 +6.07bp/笔 t=1.92，前后半段同号、6/6 币为正——是高原不是孤点。
        "adx_min": 12.0,
        "adx_vote": 25.0,
        "vol_min": 1.2,
        "htf4_align": True,
        # RSI 位置过滤（2026-12-13 联合回测，sigm_combo_lab，12 币 2 年）：
        # 多单 RSI≥55、空单 RSI≤45；同一 6 票 need5 下，
        # 训练段 +0.126R → 验证段 +0.151R（基线 0.123→0.140），笔数 25813→24519。
        "rsi_long_min": 55.0,
        "rsi_short_max": 45.0,
        # 2026-12-12（用户「胜率低是信号/入场问题」复盘后加）：
        #  1) 日线方向闸门在 strategies/m15.py 的 _d1_of + _evaluate（不在本配置里）；
        #  2) 时段过滤见下方 hours_skip（逐小时统计后从 4 个扩到 10 个）。
        # 2026-12-07 放宽止损（12 币 2 年扫描：2.5×ATR/1.2% 上限 → -0.016R、止损率 95%；
        # 3.5×ATR/2.0% 上限 → +0.030R t=1.95、前后两段都正、止损率 81%）
        # 2026-12-13 晚 用户硬要求：取消分批止盈 + 固定「止盈 1% / 止损 2%」。
        # 价格口径固定：+1% 止盈、-2% 止损；保证金 ROI = 价格% × 杠杆：
        #   10x → +10%/-20%；20x → +20%/-40%；30x → +30%/-60%；45x → +45%/-90%。
        # 杠杆上限受「止损打掉 ≤90% 保证金」约束：0.9/0.02 = 45x。
        # 50x/100x 的 2% 止损已在强平距离之外（会先爆仓，-100% 保证金），所以封顶 45x。
        "fixed_tp_pct": 0.01, "fixed_sl_pct": 0.02, "lev_safe_frac": 0.9,
        "sl_mult": 3.5,         # 止损 = 3.5 × ATR(14)（fixed_sl_pct>0 时不生效）
        # 2026-12-12 用户定「赚1亏2 + 满足赚1移动分批止盈」：
        # 止损=2 单位、第一目标=+1 单位（0.5R 平一半+保本），余仓移动止盈，
        # 硬止盈 2.5R 只是兜底（实际很少先触发）。
        "tp_r": 2.5,
        "hold_bars": 96,        # 持满 24 小时时间止损
        "sl_lo": 0.006, "sl_hi": 0.020,   # 止损保底 0.6%（2026-12-08：0.6% 以下易被插针扫）
        # 按杠杆分档的止盈止损 + 移动止盈起点（用户 2026-12-08）
        #   sl_lo/sl_hi：该档止损价格距离；tp_r：止盈=止损×倍数；
        #   trail_start_roi：保证金收益率到这条线 → 止损上移；之后每 +10% 再上移一档
        #   例：30x 到 35% 设 35%，涨到 45% 设 45%，回落到 45% 平仓（只抬不降）
        "lev_tiers": [
            {"lo": 10, "hi": 19, "sl_lo": 0.006, "sl_hi": 0.030, "tp_r": 2.5, "trail_start_roi": 0.0},
            {"lo": 20, "hi": 29, "sl_lo": 0.006, "sl_hi": 0.025, "tp_r": 2.5, "trail_start_roi": 0.0},
            {"lo": 30, "hi": 40, "sl_lo": 0.006, "sl_hi": 0.020, "tp_r": 2.5, "trail_start_roi": 0.0},
            {"lo": 41, "hi": 55, "sl_lo": 0.006, "sl_hi": 0.014, "tp_r": 2.5, "trail_start_roi": 0.0},
            {"lo": 56, "hi": 70, "sl_lo": 0.006, "sl_hi": 0.010, "tp_r": 2.5, "trail_start_roi": 0.0},
            {"lo": 71, "hi": 85, "sl_lo": 0.006, "sl_hi": 0.008, "tp_r": 2.5, "trail_start_roi": 0.0},
            {"lo": 86, "hi": 100, "sl_lo": 0.006, "sl_hi": 0.007, "tp_r": 2.5, "trail_start_roi": 0.0},
        ],
        "trail_step_roi": 0.10,  # 移动止盈步长（保证金 ROI 每 +10% 上移一档）
        "sl_margin_frac": 0.30,  # 止损打掉 = 保证金 30% → 反推杠杆
        # 2026-12-08 用户：10~100x 都要能做（雷达里 10 个候选被「杠杆不足」挡住）
        "lev_min": 10, "lev_max": 100,
        # 2026-12-13 用户改口径：「每单开仓金额 = 总金额的 2%」→ 按保证金定仓。
        # margin_pct>0 时张数 = 权益 × 2% × 杠杆 / 价格（不再用 risk_pct 反推），
        # 止损打掉亏 = 权益 × 2% × 杠杆 × 2%（45x → 1.8% 权益 / 单）。
        "margin_pct": 0.02,
        "risk_pct": 0.004,      # 仅 margin_pct=0 时生效（老口径，每笔最多亏 0.4% 权益）
        "hours": (0, 24),       # 全时段可开（用户 2026-12-07 要求）
        # 但这 4 个整点历史边际显著为负（22:-31.7bp / 23:-17.1 / 01:-20.7 / 13:-16.0），
        # 用户选择「全时段 + 只跳过最差的 4 个整点」。清空 () 即恢复真正 0-24。
        # 2026-12-12 复盘扩到 10 个：59139 笔固定出场（TP2.5R）逐小时统计，9/10/17/18/19/20 点
        # （UTC）每笔 R 为负且前后半段同号；叠加日线闸门后：胜率 26.0%→28.2%、每笔 +0.059R→+0.132R
        # （t 2.29，两段 +0.134/+0.130）；线上「赚1亏2」规则 67.6%/-0.007R → 68.7%/+0.023R。
        # 2026-12-13 18:3x 用户：「怎么还有时间禁开」→ 全时段放开，不再禁任何整点。
        # 代价（旧的逐小时统计，59139 笔固定出场）：22/23/01/13/09/10/17/18/19/20 这 10 个
        # 整点每笔 R 为负，去掉黑名单预计整体每笔 -0.01~-0.02R；用户明确选择「不要时间禁开」。
        "hours_skip": (),
        # 2026-12-12 用户：「不是每多少分钟扫描一下，而是不论何时只要信号满足条件就开仓」。
        # >0 = 盘中连续扫描：每 N 秒用「含当前未收线 15m bar」的数据重算一次信号，
        #       满足条件立即开仓（不再等 15m 收线）；0 = 恢复老的收线对齐。
        "entry_scan_sec": 60,
        "max_trades_day": 0,    # 0 = 每日不限（用户 2026-12-07 要求）；只有 max_pos=10 的总上限
        # 同向敞口护栏：笔数不限，但同一方向的名义敞口 ≤ 权益 × 倍数
        # （普涨时 50+ 个 6/6 候选，没有它就会 10 仓全做多 = 放大 10 倍的 BTC 多单）
        "max_side_gross_mult": 8.0,
        # 单轮最多开几笔：同一根 bar 批量下单历史上 2~6 分钟就被扫回，分轮上更稳
        "max_open_per_cycle": 3,
        "max_gap_min": 8.0,     # 信号 bar 收盘超过 8 分钟不追
        # ===== 2026-12-07 22:56 用户选定「A+C」，2026-12-08 把 A 升级成移动止盈 =====
        # A 现在 = 全仓阶梯移动止损（trail_start_roi / trail_step_roi），不再市价平一半。
        # C 同向闸门：治「11 个多单一起被扫」。2026-12-07 实盘 11 多 1 空，
        # 一段下跌里 10 笔全打 1R 止损，一天 -328U（单笔风险 0.4% 权益）。
        "max_same_side": 3,      # 同方向最多同时持几个仓（0 = 不限）
        # 2026-12-13 晚 用户要求开单更多：关掉「同向连亏冷却」（0 = 不冷却）。
        # 现在每笔已经是固定 +1%/-2% 独立止损，冷却只会让信号被白白挡掉
        # （19:00 那轮 4 个候选全被冷却拦下）。
        "side_loss_stop": 0,
        "side_cool_hours": 2.0,  # 冷却小时数
        # 2026-12-08 用户：模拟盘放开同向仓数与连亏冷却（先拿样本）。
        # OKX_DEMO=1 时生效，换真钱自动恢复；要强制在模拟盘也拦就设 False。
        "demo_relax": True,
        # maker 追单力度：真钱 3 次 × 4 秒；模拟盘 6 次 × 6 秒（先拉成交率拿样本）。
        # order_budget_sec = 单轮尝试下单的时间预算，防止 6×6 秒把主循环堵死。
        "maker_chase": 3, "maker_wait_sec": 4,
        "maker_chase_demo": 6, "maker_wait_sec_demo": 6,
        # 进攻型 maker（2026-12-08）：第 N 次起挂到价差内侧一档（买=卖一−1tick /
        # 卖=买一+1tick），仍是 post_only、仍是 maker 费，但行情朝信号方向跑时
        # 能吃得到单。实测一直挂买一/卖一，6 次 × 6 秒的成交率只有 ~17%。
        # 真钱默认关（先用 3×4 保守口径观察），模拟盘默认开（先拿成交样本）。
        "maker_aggr": False, "maker_aggr_demo": True, "maker_aggr_after": 2,
        # taker 兜底（2026-12-09 B 档）：maker 追不到时转市价补单。
        # 真钱默认关（成本高 3bp）；模拟盘默认开，先保证有成交样本。
        "taker_fallback": False, "taker_fallback_demo": True,
        # 满仓时「弱仓让位」（用户 2026-12-08 选 B 档）：名额满不干等，拿最弱的持仓
        # 和候选比，明显更强才换。换仓前旧仓 TP+SL 必须齐全、AI 同向确信的不换；
        # 换完新仓必须挂上 TP+SL（走 _protect_m15 那条旧路径）。
        # 2026-12-09 复盘：换仓样本几乎全亏（换完的新仓不如旧仓）→ 真钱、模拟盘都默认关。
        # 要再验证就显式打开；开启时仍有下面多道闸门兜底。
        "swap_enabled": False, "swap_enabled_demo": False,
        "swap_max_per_round": 1,      # 一轮最多换 1 次，防止一轮把仓位洗一遍
        "swap_min_hold_min": 15.0,    # 刚开的仓不换
        "swap_weak_upl_roi": 0.10,    # 浮盈/保证金 ≤ 10% 才算弱仓（赚着的不换）
        "swap_min_score_gap": 0.0,    # 候选票数要比旧仓开仓时多（0=不低就行，7 票制）
        "swap_cooldown_min": 30.0,    # 被换掉的币 30 分钟内不接回来/不再被换
        "swap_max_per_hour": 1,       # 换仓节流：一小时最多 1 次（防来回洗仓）
        "swap_max_per_day": 4,
        "order_budget_sec": 180,
        # 信号引擎："ind" = 指标插件投票（signal_set 见上方，默认 sync15）。
        # 指标插件（plugins/indicators.py）的参数：哪些指标投票、门槛、权重
        "ind": {
            "enabled": ["ema_cross", "st", "donchian", "sar", "vwap", "slope",
                        "macd", "pmo", "tsi", "rci", "qqe", "obv", "mfi"],
            "score_thr": 0.5,     # 加权得分门槛（-1~1）
            "min_votes": 5,       # 至少几个指标给方向
            "adx_min": 12.0,
            "htf4_align": True,
            "hours": (0, 24),
            "hours_skip": (22, 23, 1, 13),
            "max_atr_pct": 0.03,
        },
    },
    # 开仓总闸。2026-12-07 用 edge_check.py 在 6 币 180 天上跑了 2060 笔可执行信号：
    # 毛期望只有 +1.62% 保证金/笔，来回成本 5.60%（0.14% 名义 × 40 倍），
    # 净 -3.98% 保证金/笔，打平需要 58.2% 胜率而实际只有 48.5%。
    # 成本是毛期望的 3.4 倍——这不是调参能补的差距，先关掉新开仓保住本金。
    "halt_entries": True,
    # 反转：回测（6 币 × 2.7 年 4H）显示逆势抄底/摸顶没有正边际，
    # 超买后做空 48H 平均亏 0.5%，所以反转开仓默认关闭，只留开关。
    "rev_entry": True,      # 允许逆势反转单（小仓位、小目标）
    "rev_thr": 0.65,        # 反转信号门槛
    "rev_size_mult": 0.5,   # 反转单仓位折扣
    "rev_adx_max": 26.0,    # 4H ADX 低于此值才算「无强趋势」
    # 反转分真正的用处：给顺势单加权。趋势多 + 超买（rev 强负）回测 48H +0.53%，
    # 是最好的组合；趋势多 + 超卖（rev 强正）只有 +0.34%。
    "rev_bonus": 0.35,      # 反转分与趋势同向时，评分加成系数
    "max_gross_hi": 18.0,   # 总敞口上限（权益倍数）：10 仓 × 5% × 35x 约 17.5 倍
    "breakeven_r": 1.0,     # 盈利达 1R 后把止损移到开仓价
    "tighten_r": 0.5,       # 短期反向时把止损收紧到 0.5R
    "tp_atr": 4.5,          # 3R：止盈 = 止损 × 3
    "sl_atr": 1.5,          # 止损 = 1.5 × ATR
    "max_sl_pct": 0.20,
    "mode": "multi",        # multi | trend | breakout | meanrev
    "fast": 48, "slow": 144,
    "brk_n": 55,
    "bb_n": 48,
    "atr_n": 14,
    "min_score": {"trend": 0.005, "breakout": 0.5, "meanrev": 1.0, "multi": 0.5},
    "allow": ("crypto", "commodity"),   # 保留加密 + 大宗商品，剔除股票代币
    "max_gross": 18.0,      # 总名义上限 = 权益 × 18
    "max_dd": 0.30,              # 回撤 30% 熔断
    # ===== 插件（见 plugins/ 目录，默认参数在 plugins.DEFAULT_CFG）=====
    # 四类能力：fast=更快处理 / think=更好决策 / radar=信号监控 / analysis=分析
    # 关掉任何一个，调用方都会退回不依赖插件的原路径，不会导致不能交易。
    "plugins": {
        # 2026-12-09：加入 trail（出场管理）。之前只靠 ROI 阶梯止损，
        # 结果「浮盈 20~30% 的仓位回到 -30% 才走」——正是用户说的「盈利后变亏损」。
        # 1R 平半 + 保本 + 棘轮都能减少回吐；数据见 out/exit_lab2.log。
        "enabled": ["fast", "think", "sense", "trail", "radar", "analysis", "aipa"],
        "trail": {
            # 2026-12-09 按 out/exit_lab2.log（12 币 2 年，统一 t 口径）选：
            #   TP3R 现役        R=+0.030  回吐 33.6%
            #   保本1R           R=+0.016  回吐 43.9%（到达保本价的单子被算成 <0）
            #   1R平半+保本      R=+0.004  回吐 15.8%
            #   2ATR/3ATR 追踪   R=-0.030 / -0.025  ← 收紧太狠，把利润也切了，别开
            # 所以：mode 保持 tier（不用 hybrid/ATR 追踪），只开「1R 平半 + 剩余保本」。
            "mode": "tier",
            "breakeven_r": 1.0,      # 仅在 partial 之后由 _partial_take 使用
            "ratchet_from_r": 0.0,   # 0 = 不启用棘轮（回测为负，见上）
            "ratchet_frac": 0.0,
            "atr_mult": 0.0,         # 0 = 不启用 ATR 追踪（回测为负）
            "cap_tp_frac": 0.85,
            # 2026-12-12「满足赚1移动分批止盈」：1 单位 = 0.5R（止损是 2 单位），
            # 所以 +1 单位 = 0.5R，到点平一半、剩余止损移到保本（lock_roi=0）。
            # 2026-12-13 晚 用户硬要求「取消分批止盈」：不再 0.5R 平一半，
            # 改成一次性的固定止盈 +1% / 止损 -2%（见 m15.fixed_tp_pct / fixed_sl_pct）。
            "partial": {"enabled": False, "at_r": 0.5, "frac": 0.5,
                        "lock_roi": 0.0, "ai_conf": 0.6,
                        "ai_min_roi": 0.25, "ai_frac": 0.5},
        },
        "fast": {"workers": 8, "skip_legacy_scan": True},
        # 同向数量不限（用户 2026-12-07：开仓多空不可限制），方向交给 sense 按盘感裁决
        "think": {"max_same_side": 0, "chop_need": 7,
                  "edge_min_n": 12, "edge_halt_r": -0.20,
                  # 2026-12-08 用户：模拟盘先要样本（OKX_DEMO=1 时自动关掉
                  # 「滚动期望停机 / 单币停牌」两道闸门；换真钱自动恢复）
                  "demo_gates_off": True},
        "sense": {"bull_avg24": 0.012, "bull_up": 0.60,
                  "bear_avg24": -0.012, "bear_up": 0.40,
                  "mild_avg24": 0.004, "mild_scale": 0.5},
        "radar": {"near_miss": True, "followup_bars": [16, 96]},
    },
}


def log(msg):
    print(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}  {msg}", flush=True)


def rnd_down(x, step):
    return float(np.floor(x / step + 1e-9) * step)


def fs(v):
    """把数字格式化成 OKX 能吃的十进制字符串（避免 2.9e-06 这种科学计数法）。"""
    return np.format_float_positional(float(v), trim="-", precision=12)


def rnd_px(x, tick):
    return float(round(x / tick) * tick)


_MAXPOS_RE = re.compile(r"more than\s+([\d,]+)\s*\(contracts\)", re.I)


def max_pos_from_err(msg):
    """从 OKX 51004 报错里抠出「这张合约在当前杠杆下的最大持仓（张）」。

    51004 = 下单张数超过交易所允许的最大持仓。行情没问题、信号也没问题，
    原来一律当「挂单失败」直接放弃这一笔，白丢 CATI/HOME/THETA/NEO/CAT 这些
    合约数上限很低的币。能用报错里给的数字缩量重试就还有机会成交。
    """
    m = _MAXPOS_RE.search(str(msg or ""))
    if not m:
        return None
    try:
        v = float(m.group(1).replace(",", ""))
    except ValueError:
        return None
    return v if v > 0 else None


def compact_candles(df, n=48):
    """把 K 线 DataFrame 压成手机插件能直接画图的紧凑格式。

    为什么要压：status.json 每 5 分钟推一次，把完整 DataFrame 塞进去会让仓库
    膨胀好几倍。这里只留 OHLC，时间戳只留第一根 + 周期秒数，手机端自己推算。
    返回 {"t0": 首根 bar 的 unix 秒, "dt": 周期秒数, "bars": [[o,h,l,c], ...]}。
    """
    if df is None or len(df) == 0:
        return None
    d = df.tail(int(n))
    bars = []
    for _, row in d.iterrows():
        try:
            bars.append([round(float(row["open"]), 6), round(float(row["high"]), 6),
                         round(float(row["low"]), 6), round(float(row["close"]), 6)])
        except Exception:
            continue
    if not bars:
        return None
    try:
        t0 = int(d.index[0].timestamp())
    except Exception:
        t0 = 0
    dt = 900
    if len(d.index) >= 2:
        try:
            dt = int((d.index[1] - d.index[0]).total_seconds())
        except Exception:
            dt = 900
    return {"t0": t0, "dt": dt, "bars": bars}


def load_state():
    try:
        return json.load(open(STATE_FILE))
    except Exception:
        return {"hwm": 0.0}


def save_state(st):
    tmp = STATE_FILE + ".tmp"
    json.dump(st, open(tmp, "w"))
    os.replace(tmp, STATE_FILE)


def compute(df, cfg):
    """返回 (score, atr, price, last_bar)。

    score 是统一的方向分：正=做多，负=做空，绝对值用于排序。
    三种模式的分数量纲不同，所以门槛用 min_score 分模式设定。
    """
    c, h, l = df["close"], df["high"], df["low"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()],
                   axis=1).max(axis=1)
    atr = float(tr.rolling(cfg["atr_n"]).mean().iloc[-1])
    price = float(c.iloc[-1])
    mode = cfg["mode"]

    if mode == "trend":
        ef = c.ewm(span=cfg["fast"], adjust=False).mean()
        es = c.ewm(span=cfg["slow"], adjust=False).mean()
        score = float(ef.iloc[-1] / es.iloc[-1] - 1.0)
    elif mode == "breakout":
        n = cfg["brk_n"]
        hh = float(h.rolling(n).max().shift(1).iloc[-1])
        ll = float(l.rolling(n).min().shift(1).iloc[-1])
        if price > hh:
            score = (price - hh) / atr
        elif price < ll:
            score = (price - ll) / atr
        else:
            score = 0.0
    elif mode == "meanrev":
        n = cfg["bb_n"]
        mid = float(c.rolling(n).mean().iloc[-1])
        sd = float(c.rolling(n).std().iloc[-1])
        score = -(price - mid) / (2 * sd) if sd > 0 else 0.0
    else:
        raise ValueError(f"未知模式 {mode}")
    return score, atr, price, df.index[-1]


def signal_of(score, cfg):
    thr = cfg["min_score"][cfg["mode"]]
    if score > thr:
        return 1
    if score < -thr:
        return -1
    return 0


COND_NAMES = ("趋势", "动量", "结构", "相对强度", "1H确认", "量能")


def conditions(row, cfg):
    """多信号组合：数一数有几个独立条件同时指向同一个方向。

    六个基础条件（多空镜像）：
      4H趋势   EMA48/EMA144 偏离 + 价格相对 EMA200
      4H动量   ROC24 + RSI
      4H结构   Donchian 通道位置 × ADX
      4H量能   20 根均量 / 60 根均量
      相对强度 本币 30 根收益 - BTC
      4H确认   短期均线方向 + 近 12 根动量
    外加一个反向条件：
      反转     超买超卖 + 乖离 + 背离（rev 分，只做反弹/回落）

    规则：任一方向凑够 min_hits 个条件，且其中必须含「4H趋势/动量/结构」或「反转」，
          否则不开单。凑够 4 个以上算强信号（满仓），3 个算普通（7 折）。
    """
    rev = float(row.get("rev", 0.0))
    feats = {
        "4H趋势": float(row.get("trend", 0.0)),          # 定方向
        "4H动量": float(row.get("momentum", 0.0)),
        "4H结构": float(row.get("structure", 0.0)),
        "4H量能": float(row.get("volume", 0.0)),
        "相对强度": float(row.get("rs_raw", 0.0)),
        "4H确认": float(row.get("smomo", 0.0)) + float(row.get("strend", 0.0)) * 0.5,
    }
    best = None
    for sig in (1, -1):
        hits = [k for k, v in feats.items() if v * sig > 0]
        rev_ok = cfg["rev_entry"] and rev * sig >= cfg["rev_thr"]
        n = len(hits) + (1 if rev_ok else 0)
        trend_ok = ("4H趋势" in hits) or ("4H动量" in hits) or ("4H结构" in hits)
        if n < cfg["min_hits"] or not (trend_ok or rev_ok):
            continue
        # 反转单：反转是主因、且没有明确趋势跟随条件
        kind = "rev" if (rev_ok and not trend_ok) else "trend"
        score = n + (0.5 if trend_ok else 0) + (0.3 if rev_ok and not trend_ok else 0)
        if best is None or score > best[0]:
            best = (score, sig, kind, hits, rev_ok)
    if best is None:
        return 0, "", [], ""
    _sc, sig, kind, hits, rev_ok = best
    parts = list(hits) + (["反转"] if rev_ok else [])
    return sig, kind, parts, ""


def decide(row, cfg):
    """返回 (方向, 类型, 跳过原因)。方向 0 = 不开单。"""
    sig, kind, parts, _ = conditions(row, cfg)
    if sig == 0:
        return 0, "", "条件不足"
    return sig, kind, ""


HEDGE = {"on": False}     # 双向持仓模式标记


def current_positions(api):
    rows = api.private("GET", "/api/v5/account/positions", {"instType": "SWAP"})
    out = {}
    for d in rows:
        try:
            pos = float(d.get("pos") or 0)
        except ValueError:
            continue
        if abs(pos) > 0:
            out[d["instId"]] = {"pos": pos, "avg_px": float(d.get("avgPx") or 0),
                                "side": d.get("posSide", "net"),
                                "lever": float(d.get("lever") or 0),
                                "mark": float(d.get("markPx") or 0),
                                "upl": float(d.get("upl") or 0),
                                "liq": float(d.get("liqPx") or 0),
                                "margin": float(d.get("margin") or 0)}
    return out


def pool_sig(cfg):
    """池子缓存的签名：规则一变（类别 / 杠杆门槛 / 股票名单版本）就重建池子，不能沿用老池子。"""
    base = "all" if cfg.get("scan_all") else f"{cfg['n_major']}+{cfg['n_alt']}"
    blk = ",".join(sorted(str(b).upper() for b in (cfg.get("coin_block") or ())))
    return (base + f"|lev{float(cfg.get('pool_min_max_lev') or 0):g}"
            + f"|qv{float(cfg.get('min_quote_vol_24h') or 0):g}"
            + f"|age{float(cfg.get('min_list_days') or 0):g}"
            + f"|blk{blk}|a{U.ADMIT_VERSION}" + f"|u{U.LIST_VERSION}"
            + f"|wk{1 if cfg.get('well_known_only') else 0}"
            + f"|cap{int(cfg.get('pool_cap') or 0)}")


def get_pool(api, cfg, st):
    """池子每天只重建一次，日内固定，避免按小时换手。

    cfg["scan_all"]=True（用户 2026-12-07 要求）时取**全部** USDT 永续，
    只按 allow 剔除股票代币；false 时才走「成交额前 N 个」的老路子。
    """
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    # 池子里不放「合约最大杠杆 < 30x」的品种：违反红线 3、永远开不了单，
    # 却会靠低 ATR 被排到候选最前面白占名额（股票/ETF 代币基本都是这类）。
    min_lev = float(cfg.get("pool_min_max_lev") or 0)
    sig = pool_sig(cfg)
    if st.get("pool_day") == today and st.get("pool") and st.get("pool_sig") == sig:
        log(f"沿用今日池子（{today}）：{len(st['pool'])} 个")
        return st["pool"], {}
    admit = dict(min_quote_vol=float(cfg.get("min_quote_vol_24h") or 0),
                 min_list_days=float(cfg.get("min_list_days") or 0),
                 block=tuple(cfg.get("coin_block") or ()))
    wk = bool(cfg.get("well_known_only"))
    if cfg.get("scan_all"):
        picked, _meta, dropped = U.universe(
            api, int(cfg.get("pool_cap") or 50), cfg["allow"],
            min_max_lev=min_lev, well_known=wk, **admit)
        # 白名单里「OKX 根本没有这个 USDT 永续」的名字：手机面板能直接看到，
        # 不用再翻 Actions 日志猜为什么池子只有 21 个（2026-12-12）。
        missing = sorted(b for b in U.WELL_KNOWN
                         if f"{b}-USDT-SWAP" not in _meta)
        st["pool_missing"] = missing
    else:
        picked, _meta, dropped = U.pick_pool(api, cfg["n_major"], cfg["n_alt"],
                                             cfg["allow"], well_known=wk, **admit)
    ids = [r["instId"] for r in picked]
    st["pool_day"] = today
    st["pool_sig"] = sig
    st["pool"] = ids
    st["pool_dropped"] = dropped
    save_state(st)
    log(f"重建今日池子（{today}）：{len(ids)} 个  过滤掉 {dropped}")
    return ids, dropped


def scan(api, cfg, pool_ids, held_ids=()):
    """扫一遍池子：4H 定方向，15m 只负责挑入场点。

    这个分工是拿 6 个月真实 15m 数据（6 个币）验证出来的：
      * 15m 单独做信号：每天 200–600 个信号，超额只有 0.003%–0.023%，
        低于 0.1% 的手续费，等于噪音。
      * 4H 出方向 + 15m 触发入场：多头 4h +0.106% → +0.128%，
        8h +0.132% → +0.190%，入场价明显更好。
      * 空头加 15m 触发反而更差（8h +0.151% → +0.114%），所以空头不等触发。
    """
    meta = U.swap_meta(api)
    ids = list(dict.fromkeys(list(pool_ids) + list(held_ids)))
    rows = []
    for iid in ids:
        if iid not in meta:
            continue
        try:
            df4 = api.candles(iid, BAR, 220)
            df15 = api.candles(iid, cfg["fast_bar"], 200)
            if len(df4) < 210 or len(df15) < 60:
                continue
            if cfg["mode"] != "multi":
                score, atr, price, last_t = compute(df4, cfg)
                if price <= 0 or atr <= 0:
                    continue
                rows.append({"instId": iid, "price": price, "score": score,
                             "atr": atr, "bar": last_t, "meta": meta[iid]})
                continue
            f4 = factors.compute(df4, cfg["atr_n"])
            f4.update(factors.short_term(df4))
            f15 = factors.compute(df15, cfg["atr_n"])
            if f4["price"] <= 0 or f4["atr"] <= 0:
                continue
            # ---- 15m 入场触发 ----
            c = df15["close"]
            ema20 = c.ewm(span=20, adjust=False).mean()
            up_cross = bool(c.iloc[-1] > ema20.iloc[-1] and c.iloc[-2] <= ema20.iloc[-2])
            dn_cross = bool(c.iloc[-1] < ema20.iloc[-1] and c.iloc[-2] >= ema20.iloc[-2])
            hi20 = float(df15["high"].iloc[-21:-1].max())
            lo20 = float(df15["low"].iloc[-21:-1].min())
            sm15 = factors.short_term(df15)["smomo"]
            price15 = float(c.iloc[-1])
            trig_long = bool(sm15 > 0 or up_cross or price15 > hi20)
            trig_short = bool(sm15 < 0 or dn_cross or price15 < lo20)
            c4 = df4["close"]
            ret24 = float(c4.iloc[-1] / c4.iloc[-7] - 1) if len(c4) >= 7 else 0.0
            row = {"instId": iid, "meta": meta[iid], "ret24": ret24,
                   "price": f4["price"], "atr": f4["atr"], "atr15": f15["atr"],
                   "trend": f4["trend"], "momentum": f4["momentum"],
                   "structure": f4["structure"], "volume": f4["volume"],
                   "ret30": f4["ret30"], "adx": f4["adx"],
                   "strend": f4["strend"], "smomo": f4["smomo"],
                   "rev": factors.reversal(df15, cfg["atr_n"]),   # 15m 反转
                   "trig_long": trig_long, "trig_short": trig_short,
                   "price15": price15,
                   # 纸面跟踪用：4H 均线交叉（事件型）+ 这根 bar 的时间戳（去重）
                   "ema_cross": SH.ema_cross(df4),
                   "bar_ts": int(df4.index[-1].value // 10**9)}
            rows.append(row)
        except Exception as e:
            log(f"  {iid} 取数失败: {type(e).__name__}")
    if cfg["mode"] == "multi" and rows:
        btc = api.candles("BTC-USDT-SWAP", BAR, 220)
        btc_ret30 = factors.compute(btc, cfg["atr_n"])["ret30"]
        majors = [r for r in rows if U.is_major(r["instId"])]
        alts = [r for r in rows if not U.is_major(r["instId"])]
        if majors:
            factors.composite(majors, btc_ret30, cfg["w_major"])
        if alts:
            factors.composite(alts, btc_ret30, cfg["w_alt"])
        log(f"市场宽度 {factors.breadth(rows):.0%}（4H 趋势向上的币占比） | "
            f"15m 触发 多{sum(1 for r in rows if r['trig_long'])}/"
            f"空{sum(1 for r in rows if r['trig_short'])}")
    return rows


def pick_lever(row, cfg, inst_max):
    """杠杆在 50–100 之间取：波动越低、信号越强，给越高。

    杠杆只改变名义敞口，不改变单笔风险（风险由止损保证金比例决定），
    所以放宽杠杆真正的代价是占满总敞口上限。
    """
    price = row["price"]
    k = min(1.0, (row["atr"] / price) / max(1e-9, cfg["max_atr_pct"]))
    s = min(1.0, abs(float(row.get("score", 0.0))) / 2.0)
    lev = cfg["lev_min"] + (cfg["lev_max"] - cfg["lev_min"]) * (1.0 - k) * (0.5 + 0.5 * s)
    return int(max(cfg["lev_min"], min(cfg["lev_max"], inst_max, round(lev))))


def tpsl_roi(row, lev, cfg, gross=0.0, equity=0.0, kind="trend"):
    """按波动率在「保证金收益率」区间里取止盈止损，再换算成价格距离。

    波动越大 → 止损给越宽（60% → 120% 保证金）。
    止盈分两种：
      顺势单 60%–120%：波动大、信号强就多拿
      反转单 20%–50%：快进快出，反弹到均线附近就走
    返回 (sl_pct, tp_pct, sl_roi, tp_roi)，pct 是价格距离。
    """
    price = row["price"]
    atr_frac = row["atr"] / price if price > 0 else 0.0
    # ATR 越大越靠近区间上沿
    k = min(1.0, atr_frac / max(1e-9, cfg["max_atr_pct"]))
    sl_roi = cfg["sl_roi_min"] + (cfg["sl_roi_max"] - cfg["sl_roi_min"]) * k
    if kind == "rev":
        # 反转单：快进快出，赚 20%–50% 就走（赔率小于 1，靠胜率）
        tp_roi = cfg["tp_roi_min"] + 0.30 * (1.0 - k)
    else:
        # 顺势单：赔率至少 1:1，信号越强目标越大，上限 120%
        s = min(1.0, abs(float(row.get("score", 0.0))) / 2.0)
        tp_roi = max(sl_roi, sl_roi * (0.75 + 0.5 * s))
    tp_roi = min(cfg["tp_roi_max"], max(cfg["tp_roi_min"], tp_roi))

    sl_pct = sl_roi / lev
    tp_pct = tp_roi / lev

    # 保命：止损价必须落在账户强平线内侧。
    # cross 全仓下，账户强平距离 ≈ 权益 / 总名义；预留一半缓冲。
    if equity > 0 and gross > 0:
        cap = 0.45 * equity / gross
    else:
        cap = cfg["max_sl_pct"]
    if sl_pct > cap:
        ratio = cap / sl_pct
        sl_pct, tp_pct = cap, tp_pct * ratio
        sl_roi = sl_pct * lev
        tp_roi = tp_pct * lev
    return sl_pct, tp_pct, sl_roi, tp_roi


def plan_trade(row, equity, cfg, gross=0.0):
    price, meta = row["price"], row["meta"]
    inst_max = float(meta.get("maxLev") or cfg["lev_max"])

    if cfg["lev_mode"] == "max":
        lev = pick_lever(row, cfg, inst_max)
        sl_pct, tp_pct, sl_roi, tp_roi = tpsl_roi(
            row, lev, cfg, gross, equity, row.get("kind", "trend"))
        sl_dist = price * sl_pct
        tp_dist = price * tp_pct
    else:
        sl_dist = cfg["sl_atr"] * row["atr"]
        sl_pct = sl_dist / price
        if sl_pct > cfg["max_sl_pct"]:
            return None, f"止损 {sl_pct:.1%} 超过上限 {cfg['max_sl_pct']:.0%}"
        base = cfg["lev_stop_frac"] / sl_pct
        thr = cfg["min_score"][cfg["mode"]]
        strength = min(1.0, abs(row["score"]) / (thr * 4))
        lev = base * (1 + cfg["lev_boost"] * strength)
        lev = int(round(max(cfg["lev_min"], min(cfg["lev_max"], lev))))
        cap = 0.45 * equity / gross if (equity > 0 and gross > 0) else cfg["max_sl_pct"]
        if sl_pct > cap:
            sl_pct = cap
            sl_dist = price * sl_pct
        tp_pct = min(cfg["tp_roi_max"] / lev,
                     max(cfg["tp_roi_min"] / lev,
                         sl_pct * cfg.get("tp_sl_ratio", 1.25)))
        tp_dist = price * tp_pct
        sl_roi, tp_roi = sl_pct * lev, tp_pct * lev

    # 仓位：每次重新按当前权益算 5% 保证金（反转单再打个折）
    size_mult = row.get("size_mult", 1.0)
    margin = equity * cfg["margin_pct"] * size_mult
    need_n = meta["minSz"] * meta["ctVal"] * price

    def size_with(lv):
        n = margin * lv
        q = rnd_down(n / (price * meta["ctVal"]), meta["lotSz"])
        return q, q * meta["ctVal"] * price

    sz, notional = size_with(lev)
    if notional + 1e-9 < need_n:
        # 小账户够不到最小下单额：抬杠杆去够，但止损必须仍在强平线内侧
        lev_need = int(np.ceil(need_n / margin))
        if lev_need <= cfg["lev_max"] and sl_pct * lev_need <= 0.9:
            lev = max(lev, lev_need)
            sz, notional = size_with(lev)
        if notional + 1e-9 < need_n:
            return None, f"5%保证金在{cfg['lev_max']}x下仍不够最小{need_n:.2f}U"

    sig = row.get("sig") or signal_of(row["score"], cfg)
    tp = rnd_px(price + sig * tp_dist, meta["tickSz"])
    sl = rnd_px(price - sig * sl_dist, meta["tickSz"])
    return {"sz": sz, "sig": sig, "tp": tp, "sl": sl, "lev": lev,
            "sl_dist": sl_dist, "tp_dist": tp_dist,
            "sl_roi": sl_roi, "tp_roi": tp_roi,
            "kind": row.get("kind", "trend"),
            "notional": notional, "margin": notional / lev}, ""


def mark_closed(iid):
    """平仓后立刻记冷却时间——必须在同一轮的开仓循环之前生效，否则会马上又开回去。"""
    st = load_state()
    st.setdefault("closed", {})[iid] = time.time()
    save_state(st)


def pending_algos(api):
    """当前挂着的条件单（止盈止损），按 instId 索引。"""
    rows = api.private("GET", "/api/v5/trade/orders-algo-pending",
                       {"instType": "SWAP", "ordType": "conditional"})
    out = {}
    for r in rows:
        if abs(float(r.get("sz") or 0)) > 0:
            out.setdefault(r["instId"], []).append(r)
    return out


def ensure_tpsl(api, pos, meta, send, verbose=False):
    """巡检：每张仓位必须同时有止盈和止损，缺哪条补哪条。"""
    if not pos:
        return
    try:
        algos = pending_algos(api)
    except OkxError as e:
        log(f"  查询条件单失败: {e}")
        return
    for iid, p in pos.items():
        if iid not in meta:
            continue
        alist = algos.get(iid, [])
        has_tp = any(a.get("tpTriggerPx") for a in alist)
        has_sl = any(a.get("slTriggerPx") for a in alist)
        if verbose:
            log(f"  {iid:20} 方向={p.get('side',''):5} 杠杆={p.get('lever',0):g}x "
                f"均价={p.get('avg_px',0):.6g} 止盈={'有' if has_tp else '缺'} "
                f"止损={'有' if has_sl else '缺'}")
        if has_tp and has_sl:
            continue
        if not send:
            continue
        entry = p.get("avg_px") or 0
        if entry <= 0:
            continue
        m = meta[iid]
        lev = p.get("lever") or CFG["lev_min"]
        # 优先用开仓时记下的真实距离（m15 是 3.5×ATR 分档）。补挂时若拿旧口径
        # （90% 保证金）去算，30x 会变成 3% 的止损，比原计划宽 3 倍，等于改掉风控。
        try:
            saved = ((load_state().get("pos") or {}).get(iid) or {})
        except Exception:
            saved = {}
        sl_dist = float(saved.get("sl_dist") or 0)
        tp_dist = float(saved.get("tp_dist") or 0)
        if sl_dist > 0:
            sl_pct = sl_dist / entry
            tp_pct = (tp_dist / entry) if tp_dist > 0 else sl_pct * CFG.get("tp_sl_ratio", 1.25)
            sl_pct = min(sl_pct, CFG["liq_guard"] / lev)
        else:
            # 老仓位没有记录，才退回区间中位：止损 90% 保证金 / 止盈 112%
            sl_roi = (CFG["sl_roi_min"] + CFG["sl_roi_max"]) / 2
            sl_pct = min(sl_roi / lev, CFG["liq_guard"] / lev)
            tp_roi = min(CFG["tp_roi_max"],
                         max(CFG["tp_roi_min"], sl_roi * CFG.get("tp_sl_ratio", 1.25)))
            tp_pct = tp_roi / lev
        long_ = p.get("side") == "long"
        sz = rnd_down(abs(p["pos"]), m["lotSz"])
        close_side = "sell" if long_ else "buy"
        try:
            if not has_tp:
                tp = entry * (1 + tp_pct) if long_ else entry * (1 - tp_pct)
                place_leg(api, iid, close_side, p.get("side"), sz,
                          rnd_px(tp, m["tickSz"]), "tp")
                log(f"  {iid:20} 缺止盈 → 已补 {fs(rnd_px(tp, m['tickSz']))}")
            if not has_sl:
                sl = entry * (1 - sl_pct) if long_ else entry * (1 + sl_pct)
                place_leg(api, iid, close_side, p.get("side"), sz,
                          rnd_px(sl, m["tickSz"]), "sl")
                log(f"  {iid:20} 缺止损 → 已补 {fs(rnd_px(sl, m['tickSz']))}")
        except OkxError as e:
            log(f"  {iid:20} 补挂失败: {e}")


def reset_tpsl(api, pos, meta, send, verbose=False):
    """改杠杆/改止盈止损规则后，把现有仓位的条件单全部作废重挂。

    不做这一步的话，老仓位还挂着按 100 倍算的 0.6% 止损，杠杆一降就成了超紧止损。
    """
    if not pos:
        log("  没有持仓")
        return
    try:
        algos = pending_algos(api)
    except OkxError as e:
        log(f"  查询条件单失败: {e}")
        return
    algos_mid = (CFG["sl_roi_min"] + CFG["sl_roi_max"]) / 2
    for iid, p in pos.items():
        if iid not in meta:
            continue
        m, entry = meta[iid], p.get("avg_px") or 0
        if entry <= 0:
            continue
        lev = float(p.get("lever") or CFG["lev_min"])
        # 杠杆超过上限的先降下来
        if lev > CFG["lev_max"]:
            log(f"  {iid:20} {lev:g}x → {CFG['lev_max']}x")
            if send:
                try:
                    api.set_leverage(iid, CFG["lev_max"], "cross")
                    lev = float(CFG["lev_max"])
                except OkxError as e:
                    log(f"    降杠杆失败: {e}")
        sl_pct = algos_mid / lev
        tp_roi = min(CFG["tp_roi_max"], max(CFG["tp_roi_min"], algos_mid * CFG.get("tp_sl_ratio", 1.25)))
        tp_pct = tp_roi / lev
        long_ = p.get("side") == "long"
        sz = rnd_down(abs(p["pos"]), m["lotSz"])
        close_side = "sell" if long_ else "buy"
        tp = rnd_px(entry * (1 + tp_pct) if long_ else entry * (1 - tp_pct), m["tickSz"])
        sl = rnd_px(entry * (1 - sl_pct) if long_ else entry * (1 + sl_pct), m["tickSz"])
        log(f"  {iid:20} {lev:g}x 均价 {entry:,.6g} → TP {fs(tp)}({tp_roi:.0%}) "
            f"SL {fs(sl)}({sl_pct*lev:.0%})")
        if not send:
            continue
        for a in algos.get(iid, []):
            try:
                api.private("POST", "/api/v5/trade/cancel-algos",
                            body=[{"instId": iid, "algoId": a["algoId"]}])
            except OkxError as e:
                log(f"    撤旧单失败: {e}")
        try:
            place_leg(api, iid, close_side, p.get("side"), sz, tp, "tp")
            place_leg(api, iid, close_side, p.get("side"), sz, sl, "sl")
        except OkxError as e:
            log(f"    重挂失败: {e}")
        # 更新 state 里的止损距离，保本止损按新距离算
        st = load_state()
        pp = st.setdefault("pos", {}).setdefault(iid, {})
        pp.update({"entry": entry, "sl_dist": abs(entry - sl),
                   "tp_dist": abs(tp - entry), "lev": lev})
        save_state(st)
    return


def show_positions(api):
    """打印持仓明细：强平距离 + 实际挂着的止盈止损价。

    要看两件事：止损必须落在强平线内侧（否则先爆仓再止损）；
    每张仓位必须同时有止盈和止损，缺一条就是裸仓。
    """
    rows = api.private("GET", "/api/v5/account/positions", {"instType": "SWAP"})
    live = [r for r in rows if abs(float(r.get("pos") or 0)) > 0]
    try:
        algos = pending_algos(api)
    except OkxError as e:
        log(f"  查条件单失败: {e}")
        algos = {}
    log(f"持仓 {len(live)} 个")
    naked = []
    for r in live:
        inst, pos = r["instId"], float(r.get("pos") or 0)
        entry = float(r.get("avgPx") or 0)
        lev = float(r.get("lever") or 0)
        liq = float(r.get("liqPx") or 0)
        mark = float(r.get("markPx") or 0)
        side = r.get("posSide") or ("long" if pos > 0 else "short")
        d_liq = abs(liq - entry) / entry if entry > 0 and liq > 0 else 0.0
        upnl = float(r.get("upl") or 0)
        alist = algos.get(inst, [])
        tp = next((a.get("tpTriggerPx") for a in alist if a.get("tpTriggerPx")), "")
        sl = next((a.get("slTriggerPx") for a in alist if a.get("slTriggerPx")), "")
        log(f"  {inst:20} {side:5} {abs(pos):>10g}张 {lev:g}x 均价 {entry:>12,.6g} "
            f"标记 {mark:>12,.6g} 强平 {liq:>12,.6g}")
        # 正 = 止损在强平内侧（先止损后爆仓，安全）；负 = 止损在强平外侧（会先爆仓）
        if sl and liq > 0 and entry > 0:
            gap = (float(sl) - liq) * (1 if pos > 0 else -1) / entry
            s_msg = f"止损位距强平 {gap:+.2%}" + ("（安全）" if gap > 0 else "（危险：先爆仓）")
        elif sl:
            s_msg = "止损已挂（强平价拿不到）"
        else:
            s_msg = "缺止损"
        log(f"  {'':20} 止盈 {tp or '缺':>10}  止损 {sl or '缺':>10}  "
            f"强平距离 {d_liq:.2%}（1/lev {1/lev:.2%}）浮盈 {upnl:+,.3f}U  {s_msg}")
        if not tp or not sl:
            naked.append(inst)
    if naked:
        log(f"  ⚠ 缺止盈或止损 {len(naked)} 个：{', '.join(naked)}")
    return live


def sync_exits(api, rows, pos, send):
    """按短期信号和浮盈，动态调整止损。

    * 盈利 ≥ breakeven_r 倍初始风险 → 止损移到开仓价（保本）
    * 4H 仍同向但 1H 反向 → 止损收紧到 tighten_r 倍止损距离
    """
    if not pos:
        return
    algos = pending_algos(api) if send else {}
    by_inst = {r["instId"]: r for r in rows}
    for iid, p in pos.items():
        row = by_inst.get(iid)
        if not row:
            continue
        entry = p["avg_px"]
        if entry <= 0:
            continue
        cur = 1 if (p.get("side") == "long" or p["pos"] > 0) else -1
        move = (row["price"] - entry) * cur      # 每张的正向收益
        # 1R = 开仓时真实止损距离；老仓位没记录就退回 ATR 估算
        saved = load_state().get("pos", {}).get(iid, {})
        # m15 仓位已经由 _trail_stop 按杠杆 ROI 阶梯管止损：这里若再把止损改到开仓价，
        # 会把已经抬上去的锁定位「降级」，所以跳过（2026-12-08）。
        if saved.get("trail") or saved.get("partial"):
            continue
        r_dist = float(saved.get("sl_dist") or 0) or max(1.5 * row["atr"], entry * 0.01)
        gain_r = move / r_dist

        short_against = (p.get("side") == "long" and row.get("strend", 0) < 0) or \
                        (p.get("side") == "short" and row.get("strend", 0) > 0)

        new_sl = None
        # 只在盈利 1R 后把止损移到开仓价；不因短期反向提前收紧
        if gain_r >= CFG["breakeven_r"]:
            new_sl = entry

        if new_sl is None:
            continue
        log(f"  {iid:20} 浮盈 {gain_r:.2f}R"
            f"{' 短期反向' if short_against else ''} → 止损移至 {new_sl:,.6g}")
        if not send:
            continue
        for a in algos.get(iid, []):
            # OKX 的 amend-algos 要求同时给 newSlTriggerPxType（只给 newSlTriggerPx
            # 会回 51000 "Parameter newSlTriggerPxType error"，保本止损一次都移不动）。
            # 用这张条件单原来的触发价类型，没有就按下单默认值 last。
            try:
                api.private("POST", "/api/v5/trade/amend-algos", body={
                    "instId": iid, "algoId": a["algoId"],
                    "newSlTriggerPx": fs(new_sl), "newSlOrdPx": "-1",
                    "newSlTriggerPxType": a.get("slTriggerPxType") or "last"})
            except OkxError as e:
                log(f"    调整止损失败: {e}")


def place_leg(api, iid, close_side, pos_side, sz, trigger, kind):
    """单独挂一条腿：kind=tp 或 sl。OKX 同时传 tp+sl 只会建止损，必须拆开。"""
    body = {"instId": iid, "tdMode": "cross", "side": close_side,
            "ordType": "conditional", "sz": fs(sz), "reduceOnly": "true"}
    if pos_side:
        body["posSide"] = pos_side
    if kind == "tp":
        body["tpTriggerPx"] = fs(trigger)
        body["tpOrdPx"] = "-1"
    else:
        body["slTriggerPx"] = fs(trigger)
        body["slOrdPx"] = "-1"
    api.private("POST", "/api/v5/trade/order-algo", body=body)


def open_position(api, row, t, cfg):
    """两步下单：先市价成交，再按真实成交价挂止盈止损。

    一步挂 attachAlgoOrds 在 100 倍杠杆下会失败——止损只有 0.6%，
    滑点一抖动止损价就跑到开仓价另一侧，OKX 直接拒单（51050/51051/51053）。
    """
    iid = row["instId"]
    meta = row["meta"]
    try:
        api.set_leverage(iid, t["lev"], "cross")
    except OkxError as e:
        log(f"    {iid} 设置杠杆失败: {e}")

    side = "buy" if t["sig"] > 0 else "sell"
    pos_side = ("long" if t["sig"] > 0 else "short") if HEDGE["on"] else None

    # 先试「做市挂单」：post_only 限价挂在买一/卖一，手续费 0.02% 而不是 0.05%。
    # 支持**追单**：挂 maker_wait_sec 秒不成交就撤单、刷新盘口、用新价再挂，
    # 最多试 maker_chase 次。全程都是 post_only（不吃单、只付 maker 费），
    # 比「等不到就转市价」省一半成本，又比「挂一次就放弃」成交率高得多。
    filled_by_maker = False
    chase_n = max(1, int(cfg.get("maker_chase", 1) or 1))
    wait_sec = max(1, int(cfg.get("maker_wait_sec", 10) or 10))
    # 进攻型 maker：从第 aggr_after 次起挂到价差内侧一档（买 = 卖一−1tick，
    # 卖 = 买一+1tick）。全程仍是 post_only、仍付 maker 费，只是离成交更近。
    aggr = bool(cfg.get("maker_aggr"))
    aggr_after = max(2, int(cfg.get("maker_aggr_after") or 2))
    tick = float((meta or {}).get("tickSz") or 0)
    t0 = time.time()
    first_px = last_px = 0.0
    attempts = 0
    why = "未成交"
    size_retried = False
    attempt = 0
    while attempt < chase_n:
        attempt += 1
        attempts = attempt
        try:
            tk = api.public("/api/v5/market/ticker", {"instId": iid})
            if not tk:
                why = "取不到盘口"
                break
            bid, ask = float(tk[0].get("bidPx") or 0), float(tk[0].get("askPx") or 0)
            px = bid if t["sig"] > 0 else ask
            if aggr and attempt >= aggr_after and tick > 0 and bid > 0 and ask > bid:
                # 内侧一档：买挂在「卖一−1tick」（不跨价差，仍是 post_only），
                # 卖挂在「买一+1tick」。买一只挂买一在行情朝上跑时永远吃不到。
                px = max(bid, ask - tick) if t["sig"] > 0 else min(ask, bid + tick)
            if px <= 0:
                why = "盘口异常"
                break
            if first_px <= 0:
                first_px = px
            last_px = px
            body = {"instId": iid, "tdMode": "cross", "side": side,
                    "ordType": "post_only", "sz": fs(t["sz"]), "px": fs(px)}
            if pos_side:
                body["posSide"] = pos_side
            r = api.private("POST", "/api/v5/trade/order", body=body)
            oid = (r[0] or {}).get("ordId") if r else None
            if not oid:
                why = "下单无 ordId"
                break
            for _ in range(wait_sec):
                time.sleep(1)
                p = current_positions(api).get(iid)
                if p and abs(p["pos"]) >= t["sz"] * 0.99:
                    filled_by_maker = True
                    break
            if filled_by_maker:
                log(f"    {iid} 挂单成交（第 {attempt} 次，{fs(px)}）→ maker 0.02%")
                break
            # 没成交：撤单，下一轮用新盘口价追
            try:
                api.private("POST", "/api/v5/trade/cancel-order",
                            body={"instId": iid, "ordId": oid})
            except OkxError:
                pass
            if attempt < chase_n:
                log(f"    {iid} 第 {attempt} 次挂单 {wait_sec} 秒未成交 → 追单（刷新盘口重挂）")
        except Exception as e:
            detail = str(e) if isinstance(e, OkxError) else f"{type(e).__name__}: {e}"
            log(f"    {iid} 第 {attempt} 次挂单失败: {detail}")
            # 51004 = 下单张数 > 该合约当前杠杆下的最大持仓。交易所把上限写在报错里，
            # 缩到这个上限重试一次（只减仓位、不改杠杆/风险方向），比直接放弃强。
            if isinstance(e, OkxError) and not size_retried:
                lim = max_pos_from_err(detail)
                if lim and float(t.get("sz") or 0) > lim:
                    new_sz = rnd_down(lim, meta["lotSz"])
                    if new_sz >= float(meta.get("minSz") or 0) and new_sz > 0:
                        ratio = new_sz / float(t["sz"])
                        t["sz"] = new_sz
                        for _k in ("notional", "margin", "sl_loss"):
                            if t.get(_k) is not None:
                                t[_k] = float(t[_k]) * ratio
                        size_retried = True
                        attempt -= 1          # 缩量重试不消耗追单次数
                        log(f"    {iid} 超过交易所最大持仓 {lim:g} 张 → "
                            f"缩到 {new_sz:g} 张重试（风险同比缩小）")
                        continue
            why = "报错"
            break

    if not filled_by_maker:
        if cfg.get("maker_only"):
            p_now = current_positions(api).get(iid)
            if not p_now or abs(p_now["pos"]) <= 0:
                log(f"    {iid} 做市单没成交 → 放弃这一笔（只做 maker，不追市价）")
                try:
                    stx2 = load_state()
                    stx2["maker_skip"] = int(stx2.get("maker_skip", 0)) + 1
                    # 放弃原因埋点：光有个总数，下一轮没法判断该加次数、换挂法还是缩币池
                    logl = list(stx2.get("maker_skip_log") or [])
                    logl.append({
                        "t": int(time.time()), "inst": iid, "why": why,
                        "attempts": attempts,
                        "secs": round(time.time() - t0, 1),
                        "gap_bps": (round((last_px - first_px) / first_px
                                          * float(t["sig"]) * 1e4, 1)
                                    if first_px and last_px and first_px > 0 else None)})
                    stx2["maker_skip_log"] = logl[-10:]
                    save_state(stx2)
                except Exception:
                    pass
                return False
            log(f"    {iid} 只成交 {abs(p_now['pos'])} 张，按实际仓位挂止盈止损")
        else:
            body = {"instId": iid, "tdMode": "cross", "side": side,
                    "ordType": "market", "sz": fs(t["sz"])}
            if pos_side:
                body["posSide"] = pos_side
            api.private("POST", "/api/v5/trade/order", body=body)
    else:
        log(f"    {iid} 做市成交（省手续费）")

    # 拿真实成交均价
    entry = 0.0
    for _ in range(4):
        time.sleep(0.6)
        p = current_positions(api).get(iid)
        if p and p["avg_px"] > 0:
            entry = p["avg_px"]
            break
    if entry <= 0:
        log(f"    {iid} 拿不到成交价，无法挂止盈止损")
        return False

    sl = rnd_px(entry - t["sig"] * t["sl_dist"], meta["tickSz"])
    tp = rnd_px(entry + t["sig"] * t["tp_dist"], meta["tickSz"])
    # 防御：万一算出来仍在错误一侧，就按成交价放大 0.3% 兜底
    pad = entry * 0.003
    if t["sig"] > 0:
        sl = min(sl, rnd_px(entry - pad, meta["tickSz"]))
        tp = max(tp, rnd_px(entry + pad, meta["tickSz"]))
    else:
        sl = max(sl, rnd_px(entry + pad, meta["tickSz"]))
        tp = min(tp, rnd_px(entry - pad, meta["tickSz"]))

    close_side = "sell" if t["sig"] > 0 else "buy"
    # 用实际持仓张数挂止盈止损：市价和部分成交都可能和计划张数不一致
    sz_actual = t["sz"]
    p_act = current_positions(api).get(iid)
    if p_act and abs(p_act["pos"]) > 0:
        sz_actual = abs(p_act["pos"])
    try:
        place_leg(api, iid, close_side, pos_side, sz_actual, tp, "tp")
        place_leg(api, iid, close_side, pos_side, sz_actual, sl, "sl")
        log(f"    成交 {fs(entry)} → TP {fs(tp)} SL {fs(sl)}"
            f"（止损 {t.get('sl_roi', 0):.0%} 保证金 / 止盈 {t.get('tp_roi', 0):.0%}）")
        # 记住开仓时的止损距离和类型，供保本止损和反转出场用
        st = load_state()
        flow_now = ((st.get("flow") or {}).get("majors") or {})
        flow_snap = {}
        for ccy, v in flow_now.items():
            flow_snap[ccy] = {"ls": v.get("ls_acct"), "tp": v.get("top_pos"),
                              "net": (v.get("taker") or {}).get("net")}
        st.setdefault("pos", {})[iid] = {
            "entry": entry, "sl_dist": abs(entry - sl), "tp_dist": abs(tp - entry),
            "kind": t.get("kind", "trend"), "lev": t["lev"],
            "sig": t["sig"], "t": int(time.time()),
            # 开仓当时的证据：日后拿它和盈亏做归因，别靠回忆
            "hits": int(row.get("hits") or 0),
            "parts": list(row.get("parts") or []),
            "score": round(float(row.get("score") or 0.0), 3),
            "atr_pct": (round(float(row["atr"]) / row["price"], 4)
                        if row.get("atr") and row.get("price") else None),
            "oi1h": round(float(row["oi_chg"]), 4) if row.get("oi_chg") is not None else None,
            "maker": bool(filled_by_maker),
            "flow": flow_snap}
        save_state(st)
    except OkxError as e:
        log(f"    {iid} 止盈止损挂单失败: {e} → 立即平仓保命")
        try:
            api.close_position(iid, pos_side=pos_side)
        except OkxError as e2:
            log(f"    平仓也失败: {e2}")
        return False
    return True


def _m15_fast_path(cfg):
    """m15 模式 + fast 插件打开时，走「不做老的 4H 全池扫描」的快速路径。"""
    if cfg.get("entry_mode") != "m15":
        return False
    pc = cfg.get("plugins") or {}
    if "fast" not in (pc.get("enabled") or []):
        return False
    return bool((pc.get("fast") or {}).get("skip_legacy_scan", True))


def ensure_account_state():
    """切到另一个账户（实盘 <-> 模拟盘）时清空交易账本。

    为什么必须清：风控起点（hwm/day_start）、成交记录、权益曲线都是**按账户**的。
    拿实盘的 hwm=16.8 去算模拟盘的 10 万权益，回撤立刻是 99% → 直接熔断；
    反过来用模拟盘的 10 万当 hwm，实盘的真实回撤就永远算不出来。
    只有池子缓存（当天按成交额建的）跟账户无关，可以留着。

    用 OKX_DEMO 环境变量判断账户；state 里记 account 字段，只在不一致时清一次。
    """
    acct = "demo" if os.getenv("OKX_DEMO", "0") == "1" else "live"
    st = load_state()
    if st.get("account") == acct:
        return st
    keep = {k: st[k] for k in ("pool_day", "pool", "pool_sig", "fees_last") if k in st}
    keep["account"] = acct
    save_state(keep)
    log(f"账户切换：{st.get('account') or '未知'} → {acct}，已清空旧交易账本"
        f"（仓位/成交/权益曲线/风控起点）")
    return keep


def run_once(api, cfg, send, pretend=0.0, entry=True, forming=False):
    """一轮：仓位管理 +（可选）扫信号开新仓。

    entry=False 是「仓位管理轮」：只出场/分批止盈/移动止损/补挂，不扫全池信号。
    开仓扫描改由 watch.py 跟 15m 收线对齐（见 watch.entry_due），所以这里要能把
    两件事拆开：管理保持 5 分钟级，开仓每根 bar 一次。
    """
    ensure_account_state()
    equity = api.balance_usdt() if not pretend else pretend
    if pretend:
        st, dd = load_state(), 0.0
    else:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        st = load_state()
        if st.get("day") != today:
            st["day"] = today
            st["day_start"] = equity
        st["hwm"] = max(float(st.get("hwm", 0)), equity)
        save_state(st)
        dd = 1 - equity / st["hwm"] if st["hwm"] > 0 else 0.0

    pos = current_positions(api)
    log(f"权益 {equity:,.2f} USDT  回撤 {dd:.1%}  持仓 {len(pos)}/{cfg['max_pos']}  "
        f"模式 {cfg['mode']}")
    if dd > cfg["max_dd"]:
        st["halted"] = f"回撤 {dd:.1%} 超过 {cfg['max_dd']:.0%}"
        save_state(st)
        open(STOP_FILE, "w").write(st["halted"] + "\n")
        log(f"熔断：{st['halted']} → 不再开新仓，等人工处理")
        return

    if equity <= 0:
        log("权益为 0，无法开仓（先入金）")
        return

    try:
        cfgs = api.private("GET", "/api/v5/account/config")
        if cfgs:
            HEDGE["on"] = cfgs[0].get("posMode") == "long_short_mode"
            log(f"账户模式 posMode={cfgs[0].get('posMode')} acctLv={cfgs[0].get('acctLv')}"
                f"{' (双向持仓)' if HEDGE['on'] else ' (单向持仓)'}")
    except OkxError as e:
        log(f"读取账户配置失败: {e}")

    if st.get("halted"):
        log(f"熔断中：{st['halted']}")
        log("  （只做仓位管理，不开新仓；要恢复请清掉 state.json 里的 halted）")

    day_loss = 1 - equity / float(st.get("day_start") or equity) if st.get("day_start") else 0.0
    if day_loss >= cfg["max_daily_loss"]:
        log(f"当日亏损 {day_loss:.1%} ≥ {cfg['max_daily_loss']:.0%} → 今天不开新单")
        return

    # 插件总线：进程内只加载一次，之后是幂等的
    P.load(cfg, api, log)
    P.attach_state(st)
    P.emit("tick", pos=pos, equity=equity, rounds=0, ok=True)

    # ===== m15 + fast 插件：跳过老的 4H 全池扫描 =====
    # 老路径对 30 个币各拉 1H+4H 两根 K 线只为算「大盘状态」和日志，
    # 而现在 m15 自己会并行抓 15m/1H/4H，大盘状态用 1 次 tickers 就能算。
    # 省掉 ~60 次请求 / 15 秒，信号一到就能立即进（不再等慢扫描跑完）。
    if _m15_fast_path(cfg):
        import m15_live
        res = m15_live.trade(api, cfg, send, log=log, allow_entry=entry,
                             forming=forming)
        if not entry or res is None:
            return                     # 仓位管理轮：不动 last_scan / entry 快照
        b = res.get("breadth") or {}
        st2 = load_state()
        st2["last_scan"] = {"t": int(time.time()), "coins": int(b.get("n") or 0),
                            "regime": b.get("regime") or "中性",
                            "avg24": round(float(b.get("avg24") or 0.0), 4),
                            "cands": int(res.get("opened") or 0), "skips": {},
                            "slots": int(res.get("slots") or 0), "mode": "m15",
                            "min_hits": int(res.get("need") or 6),
                            "halt_entries": False, "fast": True}
        # 开仓闸门诊断：为什么「名额还有、信号也有」却没开单。
        # 面板/推送直接读这一块，不用再去翻 GH Actions 日志。
        st2["entry"] = res.get("entry") or {}
        save_state(st2)
        return

    if not entry:
        return                         # 老路径没有「只管理不开仓」的模式，直接跳过

    pool_ids, _dropped = get_pool(api, cfg, st)
    rows = scan(api, cfg, pool_ids, held_ids=pos.keys())
    log(f"扫描 {len(rows)} 个币")

    # 纸面跟踪：EMA48/144 趋势信号，只记假想成交，不下单
    try:
        sinfo = SH.update(rows, st)
        save_state(st)
        stt = sinfo["stats"]
        wr = "-" if stt["win"] is None else "%d%%" % round(stt["win"] * 100)
        mu = "-" if stt["mean"] is None else "%+.3f%%" % (stt["mean"] * 100)
        log("纸面(EMA趋势)：开 %d 平 %d，累计 %d 笔 胜率 %s 均值 %s"
            % (sinfo["opened"], sinfo["closed"], stt["n"], wr, mu))
    except Exception as e:
        log(f"  纸面跟踪异常: {type(e).__name__}: {e}")

    # 订单流：全市场持仓量变化 + 主力币的多空比 / 主动买卖
    try:
        import flow as F
        cur_oi = F.oi_map(api)
        chg = F.oi_change(st, cur_oi)
        for r in rows:
            r["oi_chg"] = chg.get(r["instId"])
        st["oi"] = {"t": int(time.time()), "map": cur_oi}
        st["flow"] = {"t": int(time.time()), "majors": F.market(api)}
        save_state(st)
        got = sum(1 for r in rows if r.get("oi_chg") is not None)
        log(f"订单流：持仓量覆盖 {len(cur_oi)} 个合约，{got} 个能算出变化率")
    except Exception as e:
        log(f"  订单流取数失败: {type(e).__name__}: {e}")
    ranked = []
    for r in rows:
        sig, kind, parts, _ = conditions(r, cfg)
        ranked.append((len(parts) + (0.5 if kind == "trend" else 0), r, sig, kind, parts))
    ranked.sort(key=lambda x: -x[0])
    log("条件数前 6（数字=同时成立的条件个数）：")
    for _sc, r, sig, kind, parts in ranked[:6]:
        log(f"  {r['instId']:20} {r['price']:>13,.4f} "
            f"score {r['score']:+6.2f} ATR {r['atr']/r['price']:5.2%} ADX {r.get('adx',0):4.0f} "
            f"{('→ 多[' + kind + ']') if sig>0 else (('→ 空[' + kind + ']') if sig<0 else '→ 无')} "
            f"{len(parts)}个:{'/'.join(parts)}")

    # 0a) 杠杆超过新上限的仓位 → 先把杠杆降到 lev_max（不砍仓位，只降风险）
    for iid, p in list(pos.items()):
        lv = p.get("lever") or 0
        if lv > cfg["lev_max"]:
            log(f"  {iid:20} 当前 {lv:g}x > 上限 {cfg['lev_max']}x → 降到 {cfg['lev_max']}x")
            if send:
                try:
                    api.set_leverage(iid, cfg["lev_max"], "cross")
                    p["lever"] = float(cfg["lev_max"])
                except OkxError as e:
                    log(f"    降杠杆失败: {e}")
        elif lv and lv < cfg["lev_min"]:
            log(f"  {iid:20} 当前 {lv:g}x < 下限 {cfg['lev_min']}x → 平仓重建")
            if send:
                try:
                    api.close_position(iid, pos_side=p.get("side") if HEDGE["on"] else None)
                    mark_closed(iid)
                    pos.pop(iid, None)
                except OkxError as e:
                    log(f"    平仓失败: {e}")

    # 0b) 池子变化不再强制平仓：老仓位只按信号/止盈止损出场

    try:
        ensure_tpsl(api, pos, {r["instId"]: r["meta"] for r in rows}, send)
    except Exception as e:
        log(f"止盈止损巡检异常: {type(e).__name__}: {e}")

    # 0) 仓位管理：保本止损
    try:
        sync_exits(api, rows, pos, send)
    except Exception as e:
        log(f"止盈止损同步失败: {type(e).__name__}: {e}")

    def kind_of(iid):
        return (load_state().get("pos", {}).get(iid, {}) or {}).get("kind", "trend")

    # 1) 已有仓位：只有【4H 综合分明确反向】且持够最短时间才平。
    #    用 conditions() 会有个致命问题：它含 15m 反转分，5 分钟就翻一次脸，
    #    结果仓位刚开 5 分钟就被判「方向反转」平掉，然后立刻又开回去，来回亏手续费。
    held = load_state().get("pos", {}) or {}
    for iid, p in list(pos.items()):
        row = next((r for r in rows if r["instId"] == iid), None)
        if row is None:
            continue
        tsig = signal_of(row["score"], cfg)
        held_min = (time.time() - float((held.get(iid) or {}).get("t") or 0)) / 60
        rev = float(row.get("rev", 0.0))
        if HEDGE["on"] and p.get("side") in ("long", "short"):
            cur = 1 if p["side"] == "long" else -1
        else:
            cur = 1 if p["pos"] > 0 else -1
        why = ""
        if tsig == -cur and held_min >= cfg["min_hold_min"]:
            why = f"4H 方向反转 {tsig:+d}（已持 {held_min:.0f} 分钟）"
        elif tsig == -cur:
            log(f"  {iid:20} 方向反了但只持了 {held_min:.0f} 分钟 < "
                f"{cfg['min_hold_min']}，先不动")
        elif kind_of(iid) == "rev" and rev * cur <= -0.80:
            # 只对反转单做「极端反向就撤」，顺势单不因为超买超卖提前下车
            why = f"反转单走到极端 {rev:+.2f}"
        if why:
            log(f"  {iid:20} {why} → 平掉 {cur:+d}")
            if send:
                api.close_position(iid, pos_side=p.get("side") if HEDGE["on"] else None)
                mark_closed(iid)
                pos.pop(iid, None)

    if st.get("halted"):
        return

    # 1.5) 大盘状态：全市场一起涨/一起跌时，不许逆着做
    rets = [r.get("ret24", 0.0) for r in rows if r.get("ret24") is not None]
    avg24 = sum(rets) / len(rets) if rets else 0.0
    up_ratio = (sum(1 for x in rets if x > 0) / len(rets)) if rets else 0.5
    regime = "中性"
    if avg24 >= 0.025 and up_ratio >= 0.65:
        regime = "普涨"
    elif avg24 <= -0.025 and up_ratio <= 0.35:
        regime = "普跌"
    log(f"大盘：24h 平均 {avg24:+.2%}，上涨占比 {up_ratio:.0%} → {regime}")
    if regime == "普涨":
        log("  普涨行情 → 本轮不开新空单（逆势做空是被反弹打爆的主因）")
    elif regime == "普跌":
        log("  普跌行情 → 本轮不开新多单")

    # 拥挤度护栏：散户挤着做多 + 主力持仓偏空 + 主动卖出占优 = 拉高派发的典型结构。
    # 三个条件必须同时极端才触发，平时不影响开仓。
    crowded = []
    for ccy, v in ((st.get("flow") or {}).get("majors") or {}).items():
        ls = v.get("ls_acct")
        tp = v.get("top_pos")
        net = (v.get("taker") or {}).get("net")
        if ls is not None and tp is not None and net is not None \
                and float(ls) >= 2.5 and float(tp) < 0.95 and float(net) < -0.15:
            crowded.append(f"{ccy}(多{float(ls):.2f}/主力{float(tp):.2f}/净卖{float(net):.0%})")
    if crowded:
        log(f"  拥挤度警报：{' '.join(crowded)} → 本轮不开新多单")

    # ===== 15m 多指标共振模式：走独立的一套开平仓逻辑 =====
    if cfg.get("entry_mode") == "m15":
        import m15_live
        res = m15_live.trade(api, cfg, send, log=log)
        st2 = load_state()
        st2["last_scan"] = {"t": int(time.time()), "coins": len(rows),
                            "regime": regime, "avg24": round(avg24, 4),
                            "cands": res.get("opened", 0), "skips": {},
                            "slots": res.get("slots", 0), "mode": "m15",
                            "min_hits": int((cfg.get("m15") or {}).get("need", 6)),
                            "halt_entries": False}
        save_state(st2)
        return

    # ===== EMA 趋势模式：走独立的一套开平仓逻辑 =====
    if cfg.get("entry_mode") == "ema_trend":
        import ema_live
        res = ema_live.trade(api, rows, cfg, send, log=log)
        st2 = load_state()
        st2["last_scan"] = {"t": int(time.time()), "coins": len(rows),
                            "regime": regime, "avg24": round(avg24, 4),
                            "cands": res.get("opened", 0), "skips": {},
                            "slots": res.get("slots", 0), "mode": "ema_trend",
                            "min_hits": 0, "halt_entries": False}
        save_state(st2)
        return

    # 2) 开新仓：顺势优先，趋势中性时才做反转单（仓位打折）
    cands = []
    skip_cnt = {}
    for row in rows:
        if row["instId"] in pos:
            continue
        sig, kind, parts, _ = conditions(row, cfg)
        if sig == 0:
            continue
        # 大盘状态过滤：普涨不追空、普跌不追多（逆着全市场方向做是今天亏钱的主因）
        if regime == "普涨" and sig < 0:
            skip_cnt["普涨不做空"] = skip_cnt.get("普涨不做空", 0) + 1
            continue
        if regime == "普跌" and sig > 0:
            skip_cnt["普跌不做多"] = skip_cnt.get("普跌不做多", 0) + 1
            continue
        if crowded and sig > 0:
            skip_cnt["资金流拥挤不做多"] = skip_cnt.get("资金流拥挤不做多", 0) + 1
            continue
        # 1H 动量反向时只降级不加否决——它已经是条件之一，数够 3 个就能开
        if cfg["require_1h_confirm"] and sig * row.get("smomo", 0.0) <= 0:
            log(f"  {row['instId']:20} 15m 动量 {row.get('smomo',0):+.2%} 反向，按 7 折处理")
        # 波动太大时止损必被扫
        cool = float(cfg.get("reentry_cool_min", 45)) * 60
        gone = float(st.get("closed", {}).get(row["instId"], 0))
        if gone and time.time() - gone < cool:
            log(f"  {row['instId']:20} 跳过：{(time.time()-gone)/60:.0f} 分钟前刚平过，冷却中")
            skip_cnt["冷却中"] = skip_cnt.get("冷却中", 0) + 1
            continue
        atr_pct = row["atr"] / row["price"]
        if atr_pct > cfg["max_atr_pct"]:
            log(f"  {row['instId']:20} 跳过：ATR {atr_pct:.1%} 超过 {cfg['max_atr_pct']:.0%}")
            skip_cnt["波动过大"] = skip_cnt.get("波动过大", 0) + 1
            continue
        row["sig"], row["kind"] = sig, kind
        row["parts"] = list(parts)
        hits = len(parts)
        row["hits"] = hits
        if kind == "rev":
            row["size_mult"] = cfg["rev_size_mult"]
        else:
            row["size_mult"] = 1.0 if hits >= 4 else 0.7
        if sig * row.get("smomo", 0.0) <= 0:
            row["size_mult"] *= 0.7
        rev = float(row.get("rev", 0.0))
        if kind == "rev":
            rank = abs(rev)
        else:
            align = -1.0 if rev * sig < 0 else 1.0
            rank = hits + 0.3 * abs(rev) * align
        cands.append((rank, row, sig, kind))
    # 顺势单永远排在反转单前面
    cands.sort(key=lambda x: (x[3] != "trend", -x[0]))

    # 已有持仓的名义敞口
    gross = 0.0
    for iid, p in pos.items():
        row = next((r for r in rows if r["instId"] == iid), None)
        if row:
            gross += abs(p["pos"]) * row["meta"]["ctVal"] * row["price"]
    cap_mult = cfg["max_gross_hi"] if cfg["lev_mode"] == "max" else cfg["max_gross"]
    gross_cap = equity * cap_mult
    log(f"已有名义敞口 {gross:,.2f} / 上限 {gross_cap:,.2f} U")

    if cfg.get("halt_entries"):
        log(f"开仓闸门关闭（halt_entries）：本轮 {len(cands)} 个候选全部不执行，只做仓位管理")
        cands = []

    slots = cfg["max_pos"] - len(pos)
    log(f"候选 {len(cands)} 个，可用名额 {max(0, slots)} 个")

    for _, row, sig, kind in cands:
        if slots <= 0:
            break
        t, why = plan_trade(row, equity, cfg, gross)
        if t is None:
            log(f"  {row['instId']:20} 跳过：{why}")
            skip_cnt[str(why)[:12]] = skip_cnt.get(str(why)[:12], 0) + 1
            continue
        if gross + t["notional"] > gross_cap:
            log(f"  {row['instId']:20} 跳过：总敞口超上限 "
                f"({gross+t['notional']:,.1f} > {gross_cap:,.1f} U)")
            continue
        log(f"  {row['instId']:20} {row['price']:>13,.4f} {'多' if sig>0 else '空'} "
            f"[{'反转' if kind=='rev' else '顺势'}] "
            f"{t['sz']:g} 张 {t['lev']}x 名义 {t['notional']:,.2f} "
            f"保证金 {t['margin']:,.2f} TP {t['tp']:,.6g}({t.get('tp_roi',0):.0%}) "
            f"SL {t['sl']:,.6g}({t.get('sl_roi',0):.0%})")
        if send:
            try:
                open_position(api, row, t, cfg)
            except OkxError as e:
                log(f"    下单失败: {e}")
                continue
        gross += t["notional"]
        slots -= 1
    # 信号诊断：每个币算出来几个条件、卡在哪一环，写进 state 给外部看。
    # 以前这些只打在 Actions 日志里，而日志要等这段监控跑完才出得来。
    diag = []
    try:
        for row in rows:
            sig, kind, parts, _ = conditions(row, cfg)
            hits = len(parts)
            atr_pct_r = (float(row["atr"]) / row["price"]) if row["price"] else 0.0
            gone_r = float((st.get("closed") or {}).get(row["instId"], 0))
            cool_r = float(cfg.get("reentry_cool_min", 45)) * 60
            if row["instId"] in pos:
                why = "已持仓"
            elif sig == 0:
                why = f"条件不足 {hits}/{cfg['min_hits']}"
            elif regime == "普涨" and sig < 0:
                why = "普涨不做空"
            elif regime == "普跌" and sig > 0:
                why = "普跌不做多"
            elif crowded and sig > 0:
                why = "资金流拥挤"
            elif gone_r and time.time() - gone_r < cool_r:
                why = f"冷却 {max(0, (cool_r - (time.time() - gone_r)) / 60):.0f}分"
            elif atr_pct_r > cfg["max_atr_pct"]:
                why = f"波动过大 {atr_pct_r:.0%}"
            elif slots <= 0:
                why = "名额已满"
            else:
                why = "候选中"
            diag.append({
                "inst": row["instId"],
                "score": round(float(row.get("score", 0.0)), 3),
                "hits": hits, "need": cfg["min_hits"],
                "dir": "多" if sig > 0 else ("空" if sig < 0 else "无"),
                "kind": kind, "parts": parts,
                "atr": round(float(row["atr"]) / row["price"], 4) if row["price"] else None,
                "adx": round(float(row.get("adx", 0.0)) or 0.0, 0),
                "ret24": round(float(row.get("ret24") or 0.0), 4),
                "oi1h": round(float(row["oi_chg"]), 4)
                        if row.get("oi_chg") is not None else None,
                "why": why})
        diag.sort(key=lambda x: (-x["hits"], -abs(x["score"])))
    except Exception as e:
        log(f"  信号诊断生成失败: {type(e).__name__}")

    st = load_state()          # 重新读：期间 open_position 可能写了 pos/maker_skip
    st["last_scan"] = {"t": int(time.time()), "coins": len(rows),
                       "regime": regime, "avg24": round(avg24, 4),
                       "cands": len(cands), "skips": skip_cnt,
                       "slots": max(0, slots), "mode": cfg["mode"],
                       "min_hits": cfg["min_hits"],
                       "halt_entries": bool(cfg.get("halt_entries"))}
    st["scan_top"] = diag[:8]
    save_state(st)
    if not send:
        log("DRY-RUN：以上是计划，没有下单")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只看信号不下单（默认）")
    ap.add_argument("--send", action="store_true", help="真的下单")
    ap.add_argument("--confirm-live", action="store_true", help="实盘二次确认")
    ap.add_argument("--demo", action="store_true", help="模拟盘")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--mode", choices=["multi", "trend", "breakout", "meanrev"],
                    help="信号模式，默认用配置里的")
    ap.add_argument("--lev-mode", choices=["atr", "max"],
                    help="atr=按波动率 | max=拉满上限")
    ap.add_argument("--pretend-equity", type=float, default=0.0)
    ap.add_argument("--min-sizes", action="store_true")
    ap.add_argument("--order-test", action="store_true",
                    help="下单权限自检：挂一张远离市价的 post_only 单再撤掉（模拟盘用）")
    ap.add_argument("--close-all", action="store_true", help="平掉全部仓位后退出")
    ap.add_argument("--pool", action="store_true", help="打印当前币种池后退出")
    ap.add_argument("--fills", action="store_true", help="打印最近成交后退出")
    ap.add_argument("--orders", action="store_true", help="打印最近订单后退出")
    ap.add_argument("--fix-tpsl", action="store_true", help="检查并补挂止盈止损")
    ap.add_argument("--reset-tpsl", action="store_true",
                    help="把杠杆降到上限并按新规则重挂全部止盈止损")
    ap.add_argument("--positions", action="store_true", help="打印持仓明细和强平距离")
    ap.add_argument("--fees", action="store_true", help="统计最近 3 天手续费")
    ap.add_argument("--close-shorts", action="store_true", help="平掉所有空单后退出")
    ap.add_argument("--flow", action="store_true", help="探测订单流数据源（OI/多空比/主动买卖）")
    ap.add_argument("--plugins", action="store_true", help="列出已启用的插件和各自参数")
    ap.add_argument("--ai-check", action="store_true",
                    help="跑一次 AI 价格行为分析并打印结果（只读，不下单；需要 DEEPSEEK_API_KEY）")
    args = ap.parse_args()

    if args.mode:
        CFG["mode"] = args.mode
    if args.lev_mode:
        CFG["lev_mode"] = args.lev_mode
    if args.check:
        args.send = False
    if args.send and not args.demo and not args.confirm_live:
        log("实盘下单必须同时加 --confirm-live")
        return 2

    api = Okx(demo=args.demo)
    b = P.load(CFG, api, log)

    if args.ai_check:
        p = P.get("aipa")
        if p is None:
            log("aipa 插件没启用（看 CFG.plugins.enabled）")
            return 1
        pos = current_positions(api)
        if not pos:
            log("当前没有持仓，AI 没什么可分析的")
            return 0
        log(f"AI 分析 {len(pos)} 个持仓（只读，不下单）…")
        res = p._run(api, pos, load_state(), p.cfg)
        log("AI 结果：" + json.dumps(res, ensure_ascii=False))
        return 0 if res.get("ok") else 1

    if args.plugins:
        import json as _json
        log(f"已启用插件 {len(b.plugins)} 个：")
        for pl in b.plugins:
            log(f"  {pl.name:<9} v{pl.version:<4} order {pl.order:<3} {pl.desc}")
            log(f"    参数 {_json.dumps(pl.cfg, ensure_ascii=False)}")
        log(f"总线配置 {_json.dumps({k: b.cfg[k] for k in ('enabled',)}, ensure_ascii=False)}")
        return 0

    if args.close_all:
        cfgs = api.private("GET", "/api/v5/account/config")
        HEDGE["on"] = bool(cfgs) and cfgs[0].get("posMode") == "long_short_mode"
        pos = current_positions(api)
        log(f"待平仓 {len(pos)} 个")
        for iid, p in pos.items():
            try:
                api.close_position(iid, pos_side=p.get("side") if HEDGE["on"] else None)
                log(f"  已平 {iid} {p.get('side','')}")
            except OkxError as e:
                log(f"  平仓失败 {iid}: {e}")
        log("完成")
        return 0

    if args.close_shorts:
        pos = current_positions(api)
        n = 0
        for iid, p in list(pos.items()):
            if p["side"] == "short" or p["pos"] < 0:
                log(f"  平空 {iid} 浮盈 {p.get('upl', 0):+.3f}")
                try:
                    api.close_position(
                        iid, pos_side=p.get("side") if p.get("side") in ("long", "short") else None)
                    mark_closed(iid)
                    n += 1
                except OkxError as e:
                    log(f"    失败: {e}")
        log(f"已平 {n} 个空单")
        return 0

    if args.fees:
        rows = []
        for d in range(3):
            try:
                part = api.private("GET", "/api/v5/trade/fills-history",
                                   {"instType": "SWAP", "limit": "100",
                                    "begin": str(int((time.time() - (d + 1) * 86400) * 1000)),
                                    "end": str(int((time.time() - d * 86400) * 1000))})
                rows += part or []
            except OkxError as e:
                log(f"取成交失败: {e}")
        tot = sum(float(r.get("fee") or 0) for r in rows)
        gross = sum(abs(float(r.get("fillSz") or 0) * float(r.get("fillPx") or 0)) for r in rows)
        log(f"近 3 天成交 {len(rows)} 笔，名义合计 {gross:,.1f}U，手续费 {tot:+,.4f}U")
        by_day = {}
        for r in rows:
            d = datetime.fromtimestamp(int(r.get("ts", 0)) / 1000, timezone.utc).strftime("%m-%d")
            by_day[d] = by_day.get(d, 0.0) + float(r.get("fee") or 0)
        for d in sorted(by_day):
            log(f"  {d}  手续费 {by_day[d]:+.4f} U")
        return 0

    if args.flow:
        import flow as F
        log("订单流数据源探测：")
        F.probe(api, log=log)
        log("单合约快照 BTC：")
        log(f"  {F.snapshot(api, 'BTC-USDT-SWAP')}")
        return 0

    if args.positions:
        try:
            eq = api.balance_usdt()
            log(f"权益 {eq:,.4f} USDT（交易账户；入金后若为 0 说明钱在资金账户，需划转）")
        except Exception as e:
            log(f"读权益失败 {type(e).__name__}: {e}")
        show_positions(api)
        return 0

    if args.reset_tpsl:
        cfgs = api.private("GET", "/api/v5/account/config")
        HEDGE["on"] = bool(cfgs) and cfgs[0].get("posMode") == "long_short_mode"
        meta = U.swap_meta(api)
        pos = current_positions(api)
        log(f"持仓 {len(pos)} 个 → 降杠杆 + 重挂止盈止损")
        reset_tpsl(api, pos, meta, send=True, verbose=True)
        return 0

    if args.fix_tpsl:
        cfgs = api.private("GET", "/api/v5/account/config")
        HEDGE["on"] = bool(cfgs) and cfgs[0].get("posMode") == "long_short_mode"
        meta = U.swap_meta(api)
        pos = current_positions(api)
        log(f"持仓 {len(pos)} 个")
        ensure_tpsl(api, pos, meta, send=True, verbose=True)
        return 0

    if args.orders:
        rows = api.private("GET", "/api/v5/trade/orders-history",
                           {"instType": "SWAP", "limit": "30"})
        log(f"最近 {len(rows)} 笔订单")
        for r in rows:
            ts = datetime.fromtimestamp(int(r.get("cTime", 0)) / 1000, timezone.utc)
            log(f"  {ts:%m-%d %H:%M:%S} {r.get('instId',''):20} {r.get('side',''):5}"
                f" {r.get('posSide',''):5} sz={r.get('sz',''):>8} st={r.get('state',''):9}"
                f" code={r.get('code','')} msg={r.get('msg','')}")
        return 0

    if args.fills:
        rows = api.private("GET", "/api/v5/trade/fills",
                           {"instType": "SWAP", "limit": "40"})
        log(f"最近 {len(rows)} 笔成交")
        for r in rows:
            ts = datetime.fromtimestamp(int(r.get("ts", 0)) / 1000, timezone.utc)
            sz = r.get("fillSz") or r.get("sz") or "?"
            px = r.get("fillPx") or r.get("px") or "?"
            log(f"  {ts:%m-%d %H:%M:%S} {r.get('instId',''):20} {r.get('side',''):5}"
                f" {r.get('posSide',''):5} sz={sz:>10} px={px:>12}"
                f" fee={r.get('fee','')}")
        return 0

    if args.pool:
        picked, meta, dropped = U.pick_pool(api, CFG["n_major"], CFG["n_alt"], CFG["allow"],
                                            well_known=bool(CFG.get("well_known_only")))
        log(f"池内 {len(picked)} 个  过滤掉：{dropped}")
        for i, r in enumerate(picked, 1):
            kind = "主流" if U.is_major(r["instId"]) else (
                "商品" if U.classify(r["instId"]) == "commodity" else "山寨")
            log(f"  {i:2d}. {r['instId']:20} {kind} 24h {r['quote_vol']/1e6:>9,.0f}M  {r['price']:>13,.6g}")
        return 0

    if args.order_test:
        # 只验「能不能下单 / 有没有交易权限」，不产生任何成交：
        # 买单挂在买一价下方 10%，post_only 不会成交，挂上后立刻撤。
        iid = "BTC-USDT-SWAP"
        meta = U.swap_meta(api)
        if iid not in meta:
            log(f"{iid} 不在合约列表里（模拟盘可能不提供），换一个")
            iid = next(iter(meta)) if meta else ""
        if not iid:
            log("没有任何合约，无法自检")
            return 2
        m = meta[iid]
        tk = api.public("/api/v5/market/ticker", {"instId": iid})
        bid = float((tk[0] if tk else {}).get("bidPx") or 0)
        if bid <= 0:
            log("拿不到买一价，无法自检")
            return 2
        px = round(bid * 0.90, 8)
        sz = m["minSz"]
        log(f"下单自检 {iid}：post_only 买 {sz:g} 张 @ {px}（买一 {bid}，故意挂远）")
        body = {"instId": iid, "tdMode": "cross", "side": "buy",
                "ordType": "post_only", "sz": fs(sz), "px": fs(px)}
        # 双向(对冲)模式下 posSide 必填，不带会 51000 Parameter posSide error
        try:
            cfgs = api.private("GET", "/api/v5/account/config")
            hedge = bool(cfgs) and cfgs[0].get("posMode") == "long_short_mode"
            log(f"  账户模式 posMode={cfgs[0].get('posMode') if cfgs else '?'}"
                f" acctLv={cfgs[0].get('acctLv') if cfgs else '?'}")
        except OkxError as e:
            log(f"  读账户配置失败: {e}")
            hedge = False
        if hedge:
            body["posSide"] = "long"
        try:
            r = api.private("POST", "/api/v5/trade/order", body=body)
            oid = (r[0] or {}).get("ordId") if r else None
            log(f"  下单成功 ordId={oid}（模拟盘：{api.demo}）")
            if oid:
                api.private("POST", "/api/v5/trade/cancel-order",
                            body={"instId": iid, "ordId": oid})
                log("  已撤单，未产生成交")
        except OkxError as e:
            log(f"  下单失败 {e} ← 如果 code=50113/51008，说明 API Key 没有交易权限或账户等级不够")
            return 1
        return 0

    if args.min_sizes:
        picked, meta, _ = U.universe(api, CFG["top_n"], CFG["allow"],
                                     well_known=bool(CFG.get("well_known_only")))
        rows = sorted(
            (meta[r["instId"]]["minSz"] * meta[r["instId"]]["ctVal"] * r["price"],
             r["instId"]) for r in picked)
        for mn, iid in rows[:12]:
            print(f"{iid:22}{mn:>10,.2f} USDT")
        print(f"中位数 {rows[len(rows)//2][0]:.2f}  最大 {rows[-1][0]:.2f} USDT")
        return 0

    if CFG.get("entry_mode") == "m15":
        m = CFG.get("m15") or {}
        log(f"信号源 = 15m 多指标共振（{m.get('need', 6)}/7 指标同向，4H 对齐，"
            f"UTC{m.get('hours', (12, 22))[0]}-{m.get('hours', (12, 22))[1]} 交易）| "
            f"杠杆 {m.get('lev_min', 30)}-{m.get('lev_max', 75)}x | "
            f"止损 {m.get('sl_mult', 2.5)}ATR（夹在 {m.get('sl_lo', 0.004):.1%}-"
            f"{m.get('sl_hi', 0.012):.1%}）| 止盈 {m.get('tp_r', 3.0)}R | "
            f"持满 {m.get('hold_bars', 96) * 15 / 60:.0f} 小时时间止损")
    if CFG.get("entry_mode") == "ema_trend":
        log(f"信号源 = EMA{CFG.get('ema_lev')}x 趋势（4H EMA48/144 交叉，持 "
            f"{CFG.get('ema_hold_h')}h），每仓名义 = 权益 × "
            f"{CFG.get('ema_notional_pct'):.2f}")
    log(f"启动 {('模拟盘' if api.demo else '实盘')} / "
        f"{'真实下单' if args.send else 'DRY-RUN'} / 前{CFG['top_n']}币 / "
        f"每单{CFG['margin_pct']:.0%}保证金 / 杠杆{CFG['lev_min']}-{CFG['lev_max']}自适应 / "
        f"最多{CFG['max_pos']}仓 / 模式 {CFG['mode']} / 杠杆{CFG['lev_mode']} / "
        f"止损{CFG['sl_roi_min']:.0%}-{CFG['sl_roi_max']:.0%}/止盈"
        f"{CFG['tp_roi_min']:.0%}-{CFG['tp_roi_max']:.0%}保证金 / "
        f"至少{CFG['min_hits']}个条件")

    while True:
        try:
            if os.path.exists(STOP_FILE):
                log(f"{STOP_FILE} 存在，停止")
                return 0
            run_once(api, CFG, args.send,
                     pretend=args.pretend_equity if not args.send else 0.0)
        except OkxError as e:
            log(f"OKX 报错: {e}")
            if str(e.code) in {"50111", "50113", "50102", "50101"}:
                return 1
        except Exception as e:
            import traceback
            log(f"异常 {type(e).__name__}: {e}")
            for line in traceback.format_exc().strip().splitlines()[-6:]:
                log(f"    {line}")
            return 1
        if not args.loop:
            P.emit("exit", reason="done")
            return 0
        now = time.time()
        if CFG.get("entry_mode") == "m15":
            step = 900.0                       # 15m 模式必须对齐 15 分钟
        else:
            step = BAR_SEC
        nxt = (now // step + 1) * step
        time.sleep(max(5, nxt - now + 8))


if __name__ == "__main__":
    raise SystemExit(main())
