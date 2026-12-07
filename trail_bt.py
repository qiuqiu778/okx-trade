"""只比较**出场规则**：固定 3R / 用户 ROI 阶梯 / 插件 hybrid / 插件 Chandelier。

复用 m15_lab2 的数据加载、指标和信号（同一批 12 币 15m），但入场固定成 live
现在这套（m15_sig.sl_tp_of 分档算出的 sl_pct / tp_pct / lev），只换出场：

  fixed      价格到 3R 止盈、止损不动（回测基线）
  tier       用户规则：ROI 到档位起点 → 每 +10% 上一档，只抬不降
  hybrid     插件 tier + 保本 0.5R + 1R 锁 1/3 峰值 + 3×ATR Chandelier
  chandelier 插件 tier + 只加 3×ATR Chandelier

用法：python3 trail_bt.py [币数]
"""
import sys
import time

import numpy as np

import m15_lab2 as L
import m15_sig as S
import trader as T
from plugins.trail import Trail

MC = T.CFG["m15"]


def _tier_start(lev):
    for t in MC["lev_tiers"]:
        if t["lo"] <= lev <= t["hi"]:
            return float(t["trail_start_roi"])
    return 0.35


def _tier_lock(roi, lev):
    start = _tier_start(lev)
    if roi < start:
        return None
    return start + np.floor((roi - start) / 0.10 + 1e-9) * 0.10


def simulate(f, side, exit_mode, plugin, rt=0.0009, partial=None):
    o, h, l, c = (f[k].values for k in ("o", "h", "l", "c"))
    ap = f["atr_pct"].values
    n = len(o)
    hold, cool = 96, 2
    trades = []
    i, free = 250, 250
    while i < n - 2:
        if i < free:
            i += 1
            continue
        s = int(side[i])
        if s == 0 or not np.isfinite(ap[i]) or ap[i] <= 0 or ap[i] > 0.03:
            i += 1
            continue
        j = i + 1
        p0 = o[j]
        if not np.isfinite(p0) or p0 <= 0:
            i += 1
            continue
        sl_pct, tp_pct, lev, _tier = S.sl_tp_of(ap[i], MC)
        R = p0 * sl_pct
        sl = p0 - s * R
        tp = p0 + s * tp_pct * p0
        tp_roi = tp_pct * lev
        best = p0
        hit, exit_p, bars = 0, None, 0
        part_done, part_net = False, 0.0
        part_px = p0 * (1 + s * sl_pct)          # 1R 对应的价格
        for k in range(j, min(j + hold, n)):
            bars = k - j + 1
            if s > 0:
                if l[k] <= sl:
                    hit, exit_p = -1, (o[k] if o[k] < sl else sl)
                    break
                if exit_mode == "fixed" and h[k] >= tp:
                    hit, exit_p = 1, (o[k] if o[k] > tp else tp)
                    break
                if partial and not part_done and h[k] >= part_px:
                    part_done = True
                    part_net = partial["frac"] * (s * (part_px / p0 - 1))
                best = max(best, h[k])
            else:
                if h[k] >= sl:
                    hit, exit_p = -1, (o[k] if o[k] > sl else sl)
                    break
                if exit_mode == "fixed" and l[k] <= tp:
                    hit, exit_p = 1, (o[k] if o[k] < tp else tp)
                    break
                if partial and not part_done and l[k] <= part_px:
                    part_done = True
                    part_net = partial["frac"] * (s * (part_px / p0 - 1))
                best = min(best, l[k])
            if exit_mode == "fixed":
                continue
            roi = (c[k] - p0) * s / p0 * lev
            lock = _tier_lock(max(roi, (best - p0) * s / p0 * lev), lev)
            if plugin is not None:
                extra = plugin.lock_roi(p0, c[k], best, s, lev, sl_pct, tp_pct, ap[i])
                if extra is not None and (lock is None or extra > lock):
                    lock = extra
            if lock is None:
                continue
            lock = min(lock, 0.85 * tp_roi)
            new_sl = p0 * (1 + s * lock / lev)
            if s * (new_sl - sl) > 0:
                sl = new_sl
        if exit_p is None:
            k = min(j + hold, n) - 1
            exit_p, hit, bars = c[k], 0, k - j + 1
        rem = 1.0 - (partial["frac"] if part_done else 0.0)
        net = part_net + rem * s * (exit_p / p0 - 1) - rt
        trades.append({"ts": f.index[j], "side": s, "net": net, "hit": hit,
                       "bars": bars, "lev": lev})
        free = j + bars + cool
        i = free
    return trades


def main():
    n_syms = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    t0 = time.time()
    data = {}
    for sym in L.SYMS[:n_syms]:
        df = L.load15(sym)
        if df is None or len(df) < 3000:
            continue
        data[sym] = (L.build(df), (df.index[-1] - df.index[0]).total_seconds() / 86400)
        print(f"{sym}: {len(df)} 根", flush=True)
    days = sum(d for _, d in data.values()) / max(len(data), 1)
    params = {"kind": "mom", "need": 6, "min_valid": 6, "adx_min": 12.0,
              "cool": 2, "hold": 96}
    modes = [("fixed", None),
             ("tier", None),
             ("tier+部分止盈", None),
             ("hybrid", Trail({"mode": "hybrid", "breakeven_r": 0.5,
                               "ratchet_from_r": 1.0, "ratchet_frac": 0.333,
                               "atr_mult": 3.0, "cap_tp_frac": 0.85})),
             ("chandelier", Trail({"mode": "chandelier", "atr_mult": 3.0,
                                   "cap_tp_frac": 0.85}))]
    print(f"\n{len(data)} 币，平均 {days:.0f} 天，入场固定 live 参数，只换出场\n", flush=True)
    print(f"{'出场':<11}{'笔数':>6}{'净均值':>9}{'胜率':>7}{'t':>6}"
          f"{'前半':>8}{'后半':>8}{'去最好5笔':>10}{'平均持仓h':>10}")
    for name, plugin in modes:
        allt = []
        part = {"frac": 0.5} if name == "tier+部分止盈" else None
        mode = "tier" if part else name
        for sym, (f, d) in data.items():
            sd = L.make_signals(f, "mom", params)
            allt += simulate(f, sd, mode, plugin, partial=part)
        m = L.stats(allt, days)
        if not m:
            print(f"{name:<11} 样本不足")
            continue
        print(f"{name:<11}{m['n']:>6d}{m['mean']*100:>8.3f}%{m['win']*100:>6.1f}%"
              f"{m['t']:>6.2f}{m['h1']*100:>7.3f}%{m['h2']*100:>7.3f}%"
              f"{m['ex5']*100:>9.3f}%{m['bars']*0.25:>9.1f}", flush=True)
    print(f"\n{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
