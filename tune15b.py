"""15 分钟信号第二版：加严格门槛再验证。

第一版结论：条件数 >=3 在 15m 上几乎每根 K 线都成立（每天 600+ 个信号），
等于没有筛选，超额收益 ±0.005%，远低于手续费。这一版测：
  * 提高条件数门槛（5/7、6/7）
  * 要求 4H 大势必须同向
  * 要求 15m 自身趋势必须同向
"""
import numpy as np
import pandas as pd

from tune15 import load, feats, SYMS

P = dict(ema_f=20, ema_s=60, ema_l=120, roc_n=12, don_n=30,
         adx_n=14, vol_f=20, vol_s=60, st_f=8, st_s=24, st_roc=8, rsi_n=14)
P4 = dict(ema_f=48, ema_s=144, ema_l=200, roc_n=24, don_n=55,
          adx_n=14, vol_f=20, vol_s=60, st_f=12, st_s=48, st_roc=12, rsi_n=14)


def main():
    raw = {s: load(s) for s in SYMS}
    f15 = {}
    for s in SYMS:
        f15[s] = feats(raw[s], P)
    btc_ret = f15["BTCUSDT"]["ret30"]
    for s in SYMS:
        f15[s]["rs"] = f15[s]["ret30"] - btc_ret
    # 4H 大势：把 15m 重采样回 4H 再算，然后对齐到 15m 时间轴
    for s in SYMS:
        d4 = raw[s].resample("4h").agg({"o": "first", "h": "max", "l": "min",
                                        "c": "last", "v": "sum"}).dropna()
        t4 = feats(d4, P4)["trend"].reindex(raw[s].index, method="ffill")
        f15[s]["trend4h"] = t4

    print(f"{'条件':38s} {'信号/天':>8s} {'1h超额':>9s} {'2h超额':>9s} {'4h超额':>9s}")
    for label, need_trend, min_hits in [
        ("条件>=5 + 4H大势同向", True, 5),
        ("条件>=5 + 4H大势 + 15m趋势", True, 5),
        ("条件>=6 + 4H大势同向", True, 6),
        ("条件>=6 + 4H大势 + 15m趋势", True, 6),
        ("条件>=5 不要求大势", False, 5),
    ]:
        res = {1: [], 2: [], 4: []}
        nsig = 0
        total_bars = 0
        for s in SYMS:
            f = f15[s]
            total_bars += len(f)
            conds_long = [(f["trend4h"] > 0), (f["trend"] > 0), (f["momentum"] > 0),
                          (f["structure"] > 0), (f["rs"] > 0), (f["smomo"] > 0), (f["volume"] > 0)]
            lh = sum(c.astype(int) for c in conds_long)
            sh = sum((~c).astype(int) for c in conds_long)
            if need_trend:
                lok = lh >= min_hits
                sok = sh >= min_hits
            else:
                lok = (lh >= min_hits)
                sok = (sh >= min_hits)
            if min_hits >= 5:
                lok &= (f["momentum"] > 0)
                sok &= (f["momentum"] < 0)
            nsig += int(lok.sum() + sok.sum())
            c = f["price"]
            for h in res:
                fwd = c.shift(-4 * h) / c - 1
                res[h].append(pd.concat([fwd[lok].dropna(), (-fwd[sok]).dropna()]))
        n = sum(len(v) for v in res[1])
        if n < 100:
            print(f"{label:38s} 样本不足 n={n}")
            continue
        sig_day = n / (total_bars / 6 / 96)
        line = f"{label:38s} {sig_day:8.1f}"
        for h in (1, 2, 4):
            v = pd.concat(res[h])
            base = pd.concat([(f15[s]["price"].shift(-4 * h) / f15[s]["price"] - 1).dropna()
                              for s in SYMS]).mean()
            line += f" {(v.mean() - base):+8.3%}"
        print(line)


if __name__ == "__main__":
    main()
