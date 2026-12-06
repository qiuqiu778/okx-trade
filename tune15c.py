"""第三版：4H 定方向，15m 只挑入场点——验证 15m 触发是否值得。

前面两版已经证明：15m 单独做信号没有可测边际（每天 200-600 个信号，
超额 0.003%–0.023%，低于 0.1% 的手续费）。
这一版换成「4H 出方向 + 15m 触发入场」，看 15m 触发能不能改善入场价。
"""
import numpy as np
import pandas as pd

from tune15 import load, feats, SYMS

P15 = dict(ema_f=20, ema_s=60, ema_l=120, roc_n=12, don_n=30,
           adx_n=14, vol_f=20, vol_s=60, st_f=8, st_s=24, st_roc=8, rsi_n=14)
P4 = dict(ema_f=48, ema_s=144, ema_l=200, roc_n=24, don_n=55,
          adx_n=14, vol_f=20, vol_s=60, st_f=12, st_s=48, st_roc=12, rsi_n=14)


def main():
    raw = {s: load(s) for s in SYMS}
    out = {}
    for s in SYMS:
        d4 = raw[s].resample("4h").agg({"o": "first", "h": "max", "l": "min",
                                        "c": "last", "v": "sum"}).dropna()
        f4 = feats(d4, P4).reindex(raw[s].index, method="ffill")
        f15 = feats(raw[s], P15)
        out[s] = (f4, f15)
    btc4 = out["BTCUSDT"][0]["ret30"]
    btc15 = out["BTCUSDT"][1]["ret30"]

    rows = []
    for s in SYMS:
        f4, f15 = out[s]
        c = f15["price"]
        # 4H 条件（大势 / 动量 / 结构 / 量能 / 相对强度 / 确认）
        cond4 = [(f4["trend"] > 0), (f4["momentum"] > 0), (f4["structure"] > 0),
                 (f4["volume"] > 0), ((f4["ret30"] - btc4) > 0),
                 ((f4["smomo"] + 0.5 * f4["strend"]) > 0)]
        lh = sum(x.astype(int) for x in cond4)
        sh = sum((~x).astype(int) for x in cond4)
        long_ok = (lh >= 3) & (f4["trend"] > 0)
        short_ok = (sh >= 3) & (f4["trend"] < 0)
        # 15m 触发
        ema20 = c.ewm(span=20, adjust=False).mean()
        cross_up = (c > ema20) & (c.shift(1) <= ema20.shift(1))
        cross_dn = (c < ema20) & (c.shift(1) >= ema20.shift(1))
        hi20 = f15["price"].rolling(20).max().shift(1)
        lo20 = f15["price"].rolling(20).min().shift(1)
        trig_long = (f15["smomo"] > 0) | cross_up | (c > hi20)
        trig_short = (f15["smomo"] < 0) | cross_dn | (c < lo20)
        for h, lab in ((8, "2h"), (16, "4h"), (32, "8h")):
            fwd = c.shift(-h) / c - 1
            L0 = long_ok & (fwd.notna())
            S0 = short_ok & (fwd.notna())
            L1 = L0 & trig_long
            S1 = S0 & trig_short
            base = fwd.mean()
            rows.append({
                "sym": s, "h": lab, "base": base,
                "无触发_多": fwd[L0].mean(), "无触发_空": -fwd[S0].mean(),
                "有触发_多": fwd[L1].mean(), "有触发_空": -fwd[S1].mean(),
                "n_L0": int(L0.sum()), "n_L1": int(L1.sum()),
                "n_S0": int(S0.sum()), "n_S1": int(S1.sum()),
            })
    df = pd.DataFrame(rows)
    print(f"{'地平线':6s} {'基准':>8s} {'4H多(无触发)':>13s} {'4H多+15m':>10s} "
          f"{'4H空(无触发)':>13s} {'4H空+15m':>10s} {'样本L0/L1':>12s}")
    for lab in ("2h", "4h", "8h"):
        d = df[df.h == lab]
        base = d.base.mean()
        print(f"{lab:6s} {base:+8.3%} {d['无触发_多'].mean():+13.3%} "
              f"{d['有触发_多'].mean():+10.3%} {d['无触发_空'].mean():+13.3%} "
              f"{d['有触发_空'].mean():+10.3%} "
              f"{(d.n_L0.sum(), d.n_L1.sum())}")


if __name__ == "__main__":
    main()
