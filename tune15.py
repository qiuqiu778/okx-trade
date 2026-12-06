"""15 分钟信号参数适配验证：用 6 个月真实 15m 数据挑参数。

对比三套参数（原来的 4H 参数直接套 15m / 缩短一半 / 再缩短），
看「条件数 >= N」的信号在 1h、2h、4h 之后的表现，以及每天出多少个信号。
"""
import glob
import os

import numpy as np
import pandas as pd

SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "XRPUSDT", "BNBUSDT"]


def load(sym):
    p = f"data15/{sym}_15m.csv"
    df = pd.read_csv(p, header=None,
                     names=["ts", "o", "h", "l", "c", "v", "ct", "qv", "n", "tb", "tq", "ig"])
    df["t"] = pd.to_datetime(df["ts"].astype("int64"), unit="ms", utc=True)
    return df.set_index("t")[["o", "h", "l", "c", "v"]].astype(float)


def rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).rolling(n).mean()
    dn = (-d.clip(upper=0)).rolling(n).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def adx_series(df, n):
    h, l, c = df["h"], df["l"], df["c"]
    up, dn = h.diff(), -l.diff()
    plus = np.where((up > dn) & (up > 0), up, 0.0)
    minus = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(n).mean()
    pdi = 100 * pd.Series(plus, index=df.index).rolling(n).mean() / atr
    mdi = 100 * pd.Series(minus, index=df.index).rolling(n).mean() / atr
    dx = (abs(pdi - mdi) / (pdi + mdi).replace(0, np.nan)) * 100
    return dx.rolling(n).mean().fillna(0), tr.rolling(n).mean()


def feats(df, P):
    c, h, l, v = df["c"], df["h"], df["l"], df["v"]
    ef = c.ewm(span=P["ema_f"], adjust=False).mean()
    es = c.ewm(span=P["ema_s"], adjust=False).mean()
    el = c.ewm(span=P["ema_l"], adjust=False).mean()
    trend = (ef / es - 1) + (c / el - 1) * 0.5
    roc = c / c.shift(P["roc_n"]) - 1
    r = rsi(c, P["rsi_n"])
    momentum = roc + (r - 50) / 1000
    n = P["don_n"]
    hh = h.rolling(n).max().shift(1)
    ll = l.rolling(n).min().shift(1)
    structure = np.clip((c - ll) / (hh - ll), 0, 1) * 2 - 1
    adx, atr = adx_series(df, P["adx_n"])
    structure = structure * np.minimum(1.0, adx / 25.0)
    vol = np.log((v.rolling(P["vol_f"]).mean() + 1e-9) / (v.rolling(P["vol_s"]).mean() + 1e-9))
    ret30 = c / c.shift(P["roc_n"] * 2) - 1
    ef2 = c.ewm(span=P["st_f"], adjust=False).mean()
    es2 = c.ewm(span=P["st_s"], adjust=False).mean()
    strend = ef2 / es2 - 1
    smomo = c / c.shift(P["st_roc"]) - 1
    # 反转
    mid = c.rolling(20).mean()
    sd = c.rolling(20).std()
    stretch = (c - ef) / atr
    ext = np.clip(-(r - 50) / 22.0, -1, 1)
    st = np.clip(-stretch / 2.5, -1, 1)
    div = pd.Series(0.0, index=c.index)
    lo12 = l.rolling(12).min()
    hi12 = h.rolling(12).max()
    rmin = r.rolling(12).min().shift(1)
    rmax = r.rolling(12).max().shift(1)
    div = np.where((c <= lo12 + 1e-12) & (r >= rmin), 0.5,
                   np.where((c >= hi12 - 1e-12) & (r <= rmax), -0.5, 0.0))
    rev = 0.55 * ext + 0.30 * st + 0.15 * pd.Series(div, index=c.index)
    rev = rev.clip(-1, 1)
    return pd.DataFrame({"trend": trend, "momentum": momentum, "structure": structure,
                         "volume": vol, "ret30": ret30, "strend": strend, "smomo": smomo,
                         "rev": rev, "atr": atr, "price": c, "adx": adx})


VARIANTS = {
    "原参(48/144/200)": dict(ema_f=48, ema_s=144, ema_l=200, roc_n=24, don_n=55,
                             adx_n=14, vol_f=20, vol_s=60, st_f=12, st_s=48, st_roc=12, rsi_n=14),
    "中短(20/60/120)": dict(ema_f=20, ema_s=60, ema_l=120, roc_n=12, don_n=30,
                            adx_n=14, vol_f=20, vol_s=60, st_f=8, st_s=24, st_roc=8, rsi_n=14),
    "短(12/36/72)": dict(ema_f=12, ema_s=36, ema_l=72, roc_n=8, don_n=20,
                         adx_n=14, vol_f=20, vol_s=60, st_f=5, st_s=15, st_roc=6, rsi_n=14),
}


def main():
    raw = {s: load(s) for s in SYMS}
    idx = raw["BTCUSDT"].index
    for vname, P in VARIANTS.items():
        allf = {}
        for s in SYMS:
            f = feats(raw[s], P)
            f["sym"] = s
            allf[s] = f
        btc_ret = allf["BTCUSDT"]["ret30"]
        frames = []
        for s in SYMS:
            f = allf[s].copy()
            f["rs"] = f["ret30"] - btc_ret
            allf[s] = f
            frames.append(f)
        df = pd.concat(frames)
        # 4H 大势：用 15m 的 EMA 位置近似（同一份数据重采样到 4H 太慢，这里用长均线代替）
        print(f"\n=== {vname} ===")
        for horizon in (4, 8, 16):
            fwd = None
            stat = {}
            for s in SYMS:
                f = allf[s]
                c = f["price"]
                ret = (c.shift(-horizon) / c - 1)
                f["fwd"] = ret
                stat[s] = f
            base = np.nanmean(np.concatenate([stat[s]["fwd"].values for s in SYMS]))
            for min_hits in (2, 3, 4):
                longs, shorts = [], []
                for s in SYMS:
                    f = stat[s]
                    feats_cols = {"trend": f["trend"], "momentum": f["momentum"],
                                  "structure": f["structure"], "strength": f["rs"],
                                  "confirm": f["smomo"] + 0.5 * f["strend"],
                                  "volume": f["volume"]}
                    lh = sum((v > 0).astype(int) for v in feats_cols.values())
                    sh = sum((v < 0).astype(int) for v in feats_cols.values())
                    long_ok = (lh >= min_hits) & ((f["trend"] > 0) | (f["momentum"] > 0)
                                                  | (f["structure"] > 0) | (f["rev"] >= 0.65))
                    short_ok = (sh >= min_hits) & ((f["trend"] < 0) | (f["momentum"] < 0)
                                                   | (f["structure"] < 0) | (f["rev"] <= -0.65))
                    longs.append(f["fwd"][long_ok].dropna())
                    shorts.append((-f["fwd"][short_ok]).dropna())
                L = pd.concat(longs)
                S = pd.concat(shorts)
                n = len(L) + len(S)
                if n < 200:
                    continue
                per_day = n / (len(idx) * 15 / 1440)
                edge = (L.sum() + S.sum()) / n
                print(f"  地平线{horizon*15}min min_hits={min_hits}: "
                      f"n={n:6d} 每天{per_day:5.1f}个 平均{edge:+.3%} "
                      f"(基准{base:+.3%}, 超额{edge-base:+.3%})")


if __name__ == "__main__":
    main()
