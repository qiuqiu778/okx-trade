#!/usr/bin/env python3
"""d1_gate_test.py —— 日线闸门 + 时段闸门的端到端自测（用真实 15m 数据切片）。

不连交易所：把 data15x 的 15m 数据重采样成 1H/4H/1D，按线上 _load_frames 的形状
（{iid: {"15m"/"1H"/"4H"/"1D": DataFrame}}）喂给 M15Strategy，检查：
  1) 日线数据够长时 d1 有方向；缺 1D 时 d1=0 不拦信号（向后兼容）；
  2) 日线反向的候选 blocked == "日线反向"；
  3) scan 放行的候选都满足 side 与日线同向；
  4) hours_skip 内的 bar blocked == "时段外"；
  5) 参数块里能查到 daily_gate / hours_skip（面板和日志可见）。
"""
import numpy as np
import pandas as pd

import m15_sig as S
import sync15_lab as LAB
import trader as T
import strategies as ST
import strategies.m15 as M
from m15_lab import load15

SYM = "BTCUSDT"
IID = "BTC-USDT-SWAP"


def build(sym=SYM):
    df = load15(sym)
    d = df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
    d = d[["open", "high", "low", "close", "volume"]]
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    d1 = d.resample("1D").agg(agg).dropna()
    h4 = d.resample("4h").agg(agg).dropna()
    h1 = d.resample("1h").agg(agg).dropna()
    return d, h1, h4, d1


def main():
    strat = ST.get("m15", T.CFG)
    cfg = {**S.P, **T.CFG["m15"]}
    d, h1_all, h4_all, d1_all = build()
    print(f"数据 {len(d)} 根 15m，日线 {len(d1_all)} 根")

    # 用和线上一样的输入窗口
    i = len(d) - 400                      # 评估点（留足 15m 预热 + 后续）
    row = {
        "15m": d.iloc[i + 1 - 300:i + 1],
        "1H": h1_all[h1_all.index <= d.index[i]].iloc[-200:],
        "4H": h4_all[h4_all.index <= d.index[i]].iloc[-200:],
        "1D": d1_all[d1_all.index <= d.index[i]].iloc[-120:],
    }
    d1 = M._d1_of(row)
    print("日线方向 d1 =", d1, "| 1D 窗口 =", len(row["1D"]))
    assert d1 in (-1.0, 0.0, 1.0) and d1 != 0.0, "日线方向应能算出 ±1"
    # 缺 1D 向后兼容
    assert M._d1_of({k: v for k, v in row.items() if k != "1D"}) == 0.0

    h1 = S.dir_from(row["1H"], 20, 50)
    h4 = S.dir_from(row["4H"], 12, 48)

    # --- 找一个真实有信号的历史 bar 来测（scan 用最后一根，评估用任意 bar） ---
    side = LAB.side_of(S.build(d), cfg)
    cand = None
    for k in range(len(d) - 600, 240, -1):
        if side[k] != 0:
            cand = k
            break
    assert cand is not None, "数据里应有 sync15 信号"
    def slice_at(k):
        return {
            "15m": d.iloc[k + 1 - 300:k + 1],
            "1H": h1_all[h1_all.index <= d.index[k]].iloc[-200:],
            "4H": h4_all[h4_all.index <= d.index[k]].iloc[-200:],
            "1D": d1_all[d1_all.index <= d.index[k]].iloc[-120:],
        }
    row_c = slice_at(cand)
    d1_c = M._d1_of(row_c)
    h1c = S.dir_from(row_c["1H"], 20, 50)
    h4c = S.dir_from(row_c["4H"], 12, 48)
    print(f"信号 bar {d.index[cand]} UTC side={int(side[cand])} d1={d1_c} "
          f"hour={d.index[cand].hour}")

    ev = strat._evaluate(row_c["15m"], h1c, h4c, IID, d1=0.0)
    print("关日线闸门: ok=", ev["ok"], "blocked=", ev["blocked"], "score=", ev.get("score"))
    # 时段外的话这里就是时段外，先验证时段闸门
    if d.index[cand].hour in set(cfg["hours_skip"]):
        assert ev["ok"] is False and ev["blocked"] == "时段外", ev["blocked"]
        print("时段外 bar 被挡住 OK")
    # 用一根信号 bar 且不在 hours_skip 的，测日线闸门
    cand2 = None
    for k in range(len(d) - 600, 240, -1):
        if side[k] != 0 and d.index[k].hour not in set(cfg["hours_skip"]):
            cand2 = k
            break
    assert cand2 is not None
    row2 = slice_at(cand2)
    h1c2 = S.dir_from(row2["1H"], 20, 50)
    h4c2 = S.dir_from(row2["4H"], 12, 48)
    ev2 = strat._evaluate(row2["15m"], h1c2, h4c2, IID, d1=0.0)
    print(f"无日线闸门 bar {d.index[cand2]} side={ev2['side']} ok={ev2['ok']} "
          f"blocked={ev2['blocked']}")
    assert ev2["ok"] is True, ev2["blocked"]
    s2 = int(ev2["side"])
    ev3 = strat._evaluate(row2["15m"], h1c2, h4c2, IID, d1=-s2)
    print("反向日线 → ok=", ev3["ok"], "blocked=", ev3["blocked"])
    assert ev3["ok"] is False and ev3["blocked"] == "日线反向"
    ev4 = strat._evaluate(row2["15m"], h1c2, h4c2, IID, d1=s2)
    assert ev4["ok"] is True

    # --- scan 全流程：放行的候选必须和日线同向 ---
    now = d.index[-1].timestamp() + 900 + 30
    ctx = {"frames": {IID: row}, "ids": [IID], "pos": {}, "st": {}, "now": now,
           "meta": {IID: {"maxLev": 50, "ctVal": 0.01}}, "quiet": True,
           "log": lambda m: None}
    cands = strat.scan(ctx)
    print("scan 候选数 =", len(cands))
    for c in cands:
        assert int(c["ev"]["side"]) * int(d1) > 0, "放行了日线反向单"
    p = strat.params()
    assert p.get("daily_gate") is True and p.get("hours_skip")
    print("参数暴露:", p.get("daily_gate"), p.get("hours_skip"))
    print("\nD1 GATE TEST OK")


if __name__ == "__main__":
    main()
