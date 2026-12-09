"""分析插件：把真实成交（不是估算）算成一页能看懂的战绩表。

为什么单独做：NOTES 里反复踩过「用浮盈亏估算当成交盈亏」的坑
（2026-12-07 01:38：止损在两轮轮询之间成交，记录系统性偏乐观，胜率被污染成 93%）。
所以这里只吃 watch.py 用 fills-history 核对过的 `pnl / pnl_gross / fee`，
算不出来的一律写 None，绝不用估算值填空。

输出三处：
  1. status.json 的 `analysis` 字段 —— 手机看板直接画；
  2. `out/report-YYYY-MM-DD.md` 日报 —— 复盘时看；
  3. 命令行 `python3 -m plugins.analysis` —— 离线看当前 state.json 的战绩。

口径说明（写清楚，避免以后自己骗自己）：
  - **R** = 这笔盈亏 ÷ 开仓时算好的止损金额。1R = 打到止损亏掉的钱。
    期望 R > 0 才说明策略在扣完手续费后还活着。
  - **胜率要用 Wilson 下界看**：3 笔里 2 笔赚不代表 67% 胜率。
  - **手续费占比** = 手续费 ÷ |毛利|，> 60% 说明策略在为交易所打工。
"""
import math
import os
import time

from .base import Plugin
from .think import r_of


def _fmt(x, d=2, unit=""):
    return "—" if x is None else f"{x:+.{d}f}{unit}" if isinstance(x, float) else f"{x}{unit}"


def wilson(k, n, z=1.96):
    """二项分布胜率的 Wilson 95% 下界（小样本别用 k/n 骗自己）。"""
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return max(0.0, (c - s) / d)


def t_stat(xs):
    if not xs or len(xs) < 3:
        return None
    n = len(xs)
    m = sum(xs) / n
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    sd = math.sqrt(var)
    return m / (sd / math.sqrt(n)) if sd > 0 else None


def max_drawdown(points):
    """points: [[ts, equity]] → 最大回撤（正数，0.12 = 12%）。"""
    peak = None
    worst = 0.0
    for p in points or []:
        try:
            eq = float(p[1])
        except (TypeError, ValueError, IndexError):
            continue
        peak = eq if peak is None or eq > peak else peak
        if peak and peak > 0:
            worst = max(worst, 1 - eq / peak)
    return round(worst, 4)


def group(trades, key_fn):
    out = {}
    for t in trades:
        k = key_fn(t)
        if k is None:
            continue
        k = str(k)
        a = out.setdefault(k, {"n": 0, "win": 0, "pnl": 0.0, "r": []})
        a["n"] += 1
        pnl = float(t.get("pnl") or 0)
        if pnl > 0:
            a["win"] += 1
        a["pnl"] += pnl
        r = r_of(t)
        if r is not None:
            a["r"].append(r)
    for a in out.values():
        a["win"] = round(a["win"] / a["n"], 3) if a["n"] else None
        a["pnl"] = round(a["pnl"], 4)
        a["r_mean"] = round(sum(a["r"]) / len(a["r"]), 4) if a["r"] else None
        a.pop("r", None)
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["n"])[:8])


def analyze(state, equity=None):
    """纯函数：吃 state，吐一份战绩 dict。没有副作用，方便测试。"""
    st = state or {}
    # 异常成交（模拟盘数据异常）不参与归因：见 anomaly.py
    import anomaly
    raw = list(st.get("trades") or [])
    trades = anomaly.clean(raw)
    out = {"n": len(trades), "excluded": len(raw) - len(trades),
           "updated": int(time.time())}
    if not trades:
        out["verdict"] = "还没有成交样本"
        return out

    rs = [r_of(t) for t in trades]
    rs = [r for r in rs if r is not None]
    pnls = [float(t.get("pnl") or 0) for t in trades]
    gross = sum(float(t.get("pnl_gross") if t.get("pnl_gross") is not None
                       else (t.get("pnl") or 0)) for t in trades)
    fees = sum(float(t.get("fee") or 0) for t in trades)
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    n = len(trades)

    out.update({
        "win": round(len(wins) / n, 3),
        "win_lo": round(wilson(len(wins), n), 3),
        "net_pnl": round(sum(pnls), 4),
        "gross_pnl": round(gross, 4),
        "fee_total": round(fees, 4),
        "fee_share": (round(-fees / abs(gross), 3) if gross else None),
        "expectancy_r": round(sum(rs) / len(rs), 4) if rs else None,
        "expectancy_u": round(sum(pnls) / n, 4),
        "t_stat": round(t_stat(rs), 2) if t_stat(rs) is not None else None,
        "profit_factor": (round(sum(wins) / abs(sum(losses)), 2)
                          if losses and sum(losses) else None),
        "avg_hold_min": round(sum(float(t.get("held_min") or 0) for t in trades) / n, 1),
        "r_hist": [round(r, 2) for r in rs[-40:]],
        "max_dd": max_drawdown(st.get("eq_hist")),
    })

    # 超限单：|R| > 1.5 的成交。计划止损 = 1R，超出去多半是跳空/滑点打穿，
    # 或者止损根本没挂上。YB 那笔 -58.35（-4.05R）就是这种，光躺在日志里没人看得见，
    # 这里固定抽最近 3 笔进 status，体检脚本直接报警。
    outs = []
    for t in trades:
        r = r_of(t)
        if r is not None and abs(r) > 1.5:
            outs.append({"inst": t.get("inst"), "side": t.get("side"),
                         "r": round(r, 2),
                         "pnl": round(float(t.get("pnl") or 0), 2),
                         "sl_loss": round(float(t.get("sl_loss") or 0), 2),
                         "held_min": round(float(t.get("held_min") or 0), 1),
                         "t": int(t.get("t") or 0)})
    out["outliers"] = outs[-3:]
    out["outliers_n"] = len(outs)

    # 滑点/跳空：信号价 → 实际成交价（实盘是「下一根开盘进」，所以这里是跳空+滑点之和）
    gaps = []
    for t in trades:
        try:
            e = float(t.get("entry") or 0)
            s = float(t.get("sig_price") or 0)
            if e > 0 and s > 0:
                d = 1 if (t.get("side") == "long") else -1
                gaps.append((e - s) / s * d * 1e4)
        except (TypeError, ValueError):
            continue
    out["entry_gap_bps"] = round(sum(gaps) / len(gaps), 1) if gaps else None
    # 面板（local-signal-radar）读的是 slippage_bps，保留两个名字，语义相同：
    # 信号 bar 收盘价 → 实际成交价的偏离（实盘是下一根开盘进，所以含跳空 + 滑点）
    out["slippage_bps"] = out["entry_gap_bps"]

    out["by_hour"] = group(trades, lambda t: time.strftime(
        "%H", time.gmtime(int(t.get("t") or 0))))
    out["by_coin"] = group(trades, lambda t: str(t.get("inst", "")).split("-")[0])
    out["by_side"] = group(trades, lambda t: t.get("side"))
    out["by_score"] = group(trades, lambda t: (int(t.get("hits"))
                                               if t.get("hits") is not None else None))
    out["by_regime"] = group(trades, lambda t: t.get("regime"))
    out["by_fill"] = group(trades, lambda t: "maker" if t.get("maker") else "taker")

    # 一句人话结论：样本不足就直说，别给假信心
    if n < 5:
        out["verdict"] = f"样本 {n} 笔，太少，不下结论"
    elif out["expectancy_r"] is not None and out["t_stat"] is not None:
        if out["expectancy_r"] <= 0:
            out["verdict"] = f"期望 {out['expectancy_r']:+.2f}R ≤ 0，当前策略在亏钱"
        elif abs(out["t_stat"]) < 2:
            out["verdict"] = (f"期望 {out['expectancy_r']:+.2f}R 但 t={out['t_stat']:+.1f}"
                              f"（<2 不显著），样本 {n} 笔不够")
        else:
            out["verdict"] = (f"期望 {out['expectancy_r']:+.2f}R，t={out['t_stat']:+.1f}，"
                              f"胜率下界 {out['win_lo']:.0%}")
    return out


class Analysis(Plugin):
    name = "analysis"
    order = 40
    version = "1.0"
    desc = "真实成交归因 / R 分布 / 手续费占比 / 日报"

    def on_status(self, payload=None, state=None, equity=None, **kw):
        if payload is None:
            return {}
        a = analyze(state if state is not None else (self.bus.state if self.bus else None),
                    equity)
        payload["analysis"] = a
        return {"analysis": a}

    def on_trade_closed(self, trade=None, **kw):
        if trade:
            self.stats["closed"] = self.stats.get("closed", 0) + 1
        return {}


# ---------------- 日报 ----------------
def report_md(state, equity=None):
    a = analyze(state, equity)
    lines = [f"# 交易复盘 {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}", ""]
    lines.append(f"- 笔数 **{a['n']}**｜胜率 {_fmt(a.get('win'))}（下界 {_fmt(a.get('win_lo'))}）"
                 f"｜期望 {_fmt(a.get('expectancy_r'))}R｜t={_fmt(a.get('t_stat'), 1)}")
    lines.append(f"- 净盈亏 {_fmt(a.get('net_pnl'), 4)}U｜毛利 {_fmt(a.get('gross_pnl'), 4)}U"
                 f"｜手续费 {_fmt(a.get('fee_total'), 4)}U"
                 f"｜手续费占毛利 {_fmt(a.get('fee_share'), 2)}")
    lines.append(f"- 最大回撤 {_fmt(a.get('max_dd'), 3)}｜跳空/滑点 {_fmt(a.get('entry_gap_bps'), 1)}bps"
                 f"｜平均持仓 {_fmt(a.get('avg_hold_min'), 0)} 分钟")
    lines.append(f"- **结论**：{a.get('verdict')}")
    for name, title in (("by_coin", "按币种"), ("by_hour", "按小时"), ("by_side", "按方向"),
                        ("by_score", "按票数"), ("by_regime", "按大盘"), ("by_fill", "按成交方式")):
        rows = a.get(name) or {}
        if not rows:
            continue
        lines += ["", f"## {title}", "", "| 分组 | 笔数 | 胜率 | 均值R | 净盈亏 |",
                  "|---|---|---|---|---|"]
        for k, v in rows.items():
            lines.append(f"| {k} | {v['n']} | {_fmt(v.get('win'))} | "
                         f"{_fmt(v.get('r_mean'))} | {_fmt(v.get('pnl'), 4)} |")
    return "\n".join(lines) + "\n"


def main():
    import argparse
    import json as _json
    ap = argparse.ArgumentParser(description="从 state.json 生成战绩报告")
    ap.add_argument("--state", default="state.json")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    st = {}
    if os.path.exists(args.state):
        st = _json.load(open(args.state))
    md = report_md(st)
    print(md)
    a = st.get("analysis") if isinstance(st.get("analysis"), dict) else None
    _ = a  # 只为了让人知道 state 里可能已经缓存了一份
    d = args.out or os.path.join("out", f"report-{time.strftime('%Y%m%d')}.md")
    os.makedirs(os.path.dirname(d) or ".", exist_ok=True)
    open(d, "w").write(md)
    print(f"\n已写入 {d}")


if __name__ == "__main__":
    main()


PLUGIN = Analysis
