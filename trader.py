"""多币种执行器：扫成交额前 50 的 USDT 永续，按 4H 双均线开单，ATR 止盈止损。

仓位模型（用户设定）：
  每单保证金 = 权益 × 5%，杠杆 5 倍 → 名义价值 = 权益 × 25%
  最多同时持有 5 个仓位 → 满仓名义 125%，保证金占用 25%

安全：
  * 默认 dry-run，--send 才下单；实盘还要 --confirm-live
  * 2×ATR 止损超过价格的 max_sl_pct 时跳过（5 倍杠杆下波动太大受不了）
  * STOP_TRADING 文件、回撤熔断同单币种版本
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import universe as U
from okx import Okx, OkxError

BAR = "4H"
BAR_SEC = 4 * 3600
STOP_FILE = "STOP_TRADING"
STATE_FILE = "state.json"

CFG = {
    "top_n": 50,
    "margin_pct": 0.05,     # 每单保证金占权益比例

    "max_pos": 5,           # 同时持仓上限
    "fast": 48,
    "slow": 144,
    "band": 0.0,
    "min_bias": 0.005,      # |bias| 小于 0.5% 视为噪音，不参与开仓
    "atr_n": 14,
    "tp_atr": 4.0,          # 止盈 = 4 × ATR
    "sl_atr": 2.0,          # 止损 = 2 × ATR
    "max_sl_pct": 0.20,     # 2ATR 超过 20% 直接放弃
    "lev_stop_frac": 0.40,  # 止损打满时亏损 = 保证金的 40%
    "lev_min": 2,
    "lev_max": 10,
    "max_dd": 0.35,
}


def log(msg):
    print(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}  {msg}", flush=True)


def rnd_down(x, step):
    return float(np.floor(x / step + 1e-9) * step)


def rnd_px(x, tick):
    return float(round(x / tick) * tick)


def indicators(df, cfg):
    c = df["close"]
    ef = c.ewm(span=cfg["fast"], adjust=False).mean()
    es = c.ewm(span=cfg["slow"], adjust=False).mean()
    bias = float(ef.iloc[-1] / es.iloc[-1] - 1.0)
    tr = pd.concat([df["high"] - df["low"],
                    (df["high"] - c.shift()).abs(),
                    (df["low"] - c.shift()).abs()], axis=1).max(axis=1)
    atr = float(tr.rolling(cfg["atr_n"]).mean().iloc[-1])
    return bias, atr, float(c.iloc[-1]), df.index[-1]


def load_state():
    try:
        return json.load(open(STATE_FILE))
    except Exception:
        return {"hwm": 0.0}


def save_state(st):
    tmp = STATE_FILE + ".tmp"
    json.dump(st, open(tmp, "w"))
    os.replace(tmp, STATE_FILE)


def current_positions(api):
    rows = api.private("GET", "/api/v5/account/positions", {"instType": "SWAP"})
    out = {}
    for d in rows:
        try:
            pos = float(d.get("pos") or 0)
        except ValueError:
            continue
        if abs(pos) > 0:
            out[d["instId"]] = {"pos": pos, "avg_px": float(d.get("avgPx") or 0)}
    return out


def scan(api, cfg):
    picked, meta = U.universe(api, cfg["top_n"])
    rows = []
    for r in picked:
        iid = r["instId"]
        try:
            df = api.candles(iid, BAR, 200)
            if len(df) < cfg["slow"] + 5:
                continue
            bias, atr, price, last_t = indicators(df, cfg)
            rows.append({"instId": iid, "price": price, "bias": bias, "atr": atr,
                         "bar": last_t, "quote_vol": r["quote_vol"],
                         "meta": meta[iid]})
        except Exception as e:
            log(f"  {iid} 取数失败: {type(e).__name__}")
    return rows


def signal_of(bias, cfg):
    """开仓方向。|bias| 太小时返回 0，避免在噪音里反复进出。"""
    if bias > cfg["min_bias"]:
        return 1
    if bias < -cfg["min_bias"]:
        return -1
    return 0


def plan_trade(row, equity, cfg):
    """算下单参数。返回 dict 或 None（不开仓原因）。"""
    price, atr, meta = row["price"], row["atr"], row["meta"]
    if atr <= 0 or price <= 0:
        return None, "ATR 异常"
    sl_dist = cfg["sl_atr"] * atr
    tp_dist = cfg["tp_atr"] * atr
    if sl_dist / price > cfg["max_sl_pct"]:
        return None, f"止损 {sl_dist/price:.1%} 超过上限"
    # 杠杆按波动率反推：止损打满时亏损 = 保证金的 lev_stop_frac
    sl_pct = sl_dist / price
    lev = cfg["lev_stop_frac"] / sl_pct
    lev = max(cfg["lev_min"], min(cfg["lev_max"], lev))
    lev = int(round(lev))
    margin = equity * cfg["margin_pct"]
    notional = margin * lev
    ct = notional / (price * meta["ctVal"])
    sz = rnd_down(ct, meta["lotSz"])
    if sz < meta["minSz"]:
        need = meta["minSz"] * meta["ctVal"] * price
        return None, f"名义 {sz*meta['ctVal']*price:.2f} < 最小 {need:.2f} USDT"
    sig = signal_of(row["bias"], cfg)
    tp = rnd_px(price + sig * tp_dist, meta["tickSz"])
    sl = rnd_px(price - sig * sl_dist, meta["tickSz"])
    return {"sz": sz, "sig": sig, "tp": tp, "sl": sl, "lev": lev,
            "notional": sz * meta["ctVal"] * price,
            "margin": sz * meta["ctVal"] * price / lev}, ""


def open_position(api, row, t, cfg):
    iid = row["instId"]
    try:
        api.set_leverage(iid, t["lev"], "cross")
    except OkxError as e:
        log(f"  {iid} 设置杠杆失败: {e}")
    side = "buy" if t["sig"] > 0 else "sell"
    body = {
        "instId": iid, "tdMode": "cross", "side": side,
        "ordType": "market", "sz": f"{t['sz']:g}",
        "attachAlgoOrds": [{
            "tpTriggerPx": f"{t['tp']:g}", "tpOrdPx": "-1",
            "slTriggerPx": f"{t['sl']:g}", "slOrdPx": "-1",
        }],
    }
    api.private("POST", "/api/v5/trade/order", body=body)


def run_once(api, cfg, send, pretend=0.0):
    equity = api.balance_usdt() if not pretend else pretend
    pos = current_positions(api)
    if pretend:
        # 试算用虚拟权益，绝不能污染真实的风控高水位
        st, dd = load_state(), 0.0
    else:
        st = load_state()
        st["hwm"] = max(float(st.get("hwm", 0)), equity)
        save_state(st)
        dd = 1 - equity / st["hwm"] if st["hwm"] > 0 else 0.0

    log(f"权益 {equity:,.2f} USDT  回撤 {dd:.1%}  当前持仓 {len(pos)} 个")
    if dd > cfg["max_dd"]:
        open(STOP_FILE, "w").write(f"回撤 {dd:.1%} 熔断\n")
        log(f"熔断：回撤超过 {cfg['max_dd']:.0%}")
        return

    rows = scan(api, cfg)
    log(f"扫描 {len(rows)} 个币")
    if rows:
        top = sorted(rows, key=lambda r: abs(r["bias"]), reverse=True)[:8]
        log("信号强度前 8：")
        for r in top:
            sig = signal_of(r["bias"], cfg)
            a = r["atr"] / r["price"] if r["price"] else 0
            log(f"  {r['instId']:20} {r['price']:>13,.4f} bias {r['bias']:+7.2%} "
                f"ATR {a:5.2%} {'→ 多' if sig>0 else ('→ 空' if sig<0 else '→ 观望')}")
    if equity <= 0:
        log("权益为 0，无法开仓（先入金）")

    # 1) 管理已有仓位：信号反转就平
    for iid, p in list(pos.items()):
        row = next((r for r in rows if r["instId"] == iid), None)
        if row is None:
            continue
        sig = signal_of(row["bias"], cfg)
        cur = 1 if p["pos"] > 0 else -1
        if sig != cur:
            log(f"  {iid:20} 信号转 {sig:+d} → 平掉当前 {cur:+d}")
            if send:
                api.close_position(iid)
                pos.pop(iid, None)

    # 2) 开新仓：按 |bias| 从大到小，填满 max_pos
    cands = []
    for row in rows:
        if row["instId"] in pos:
            continue
        sig = signal_of(row["bias"], cfg)
        if sig == 0:
            continue
        cands.append((abs(row["bias"]), row, sig))
    cands.sort(key=lambda x: x[0], reverse=True)

    slots = cfg["max_pos"] - len(pos)
    log(f"信号候选 {len(cands)} 个，可用仓位 {max(0, slots)} 个")

    for _, row, sig in cands:
        if slots <= 0:
            break
        t, why = plan_trade(row, equity, cfg)
        if t is None:
            log(f"  {row['instId']:20} 跳过：{why}")
            continue
        log(f"  {row['instId']:20} {row['price']:>12,.4f} bias {row['bias']:+6.2%} "
            f"→ {'多' if sig>0 else '空'} {t['sz']:g} 张 "
            f"{t['lev']}x 名义 {t['notional']:,.0f} 保证金 {t['margin']:,.0f} "
            f"TP {t['tp']:,.6g} SL {t['sl']:,.6g}")
        if send:
            try:
                open_position(api, row, t, cfg)
            except OkxError as e:
                log(f"    下单失败: {e}")
                continue
        slots -= 1   # dry-run 也要扣名额，否则会把所有候选都列出来
    if not send:
        log("DRY-RUN：以上是计划，没有下单")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只看信号不下单（默认）")
    ap.add_argument("--send", action="store_true", help="真的下单")
    ap.add_argument("--confirm-live", action="store_true", help="实盘二次确认")
    ap.add_argument("--demo", action="store_true", help="模拟盘")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--min-sizes", action="store_true",
                    help="打印各币种最小下单额后退出")
    ap.add_argument("--pretend-equity", type=float, default=0.0,
                    help="dry-run 用虚拟权益试算，不影响真实账户")
    args = ap.parse_args()

    if args.check:
        args.send = False
    if args.send and not args.demo and not args.confirm_live:
        log("实盘下单必须同时加 --confirm-live")
        return 2

    api = Okx(demo=args.demo)
    if args.min_sizes:
        picked, meta = U.universe(api, CFG["top_n"])
        print(f"{'instId':22}{'price':>13}{'ctVal':>12}{'minSz':>8}{'minNotional':>13}")
        rows = []
        for r in picked:
            m = meta[r["instId"]]
            mn = m["minSz"] * m["ctVal"] * r["price"]
            rows.append((mn, r["instId"], r["price"], m["ctVal"], m["minSz"]))
        rows.sort()
        for mn, iid, px, ct, msz in rows[:15]:
            print(f"{iid:22}{px:>13,.4f}{ct:>12,.6g}{msz:>8,.4g}{mn:>13,.2f} USDT")
        print(f"... 最小下单额中位数 {sorted(x[0] for x in rows)[len(rows)//2]:.2f} USDT")
        print(f"    最大值 {rows[-1][0]:.2f} USDT")
        return 0
    log(f"启动 {('模拟盘' if api.demo else '实盘')} / "
        f"{'真实下单' if args.send else 'DRY-RUN'} / 前{CFG['top_n']}币 / "
        f"每单{CFG['margin_pct']:.0%}保证金 / 杠杆{CFG['lev_min']}-{CFG['lev_max']}倍自适应 / "
        f"最多{CFG['max_pos']}仓 / ATR {CFG['tp_atr']:g}:{CFG['sl_atr']:g}")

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
            log(f"异常 {type(e).__name__}: {e}")
            return 1
        if not args.loop:
            return 0
        now = time.time()
        nxt = (now // BAR_SEC + 1) * BAR_SEC
        time.sleep(max(5, nxt - now + 8))


if __name__ == "__main__":
    raise SystemExit(main())
