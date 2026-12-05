"""实盘/模拟盘执行器：每根 4H K 线收盘后算信号，把仓位对到目标。

用法：
  python3 live.py --check                 # 只看信号和对账，不下单
  python3 live.py --check --demo          # 模拟盘账户对账
  python3 live.py --demo --send           # 模拟盘下单
  python3 live.py --send --confirm-live   # 实盘下单（双确认）
  python3 live.py --loop                  # 常驻，每根 K 线跑一次

安全机制：
  * 默认 dry-run，必须 --send；实盘还要再加 --confirm-live
  * STOP_TRADING 文件存在就停手
  * 权益回撤超过 MAX_DD 自动熔断并写 STOP_TRADING
  * 最新 K 线太旧（数据断了）拒绝交易
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from okx import Okx, OkxError

INST = "BTC-USDT-SWAP"
BAR = "4H"
BAR_SEC = 4 * 3600
FAST, SLOW, BAND = 48, 144, 0.0
LEV = 1.0
STOP_FILE = "STOP_TRADING"
STATE_FILE = "state.json"
MIN_NOTIONAL = 10.0
MAX_DD = 0.35


def log(msg):
    print(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}  {msg}", flush=True)


def load_state():
    try:
        return json.load(open(STATE_FILE))
    except Exception:
        return {"hwm": 0.0}


def save_state(st):
    tmp = STATE_FILE + ".tmp"
    json.dump(st, open(tmp, "w"))
    os.replace(tmp, STATE_FILE)


def ema_bias(df, fast=FAST, slow=SLOW):
    c = df["close"]
    ef = c.ewm(span=fast, adjust=False).mean()
    es = c.ewm(span=slow, adjust=False).mean()
    return float(ef.iloc[-1] / es.iloc[-1] - 1.0)


def signal(b):
    return 1 if b > BAND else (-1 if b < -BAND else 0)


def round_sz(sz, lot):
    return float(np.floor(sz / lot) * lot) if lot > 0 else sz


def plan(api):
    df = api.candles(INST, BAR, 300)
    if len(df) < SLOW + 5:
        raise RuntimeError(f"K 线不够：{len(df)} 根，至少 {SLOW + 5}")
    age = (pd.Timestamp.now(tz="UTC") - df.index[-1]).total_seconds()
    if age > 2 * BAR_SEC:
        raise RuntimeError(f"最新 K 线已过期 {age/3600:.1f} 小时，拒绝交易")

    price = float(df["close"].iloc[-1])
    bias = ema_bias(df)
    want = signal(bias)
    inst = api.instrument(INST)
    equity = api.balance_usdt()
    cur, avg = api.position(INST)

    target = 0.0 if want == 0 else equity * LEV / price * want
    cap = equity * LEV
    if abs(target * price) > cap:
        target = np.sign(target) * cap / price

    return {
        "bar": str(df.index[-1]), "age_h": age / 3600, "price": price,
        "bias": bias, "want": want, "equity": equity,
        "cur": cur, "avg": avg, "target": target,
        "delta": target - cur, "notional": abs(target - cur) * price, "inst": inst,
    }


def breaker(equity):
    st = load_state()
    st["hwm"] = max(float(st.get("hwm", 0)), equity)
    save_state(st)
    dd = 1 - equity / st["hwm"] if st["hwm"] > 0 else 0.0
    if dd > MAX_DD:
        open(STOP_FILE, "w").write(
            f"回撤 {dd:.1%} 超过 {MAX_DD:.0%}，{datetime.now(timezone.utc)}\n")
        return dd, True
    return dd, False


def execute(api, p):
    if os.path.exists(STOP_FILE):
        log(f"{STOP_FILE} 存在，拒绝下单")
        return False
    if p["notional"] < MIN_NOTIONAL:
        log(f"调仓 {p['notional']:.1f} USDT < {MIN_NOTIONAL}，忽略")
        return False

    cur, tgt = p["cur"], p["target"]
    if cur != 0 and tgt != 0 and np.sign(cur) != np.sign(tgt):
        log("反手 → 先平仓")
        api.close_position(INST)
        time.sleep(1.5)
        cur = 0.0

    d = tgt - cur
    if abs(d) * p["price"] < MIN_NOTIONAL:
        return False
    sz = round_sz(abs(d) / p["inst"]["ctVal"], p["inst"]["lotSz"])
    if sz < p["inst"]["minSz"]:
        log(f"张数 {sz} < {p['inst']['minSz']}，忽略")
        return False
    side = "buy" if d > 0 else "sell"
    reduce = cur != 0 and tgt != 0 and np.sign(d) != np.sign(cur)
    log(f"下单 {side} {sz:g} 张 ≈ {sz*p['inst']['ctVal']*p['price']:.0f} USDT"
        f"{' (reduceOnly)' if reduce else ''}")
    api.market_order(INST, side, sz, reduce_only=reduce)
    return True


def once(api, send):
    p = plan(api)
    dd, hit = breaker(p["equity"])
    log(f"[{p['bar']}] {p['price']:,.1f}  bias {p['bias']:+.3%} → 信号 {p['want']:+d}")
    log(f"权益 {p['equity']:,.2f} USDT  回撤 {dd:.1%}  "
        f"持仓 {p['cur']:+.4f} → 目标 {p['target']:+.4f}  "
        f"差额 {p['delta']:+.4f} ({p['notional']:,.0f} USDT)")
    if hit:
        log(f"熔断：回撤 {dd:.1%} > {MAX_DD:.0%}，已写 {STOP_FILE}")
        return
    if send:
        execute(api, p)


def wait_next_bar():
    now = time.time()
    nxt = (now // BAR_SEC + 1) * BAR_SEC
    secs = max(5, nxt - now + 8)
    log(f"休眠 {secs/3600:.2f} 小时，等下一根 K 线收盘")
    time.sleep(secs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="只看信号不下单（默认行为，显式写出避免误操作）")
    ap.add_argument("--send", action="store_true", help="真的下单")
    ap.add_argument("--confirm-live", action="store_true", help="实盘二次确认")
    ap.add_argument("--demo", action="store_true", help="模拟盘")
    ap.add_argument("--loop", action="store_true", help="常驻")
    args = ap.parse_args()

    if args.check and args.send:
        log("--check 和 --send 互斥")
        return 2
    if args.check:
        args.send = False
    if args.send and not args.demo and not args.confirm_live:
        log("实盘下单必须同时加 --confirm-live")
        return 2

    api = Okx(demo=args.demo)
    mode = "模拟盘" if api.demo else "实盘"
    log(f"启动 {mode} / {'真实下单' if args.send else 'DRY-RUN'} / {INST}")

    failed = False
    while True:
        try:
            once(api, args.send)
        except OkxError as e:
            log(f"OKX 报错: {e}")
            failed = True
            if str(e.code) in {"50111", "50113", "50102"}:
                log("鉴权类错误，退出等人工处理")
                return 1
        except Exception as e:
            log(f"异常 {type(e).__name__}: {e}")
            failed = True
        if os.path.exists(STOP_FILE):
            log(f"{STOP_FILE} 存在，退出")
            return 0
        if not args.loop:
            # 单次运行（GitHub Actions 用）：失败要返回非 0，否则工作流一直绿着
            return 1 if failed else 0
        failed = False
        wait_next_bar()


if __name__ == "__main__":
    raise SystemExit(main())
