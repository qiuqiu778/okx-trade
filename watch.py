"""24 小时常驻监控（跑在 GitHub Actions 上）。

为什么需要它：GitHub 的定时器在这个账号上不触发，而交易所侧止盈止损只能兜底，
保本止损、信号反转出场、裸仓巡检都需要「有人一直在看」。

单次最长跑 --max-minutes（默认 330 分钟 = 5.5 小时，留出 checkout/安装的余量），
到点后写 chain_ok 让 watch.yml 再触发下一段，形成自续航。

节奏：
  每 30 秒   看仓位（只读，不写）
  每 90 秒   裸仓巡检：缺止盈/止损立刻补
  每 5 分钟  信号巡检：保本止损、趋势反转平仓
  每整点 05  完整跑一轮 scan + 开新仓
"""
import argparse
import os
import time
from datetime import datetime, timezone

import trader as T
import universe as U
from okx import Okx, OkxError

POLL = 30
ALGO_EVERY = 90
SIGNAL_EVERY = 300


def hb(msg):
    T.log(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-minutes", type=float, default=330)
    ap.add_argument("--confirm-live", action="store_true")
    args = ap.parse_args()

    api = Okx()
    cfg = T.CFG
    try:
        cfgs = api.private("GET", "/api/v5/account/config")
        if cfgs:
            T.HEDGE["on"] = cfgs[0].get("posMode") == "long_short_mode"
            hb(f"账户模式 posMode={cfgs[0].get('posMode')}")
    except OkxError as e:
        hb(f"读账户配置失败: {e}")

    enabled = os.getenv("TRADE_ENABLED", "").strip().lower() in ("1", "true", "yes")
    hb(f"交易开关 TRADE_ENABLED={os.getenv('TRADE_ENABLED')!r} → "
       f"{'真实下单' if enabled else '只监控不下单'}")
    t_start = time.time()
    deadline = t_start + args.max_minutes * 60
    last_algo = last_signal = 0.0
    last_hour = None
    rounds = 0

    hb(f"监控启动：最长 {args.max_minutes:.0f} 分钟，"
       f"轮询 {POLL}s / 裸仓 {ALGO_EVERY}s / 信号 {SIGNAL_EVERY}s / 准点开仓")

    while time.time() < deadline:
        cycles = 0
        try:
            pos = T.current_positions(api)
            eq = api.balance_usdt()
            upnl = 0.0
            detail = []
            for iid, p in pos.items():
                detail.append(f"{iid.split('-')[0]}{'多' if p['pos'] > 0 else '空'}"
                              f"{p.get('lever', 0):g}x")
            hb(f"持仓 {len(pos)}/{cfg['max_pos']}  权益 {eq:,.2f}  "
               f"{' '.join(detail) if detail else '空仓'}")

            # 1) 裸仓巡检
            if time.time() - last_algo >= ALGO_EVERY:
                last_algo = time.time()
                if pos:
                    try:
                        T.ensure_tpsl(api, pos, U.swap_meta(api), send=enabled)
                    except Exception as e:
                        hb(f"裸仓巡检异常 {type(e).__name__}: {e}")

            # 2) 信号巡检：保本止损 + 反转出场
            if time.time() - last_signal >= SIGNAL_EVERY:
                last_signal = time.time()
                if pos:
                    try:
                        st = T.load_state()
                        rows = T.scan(api, cfg, st.get("pool") or [], held_ids=pos.keys())
                        T.sync_exits(api, rows, pos, send=enabled)
                        by = {r["instId"]: r for r in rows}
                        for iid, p in list(pos.items()):
                            row = by.get(iid)
                            if not row:
                                continue
                            cur = 1 if p["pos"] > 0 else -1
                            tsig = T.signal_of(row["score"], cfg)
                            if tsig == -cur:
                                hb(f"  {iid} 4H 趋势转向 {tsig:+d} → 平仓")
                                if not enabled:
                                    continue
                                api.close_position(
                                    iid, pos_side=p.get("side") if T.HEDGE["on"] else None)
                                pos.pop(iid, None)
                    except Exception as e:
                        hb(f"信号巡检异常 {type(e).__name__}: {e}")

            # 3) 准点开新仓（每小时 :05 之后一次）
            now = datetime.now(timezone.utc)
            if now.minute >= 5 and last_hour != (now.date(), now.hour):
                last_hour = (now.date(), now.hour)
                hb("── 整点：完整跑一轮（扫信号 + 开新仓）──")
                try:
                    T.run_once(api, cfg, send=enabled)
                except Exception as e:
                    hb(f"整点运行异常 {type(e).__name__}: {e}")
                last_algo = 0.0
                last_signal = 0.0

            rounds += 1
        except OkxError as e:
            hb(f"OKX 报错 {e}（继续跑）")
        except Exception as e:
            import traceback
            hb(f"异常 {type(e).__name__}: {e}")
            hb("    " + traceback.format_exc().strip().splitlines()[-1])

        # 睡到下一个 30 秒刻度，避免漂移
        cycles = int(time.time() // POLL) + 1
        time.sleep(max(5, cycles * POLL - time.time()))

    el = (time.time() - t_start) / 60
    hb(f"监控到点退出：跑了 {el:.0f} 分钟，{rounds} 轮")
    if el >= 60:                       # 正常跑完才接力，防出错时疯狂重启
        open("chain_ok", "w").write(f"{el:.0f}\n")


if __name__ == "__main__":
    main()
