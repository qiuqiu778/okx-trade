"""24 小时常驻监控（跑在 GitHub Actions 上）。

为什么需要它：GitHub 的定时器在这个账号上不触发，而交易所侧止盈止损只能兜底，
保本止损、信号反转出场、裸仓巡检都需要「有人一直在看」。

单次最长跑 --max-minutes（默认 330 分钟 = 5.5 小时，留出 checkout/安装的余量），
到点后写 chain_ok 让 watch.yml 再触发下一段，形成自续航。

节奏：
  每 30 秒   看仓位（只读，不写）；发现仓位消失就记下平仓时间（用于冷却）
  每 90 秒   裸仓巡检：缺止盈/止损立刻补
  每 5 分钟  信号巡检：保本止损、方向反转平仓（15m 条件）
  每 5 分钟  扫信号并开新仓（4H 定大势 + 15m 择时）
"""
import argparse
import base64
import json
import os
import time
import urllib.request
from datetime import datetime, timezone

import trader as T
import universe as U
from okx import Okx, OkxError

POLL = 30
ALGO_EVERY = 90
SIGNAL_EVERY = 300
STATUS_EVERY = 300      # 每 5 分钟把状态推到仓库 status.json，方便外部实时查看
ENTRY_EVERY = 300       # 每 5 分钟扫一次信号并开仓（原来是整点才扫）


def push_status(payload):
    """把当前状态写成仓库里的 status.json（走 Contents API）。

    GitHub Actions 的日志要等 job 结束才出来，所以运行中看不了一眼；
    推这个文件就能随时用 gh api 读到最新的权益/持仓/信号。
    """
    tok = os.getenv("GITHUB_TOKEN")
    repo = os.getenv("GITHUB_REPOSITORY")
    if not tok or not repo:
        return
    path = "status.json"
    url = f"https://api.github.com/repos/{repo}/contents/{path}"
    hdr = {"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json",
           "User-Agent": "okx-watch"}
    sha = ""
    try:
        req = urllib.request.Request(url, headers=hdr)
        sha = json.loads(urllib.request.urlopen(req, timeout=15).read()).get("sha", "")
    except Exception:
        sha = ""
    body = {"message": "status", "branch": "main",
            "content": base64.b64encode(
                json.dumps(payload, ensure_ascii=False).encode()).decode()}
    if sha:
        body["sha"] = sha
    try:
        req = urllib.request.Request(url, method="PUT", headers=hdr,
                                     data=json.dumps(body).encode())
        urllib.request.urlopen(req, timeout=20).read()
    except Exception as e:
        T.log(f"  状态推送失败: {type(e).__name__}")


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
    last_algo = last_signal = last_status = last_entry = 0.0
    prev_ids = set()
    prev_snap = {}
    rounds = 0

    hb(f"监控启动：最长 {args.max_minutes:.0f} 分钟，"
       f"轮询 {POLL}s / 裸仓 {ALGO_EVERY}s / 信号 {SIGNAL_EVERY}s / 准点开仓")

    while time.time() < deadline:
        cycles = 0
        try:
            pos = T.current_positions(api)
            # 仓位消失了（止盈/止损/手动平）→ 记时间 + 估算盈亏，供复盘
            cur_ids = set(pos.keys())
            for gone in prev_ids - cur_ids:
                st0 = T.load_state()
                st0.setdefault("closed", {})[gone] = time.time()
                info = (st0.get("pos", {}) or {}).get(gone, {}) or {}
                last = prev_snap.get(gone, {})
                pnl = float(last.get("upl") or 0)
                margin = float(last.get("margin") or 0)
                tr = {"inst": gone, "side": last.get("side"),
                      "kind": info.get("kind", "trend"), "entry": info.get("entry"),
                      "pnl": round(pnl, 4),
                      "roi": round(pnl / margin, 4) if margin > 0 else None,
                      "held_min": round((time.time() - float(info.get("t") or time.time())) / 60, 1),
                      "t": int(time.time())}
                st0.setdefault("trades", []).append(tr)
                st0["trades"] = st0["trades"][-80:]
                T.save_state(st0)
                hb(f"  {gone} 已平仓 估算 {pnl:+.3f}U"
                   f"（{tr['roi']*100:+.0f}% 保证金），冷却 {cfg['reentry_cool_min']:.0f} 分钟")
            prev_ids = cur_ids
            prev_snap = {k: dict(v) for k, v in pos.items()}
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
                            tsig, _k, _p, _ = T.conditions(row, cfg)
                            if tsig == -cur:
                                hb(f"  {iid} 4H 趋势转向 {tsig:+d} → 平仓")
                                if not enabled:
                                    continue
                                api.close_position(
                                    iid, pos_side=p.get("side") if T.HEDGE["on"] else None)
                                pos.pop(iid, None)
                    except Exception as e:
                        hb(f"信号巡检异常 {type(e).__name__}: {e}")

            # 3) 每 5 分钟把状态推出去
            if time.time() - last_status >= STATUS_EVERY:
                last_status = time.time()
                stx = T.load_state()
                trades = stx.get("trades", [])[-12:]
                wins = [t for t in trades if (t.get("pnl") or 0) > 0]
                push_status({
                    "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "equity": round(eq, 4),
                    "positions": [{"inst": iid, "side": p.get("side"),
                                   "lev": p.get("lever"), "sz": abs(p["pos"]),
                                   "avg": p.get("avg_px"), "mark": p.get("mark"),
                                   "upl": p.get("upl")} for iid, p in pos.items()],
                    "max_pos": cfg["max_pos"],
                    "rounds": rounds,
                    "uptime_min": round((time.time() - t_start) / 60, 1),
                    "recent_trades": trades,
                    "stats": {"n": len(trades), "wins": len(wins),
                              "win_rate": round(len(wins) / len(trades), 3) if trades else None,
                              "sum_pnl": round(sum(t.get("pnl") or 0 for t in trades), 4)},
                    "last_scan": stx.get("last_scan"),
                })

            # 4) 每 5 分钟扫信号并开仓（实时跟随，不等整点）
            if time.time() - last_entry >= ENTRY_EVERY:
                last_entry = time.time()
                try:
                    T.run_once(api, cfg, send=enabled)
                except Exception as e:
                    hb(f"信号扫描异常 {type(e).__name__}: {e}")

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
