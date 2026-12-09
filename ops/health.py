#!/usr/bin/env python3
"""实盘体检（只读）：一次跑完，给出 PASS / WARN / FAIL 清单。

为什么要有它：6 小时一轮的人工「看盘」最容易漏项——运行状态、风控线、持仓保护、
成交成本、信号漏斗、插件报错，全靠肉眼一次看全不现实。这个脚本把这些检查固化下来，
数值全部取自实盘，不猜、不估。

数据来源（手机到 OKX 网络不通，所以不直连交易所）：
  1. GitHub main 分支上的 status.json —— watch.py 每 5 分钟提交一次
  2. gh run list —— watch 工作流是否在跑、最近有没有失败

用法:
  python3 ops/health.py            # 人看的体检报告
  python3 ops/health.py --json     # 机器可读（给自动化的下一环用）
退出码: 0 = 全绿, 1 = 有 WARN, 2 = 有 FAIL

阈值都写在下面常量里，改动前先想清楚为什么。
"""
import argparse
import base64
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

REPO = os.environ.get("OKX_REPO", "qiuqiu778/okx-trade")
WORKFLOW = "watch.yml"

# ---- 阈值 ----
STATUS_WARN_MIN = 10.0        # status.json 超过 10 分钟没更新 → WARN
STATUS_FAIL_MIN = 20.0        # 超过 20 分钟 → FAIL（watch 每 5 分钟推一次）
DRAWDOWN_WARN = 0.20          # 回撤警戒
DAY_LOSS_WARN = 0.12          # 当日亏损警戒（熔断线 20%）
FEE_WARN = 0.02               # 24h 手续费 / 权益
FEE_FAIL = 0.05
MAKER_WARN = 0.20             # maker 成交占比低于 20%（样本 ≥20 笔）
WIN_WARN = 0.35               # 胜率低于 35%（样本 ≥15 笔）
PLUGIN_ERR_FAIL = 5           # 插件错误数


def sh(args, timeout=40):
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout.strip(), r.stderr.strip()
    except Exception as e:
        return 1, "", f"{type(e).__name__}: {e}"


def fetch_status():
    """优先拿 GitHub 上的（实盘最新），失败退回本地 status.json。"""
    rc, out, err = sh(["gh", "api", f"repos/{REPO}/contents/status.json",
                       "--jq", ".content"])
    if rc == 0 and out:
        try:
            return json.loads(base64.b64decode(out)), "github"
        except Exception:
            pass
    if os.path.exists("status.json"):
        try:
            return json.load(open("status.json")), "local"
        except Exception:
            pass
    return None, f"取不到 status.json（{err[:80]}）"


def fetch_runs():
    rc, out, err = sh(["gh", "run", "list", "--workflow", WORKFLOW, "--limit", "8",
                       "--json", "databaseId,status,conclusion,createdAt,updatedAt,event"])
    if rc != 0 or not out:
        return [], f"gh run list 失败（{err[:80]}）"
    try:
        return json.loads(out), ""
    except Exception as e:
        return [], f"run 列表解析失败（{e}）"


def parse_ts(s):
    try:
        return datetime.strptime(s, "%Y-%m-%dT%H:%M:%S%z").timestamp()
    except Exception:
        return 0.0


def pct(x):
    try:
        return f"{float(x) * 100:.1f}%"
    except Exception:
        return "—"


class Report:
    def __init__(self):
        self.rows = []      # (level, section, text)

    def add(self, level, section, text):
        self.rows.append((level, section, text))

    def counts(self):
        c = {"OK": 0, "WARN": 0, "FAIL": 0, "INFO": 0}
        for lv, _, _ in self.rows:
            c[lv] = c.get(lv, 0) + 1
        return c


def check_runner(r, now):
    runs, err = fetch_runs()
    if err:
        r.add("WARN", "运行", err)
        return {"alive": None, "runs": []}
    live = [x for x in runs if x.get("status") in ("in_progress", "queued", "waiting")]
    if live:
        x = live[0]
        started = parse_ts(x.get("createdAt") or "")
        mins = (now - started) / 60 if started else 0
        r.add("OK", "运行", f"watch 在跑（run {x['databaseId']}，{mins:.0f} 分钟，{x.get('event')}）")
    else:
        r.add("FAIL", "运行", "没有在跑的 watch（监控停了）")
    bad = [x for x in runs if x.get("conclusion") == "failure"]
    if bad:
        r.add("WARN", "运行", f"最近 {len(runs)} 次里有 {len(bad)} 次失败（最近 "
                              f"{bad[0]['databaseId']}）")
    return {"alive": bool(live), "runs": runs}


def check_status(r, st, src, now):
    if not st:
        r.add("FAIL", "状态", "取不到实盘 status.json")
        return
    ts = st.get("updated") or ""
    try:
        age = (now - datetime.fromisoformat(ts).timestamp()) / 60
    except Exception:
        age = 999
    if age >= STATUS_FAIL_MIN:
        r.add("FAIL", "状态", f"status.json {age:.0f} 分钟没更新（来源 {src}）")
    elif age >= STATUS_WARN_MIN:
        r.add("WARN", "状态", f"status.json {age:.0f} 分钟没更新（来源 {src}）")
    else:
        r.add("OK", "状态", f"status.json {age:.1f} 分钟前更新（来源 {src}）")
    h = st.get("health") or {}
    if h:
        r.add("OK" if not h.get("api_err") else "WARN", "状态",
              f"数据龄 {h.get('data_age_min')} 分钟 · 本轮 {h.get('rounds')} 轮 · "
              f"API 错误 {h.get('api_err')}")
        pl = (h.get("plugins") or {}).get("errors") or 0
        if pl >= PLUGIN_ERR_FAIL:
            r.add("FAIL", "状态", f"插件错误 {pl} 条，最近：{((h.get('plugins') or {}).get('last_error') or {})}")
        elif pl:
            r.add("WARN", "状态", f"插件错误 {pl} 条")


def check_risk(r, st):
    eq = float(st.get("equity") or 0)
    risk = st.get("risk") or {}
    if not risk:
        r.add("WARN", "风控", "status 里没有 risk 块")
        return
    dd = float(risk.get("drawdown") or 0)
    dl = float(risk.get("day_loss") or 0)
    halted = risk.get("halted") or ""
    if halted:
        r.add("FAIL", "风控", f"已熔断：{halted}")
    if dd >= 0.30:
        r.add("FAIL", "风控", f"回撤 {pct(dd)} 已过 30% 熔断线")
    elif dd >= DRAWDOWN_WARN:
        r.add("WARN", "风控", f"回撤 {pct(dd)} ≥ {pct(DRAWDOWN_WARN)} 警戒（熔断 30%，"
                              f"还差 {pct(0.30 - dd)}）")
    else:
        r.add("OK", "风控", f"回撤 {pct(dd)}（hwm {risk.get('hwm')} → 权益 {eq:.4g}）")
    if dl >= 0.20:
        r.add("FAIL", "风控", f"当日亏损 {pct(dl)} 已到 20% 停手线")
    elif dl >= DAY_LOSS_WARN:
        r.add("WARN", "风控", f"当日亏损 {pct(dl)} ≥ {pct(DAY_LOSS_WARN)}（当日起点 "
                              f"{risk.get('day_start')} → {eq:.4g}）")
    else:
        r.add("OK", "风控", f"当日亏损 {pct(dl)}（起点 {risk.get('day_start')}）")


def check_positions(r, st):
    pos = st.get("positions") or []
    mp = st.get("max_pos") or 0
    naked = st.get("naked") or []
    exits = st.get("exits") or {}
    if naked:
        r.add("FAIL", "持仓", f"裸仓 {len(naked)} 个：{', '.join(naked)}")
    if len(pos) > mp > 0:
        r.add("FAIL", "持仓", f"持仓 {len(pos)} > max_pos {mp}")
    missing = []
    for p in pos:
        e = exits.get(p.get("inst")) or {}
        if not e.get("sl") or not e.get("tp"):
            missing.append(p.get("inst"))
    if missing:
        r.add("FAIL", "持仓", f"缺止盈/止损：{', '.join(missing)}")
    detail = " ".join(f"{p['inst'].split('-')[0]}{'多' if str(p.get('side')) == 'long' else '空'}"
                      for p in pos) or "空仓"
    lv = "OK" if not naked and not missing else "FAIL"
    r.add(lv, "持仓", f"{len(pos)}/{mp} 仓：{detail}")
    upnl = sum(float(p.get("upl") or 0) for p in pos)
    if pos:
        r.add("INFO", "持仓", f"未实现盈亏合计 {upnl:+.4f} USDT")


def check_signals(r, st):
    ls = st.get("last_scan") or {}
    radar = st.get("radar") or {}
    if ls:
        t = float(ls.get("t") or 0)
        age = (time.time() - t) / 60 if t else 999
        r.add("OK" if age < 20 else "WARN", "信号",
              f"最近扫描 {age:.0f} 分钟前 · {ls.get('coins')} 币 · 大盘 {ls.get('regime')} · "
              f"候选 {ls.get('cands')} · 模式 {ls.get('mode')}")
    fn = radar.get("funnel") or {}
    if fn:
        blocked = fn.get("blocked") or {}
        bs = "，".join(f"{k} {v}" for k, v in list(blocked.items())[:4]) or "无"
        r.add("INFO", "信号",
              f"雷达 need={radar.get('need')} · 扫 {fn.get('scanned')} · 通过 {fn.get('ok')} · "
              f"被挡：{bs}")
    top = st.get("scan_top") or []
    if top:
        t0 = top[0]
        r.add("INFO", "信号", f"榜首 {t0.get('inst')} hits={t0.get('hits')}/{t0.get('need')} "
                              f"dir={t0.get('dir')} why={t0.get('why')}")


def check_strategy(r, st):
    """策略插件层：当前的主动略 + 影子策略账本。"""
    s = st.get("strategy") or {}
    if not s:
        r.add("INFO", "策略", "status 里没有 strategy 块（旧版 watch）")
        return
    p = s.get("params") or {}
    bits = []
    if p.get("look_h"):                      # xsm（横截面动量）
        bits.append(f"{int(p['look_h'])}h 排名 · 多空各 {int(p.get('k') or 1)} · "
                    f"持 {float(p.get('hold_h') or 0):g}h")
    if p.get("need"):
        bits.append(f"门槛 {p.get('min_valid')}/{p.get('need')}")
    if p.get("max_trades_day"):
        bits.append(f"每日上限 {p['max_trades_day']} 笔")
    r.add("OK", "策略", f"{s.get('label') or s.get('name')} · {' · '.join(bits)}")
    for sh in s.get("shadow") or []:
        if not sh.get("n"):
            txt = "无信号"
        else:
            txt = (f"{sh['n']} 笔 · 胜率 {pct(sh.get('win'))} · "
                   f"均值 {pct(sh.get('mean'))} · 累计 {pct(sh.get('sum'))}")
        r.add("INFO", "策略", f"影子 {sh.get('name')}：{txt}（在场 {sh.get('open')}）")


def check_trades(r, st, now):
    trades = st.get("recent_trades") or []
    recent = [t for t in trades if now - float(t.get("t") or 0) <= 86400]
    if recent:
        wins = sum(1 for t in recent if float(t.get("pnl") or 0) > 0)
        pnl = sum(float(t.get("pnl") or 0) for t in recent)
        wr = wins / len(recent)
        r.add("WARN" if wr < WIN_WARN and len(recent) >= 15 else "INFO", "成交",
              f"24h 内 {len(recent)} 笔（状态只留最近 12 笔）· 胜率 {wr:.0%} · "
              f"净 {pnl:+.4f} USDT")
        held = [float(t.get("held_min") or 0) for t in recent]
        if held:
            r.add("INFO", "成交", f"平均持仓 {sum(held)/len(held):.0f} 分钟")
    ms = st.get("maker_skip")
    if ms:
        r.add("INFO", "成交", f"做市挂单没成交、主动放弃 {ms} 笔")
    msl = st.get("maker_skip_log") or []
    if msl:
        last = msl[-1]
        nm = str(last.get("inst") or "?").split("-")[0]
        r.add("INFO", "成交", f"放弃明细（最新）：{nm} 原因={last.get('why')} "
                              f"试 {last.get('attempts')} 次/{last.get('secs')} 秒 · "
                              f"逆向 {last.get('gap_bps')}bp（共 {len(msl)} 条）")
    # 超限单：计划止损 = 1R，|R| > 1.5 说明滑点/跳空打穿或止损没挂上
    an = st.get("analysis") or {}
    outs = an.get("outliers") or []
    if outs:
        names = "，".join(
            f"{str(o.get('inst') or '?').split('-')[0]} {o.get('r')}R"
            f"（{o.get('held_min')}分）" for o in outs)
        recent = [o for o in outs if now - float(o.get("t") or 0) <= 86400]
        if recent:
            r.add("WARN", "成交", f"24h 内有 {len(recent)} 笔超限成交（|R|>1.5）：{names}")
        else:
            r.add("INFO", "成交", f"历史超限成交（|R|>1.5，已不在 24h 内）：{names}")
    attr = st.get("attr") or {}
    if attr.get("by_kind"):
        parts = " ".join(f"{k}:{v['n']}笔/{pct(v['win'])}/{v['pnl']:+.3f}"
                         for k, v in attr["by_kind"].items())
        r.add("INFO", "成交", f"分类型（近 {attr.get('n')} 笔，跨天不清零）{parts}"
                              f"（净 {attr.get('net_pnl')}）")
    fees = st.get("fees") or {}
    if fees:
        fee = abs(float(fees.get("fee") or 0))
        eq = float(st.get("equity") or 0)
        share = fee / eq if eq > 0 else 0
        lv = "FAIL" if share >= FEE_FAIL else ("WARN" if share >= FEE_WARN else "OK")
        r.add(lv, "成本", f"24h 手续费 {fee:.4f} U = 权益 {pct(share)} · "
                          f"{fees.get('fee_bps')}bp · maker {fees.get('maker')}/"
                          f"{fees.get('n')}（{pct(fees.get('maker_ratio'))}）")
        if (fees.get("n") or 0) >= 20 and (fees.get("maker_ratio") or 0) < MAKER_WARN:
            r.add("WARN", "成本", f"maker 占比 {pct(fees.get('maker_ratio'))} < 20%，成本结构没改善")
    alerts = st.get("alerts") or []
    for a in alerts:
        lv = {"bad": "FAIL", "warn": "WARN"}.get(str(a.get("level")), "INFO")
        r.add(lv, "告警", f"[{a.get('code')}] {a.get('msg')}")


def check_equity(r, st, now):
    hist = st.get("equity_hist") or []
    if len(hist) < 2:
        return
    eq_now = float(st.get("equity") or 0)
    past = [p for p in hist if now - float(p[0]) >= 6 * 3600]
    if not past:
        past = [hist[0]]
    eq6 = float(past[-1][1])
    chg = (eq_now - eq6) / eq6 if eq6 > 0 else 0
    r.add("OK", "权益", f"6h {chg:+.2%}（{eq6:.4g} → {eq_now:.4g}）· "
                        f"曲线 {len(hist)} 点")
    daily = (st.get("daily") or {}).get("rows") or []
    if daily:
        r.add("INFO", "权益", f"日线 {len(daily)} 天，最新 {daily[-1].get('day')} "
                              f"权益 {daily[-1].get('eq')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--repo", default=REPO)
    args = ap.parse_args()
    globals()["REPO"] = args.repo

    now = time.time()
    st, src = fetch_status()
    r = Report()
    runner = check_runner(r, now)
    if st:
        check_status(r, st, src, now)
        check_risk(r, st)
        check_positions(r, st)
        check_signals(r, st)
        check_strategy(r, st)
        check_trades(r, st, now)
        check_equity(r, st, now)
    c = r.counts()
    code = 2 if c["FAIL"] else (1 if c["WARN"] else 0)

    if args.json:
        print(json.dumps({"counts": c, "status_source": src,
                          "watch_alive": runner.get("alive"),
                          "rows": [{"level": a, "section": b, "text": c_} for a, b, c_ in r.rows],
                          "exit": code}, ensure_ascii=False, indent=1))
        return code

    print(f"=== 实盘体检 {datetime.now().strftime('%m-%d %H:%M')} ===")
    sec = ""
    for lv, s, text in r.rows:
        if s != sec:
            sec = s
            print(f"-- {s}")
        print(f"  [{lv}] {text}")
    print(f"=== PASS {c['OK']} · WARN {c['WARN']} · FAIL {c['FAIL']} ===")
    return code


if __name__ == "__main__":
    sys.exit(main())
