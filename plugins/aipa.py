"""AI 价格行为分析插件（**只建议，不下单**）。

视频里那种「AI 量化智能体」的本质是：把 K 线 + 价格行为规则喂给大模型，让它
输出方向概率、结构、关键位和一句理由。这个插件就是把这条路接到实盘上，但
第一版**只写 status、只给手机看，不参与任何下单/平仓决策**——大模型输出不稳定，
没有自己样本验证之前不动真钱（2026-12-07 用户选的「完整版」也是这个前提）。

工作方式（每次 status 推送时调用）：
  1. 有 DEEPSEEK_API_KEY 才跑；没配就只在 status 里写一条 why，不报错。
  2. 每 interval_h 小时最多跑一次（默认 1h，用户 2026-12-08 选定）；只分析当前持仓，最多 max_pos 个。
  3. 每个币取 15m/1H/4H 最近若干根 K 线，一次性打包给模型（省 token），
     要求回严格 JSON：方向/概率/结构/是否见顶/关键位/失效位/理由。
  4. 结果写 status.ai（手机插件读），并记 state.ai_last / state.ai_hist。
  5. 影子记账：上次的判断按 4 小时后的真实价格判对错，算命中率——
     这是验证「80% 胜率」的唯一办法，不靠嘴。

成本控制：默认一次批量、只分析持仓、1 小时一次（≈¥0.7/天）；空仓不跑。usage 写进 status，手机能看。
任何异常都只记一笔，绝不影响交易主流程（插件总线本来就 isolate）。
"""
import json
import os
import re
import time
import urllib.error
import urllib.request

from .base import Plugin

SYS = (
    "你是价格行为（price action）交易分析员，只根据给定的 K 线、成交量、持仓量、"
    "资金费率判断，不编造，不预测消息面。判断必须结合量能：放量突破比缩量突破可信，"
    "缩量回调是健康回调；价格新高但量能萎缩（量价背离）要降低置信度；"
    "资金费率极端说明多空拥挤，追单要更谨慎。"
    "如果给了「大盘阶段」：启动/延续才当作趋势在走，末端意味着这段行情多半已经走完——"
    "不要把最后的顺势当启动追，也不要把刚出现的反转当延续，置信度要降。"
    "输出必须是合法 JSON，不要 markdown 代码块，不要多余文字。"
)

SCHEMA = (
    '{"regime":"一句话大盘结构","items":[{"inst":"币种","dir":"up|down|neutral",'
    '"p_up":0到1,"structure":"结构名（双顶/上升通道/区间震荡/下跌宽通道…）",'
    '"vol":"放量突破|缩量回调|量价背离|常态","topping":true或false,'
    '"confidence":0到1,"key_level":数字,"invalid":数字,'
    '"reason":"≤40字，说依据（必须提到量能）"}]}'
)


def _fmt_bars(df, n):
    """DataFrame → 紧凑文本：每行「月-日 时:分 开 高 低 收 量」。"""
    if df is None or len(df) == 0:
        return ""
    d = df.tail(int(n))
    out = []
    for ts, r in d.iterrows():
        try:
            vol = r["volume"] if "volume" in r else 0
            out.append(f"{ts:%m-%d %H:%M} {r['open']:.6g} {r['high']:.6g} "
                       f"{r['low']:.6g} {r['close']:.6g} {float(vol):.6g}")
        except Exception:
            continue
    return "\n".join(out)


def _ctx_line(api, iid):
    """每个持仓的盘口背景：24h 成交额 / 持仓量 / 资金费率。

    K 线里的成交量只管「量能形态」，这三个给模型一个绝对规模：薄盘币的放量
    只是几万美元的噪音，资金费率极端说明多空拥挤。取不到就少一行，不影响主流程。
    """
    bits = []
    price = 0.0
    try:
        t = (api.public("/api/v5/market/ticker", {"instId": iid}) or [{}])[0]
        price = float(t.get("last") or 0)
        qv = float(t.get("volCcyQuote24h") or 0)
        if not qv:
            qv = float(t.get("volCcy24h") or 0) * price
        if qv:
            bits.append(f"24h额 {qv / 1e6:.1f}M U")
    except Exception:
        pass
    try:
        oi = (api.public("/api/v5/public/open-interest",
                         {"instType": "SWAP", "instId": iid}) or [{}])[0]
        v = float(oi.get("oiCcy") or 0) or float(oi.get("oi") or 0)
        if v:
            bits.append(f"持仓量 {v:,.0f}")
    except Exception:
        pass
    try:
        fr = (api.public("/api/v5/public/funding-rate", {"instId": iid}) or [{}])[0]
        bits.append(f"资金费率 {float(fr.get('fundingRate') or 0) * 100:+.3f}%")
    except Exception:
        pass
    return " · ".join(bits)


def market_snippet(data):
    """从持仓币的 1H/4H K 线估一个「大盘阶段」，比单一 24h 窗口及时。

    样本只有持仓币（≤10 个），所以措辞是「持仓币样本」，不冒充全市场宽度。
    目的：AI 看盘以前只看单个币的 4H/1H，没有全局阶段，容易在「普涨末端」追多；
    这里把 4H/1H/24h 三层和位置/量比一起给它。取不到就返回空字符串。
    """
    try:
        from .fast import breadth_phase
    except Exception:
        return ""
    r4, r1, r24, ps, vrs = [], [], [], [], []
    for d in (data or {}).values():
        if not isinstance(d, dict):
            continue
        df4, df1 = d.get("4H"), d.get("1H")
        try:
            if hasattr(df4, "columns") and len(df4) > 7:
                c = df4["close"].astype(float)
                r4.append(float(c.iloc[-1] / c.iloc[-2] - 1))
                r24.append(float(c.iloc[-1] / c.iloc[-7] - 1))
                hi = float(df4["high"].astype(float).iloc[-6:].max())
                lo = float(df4["low"].astype(float).iloc[-6:].min())
                if hi > lo:
                    ps.append(min(1.0, max(0.0, (float(c.iloc[-1]) - lo) / (hi - lo))))
        except Exception:
            pass
        try:
            if hasattr(df1, "columns") and len(df1) > 26:
                c1 = df1["close"].astype(float)
                r1.append(float(c1.iloc[-1] / c1.iloc[-2] - 1))
                v = df1["volume"].astype(float)
                base = float(v.iloc[-25:-1].mean())
                if base > 0:
                    vrs.append(float(v.iloc[-1]) / base)
        except Exception:
            pass
    if not r4 or not r1:
        return ""
    avg4 = sum(r4) / len(r4)
    avg1 = sum(r1) / len(r1)
    avg24 = sum(r24) / len(r24) if r24 else None
    up4 = sum(1 for x in r4 if x > 0) / len(r4)
    up1 = sum(1 for x in r1 if x > 0) / len(r1)
    up24 = (sum(1 for x in r24 if x > 0) / len(r24)) if r24 else None
    pos = (sum(ps) / len(ps)) if ps else None
    volr = None
    if vrs:
        vrs.sort()
        volr = vrs[len(vrs) // 2]
    phase, label = breadth_phase(avg24, up24, avg4, up4, avg1, up1, pos, volr)
    if phase == "未知":
        return ""
    seg = [f"{label}", f"4H {avg4:+.1%}", f"1H {avg1:+.1%}"]
    if avg24 is not None:
        seg.append(f"24h {avg24:+.1%}")
    if pos is not None:
        seg.append(f"24h区间位置 {pos:.0%}")
    if volr is not None:
        seg.append(f"1h量比 {volr:.2f}x")
    return "（".join([seg[0], " / ".join(seg[1:])]) + "；样本=持仓币）"


def build_prompt(pos, data, cfg, extra=None, market=None):
    """组装给模型的 user 消息。pos 是 {inst: 仓位}，data 是 {inst: {bar: df}}。

    extra 是 {inst: "24h额 … · 持仓量 … · 资金费率 …"}，由 _ctx_line 取；
    取不到就传 None，prompt 少一行盘口背景。
    """
    extra = extra or {}
    parts = ["持仓：" + "，".join(
        f"{iid.split('-')[0]} {'多' if str(p.get('side')) == 'long' else '空'} "
        f"均价{p.get('avg_px'):.6g} 现价{p.get('mark') or 0:.6g}"
        for iid, p in list(pos.items())[:int(cfg.get("max_pos", 10))])]
    parts.append("K 线每行：月-日 时:分 开 高 低 收 量（量=合约张数，看相对放缩）")
    if market:
        parts.append("大盘阶段：" + str(market))
    n15 = int(cfg.get("bars_15m", 24))
    n1h = int(cfg.get("bars_1h", 24))
    n4h = int(cfg.get("bars_4h", 12))
    for iid in list(pos)[:int(cfg.get("max_pos", 10))]:
        d = data.get(iid) or {}
        head = f"\n## {iid}"
        ctx_line = str(extra.get(iid) or "")
        if ctx_line:
            head += f"\n盘口：{ctx_line}"
        parts.append(head)
        parts.append(f"15m:\n{_fmt_bars(d.get('15m'), n15)}")
        parts.append(f"1H:\n{_fmt_bars(d.get('1H'), n1h)}")
        parts.append(f"4H:\n{_fmt_bars(d.get('4H'), n4h)}")
    parts.append("\n按这个 JSON 结构回答：\n" + SCHEMA)
    return "\n".join(parts)


def parse_reply(text, pos):
    """从模型回复里抽 JSON 并做字段校验。坏输入返回 (None, 原因)。"""
    if not text:
        return None, "空回复"
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None, "没有 JSON"
    try:
        j = json.loads(m.group(0))
    except Exception as e:
        return None, f"JSON 解析失败 {type(e).__name__}"
    items = {}
    for it in (j.get("items") or []):
        if not isinstance(it, dict) or not it.get("inst"):
            continue
        iid = str(it["inst"])
        if pos and iid not in pos:
            # 模型可能只写币种简称，按前缀匹配回去
            hit = next((k for k in pos if k.split("-")[0] == iid.split("-")[0]), None)
            if not hit:
                continue
            iid = hit
        d = str(it.get("dir") or "").lower()
        if d not in ("up", "down", "neutral"):
            d = "neutral"
        try:
            p_up = float(it.get("p_up"))
        except (TypeError, ValueError):
            p_up = None
        if p_up is not None:
            p_up = min(1.0, max(0.0, p_up))
        try:
            conf = min(1.0, max(0.0, float(it.get("confidence"))))
        except (TypeError, ValueError):
            conf = None
        items[iid] = {
            "dir": d,
            "p_up": round(p_up, 3) if p_up is not None else None,
            "structure": str(it.get("structure") or "")[:24],
            "vol": str(it.get("vol") or "")[:16],
            "topping": bool(it.get("topping")),
            "confidence": round(conf, 3) if conf is not None else None,
            "key_level": it.get("key_level"),
            "invalid": it.get("invalid"),
            "reason": str(it.get("reason") or "")[:60],
        }
    if not items:
        return None, "items 为空"
    return {"regime": str(j.get("regime") or "")[:60], "items": items}, ""


def _get(url, key, body, timeout):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                 "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "ignore"))


def eval_shadow(hist, candles_1h, now, horizon_h):
    """影子记账：到期的历史判断用 1 小时 K 线判对错。

    hist 每条：{inst, t, dir, p_up, price, done?}。
    返回 (新 hist, 命中率 dict)。只判 up/down，neutral 不计。
    """
    out, done, correct = [], 0, 0
    horizon = float(horizon_h) * 3600
    for h in hist:
        h = dict(h)
        if not h.get("done") and now - float(h.get("t") or 0) >= horizon:
            want = float(h.get("price") or 0)
            df = (candles_1h or {}).get(h.get("inst"))
            price_after = None
            if df is not None and len(df):
                try:
                    target = float(h["t"]) + horizon
                    idx = [ts.timestamp() for ts in df.index]
                    k = min(range(len(idx)), key=lambda i: abs(idx[i] - target))
                    price_after = float(df["close"].iloc[k])
                except Exception:
                    price_after = None
            if price_after is not None and want > 0:
                d = h.get("dir")
                if d in ("up", "down"):
                    ok = (price_after > want) if d == "up" else (price_after < want)
                    h["price_after"] = round(price_after, 8)
                    h["correct"] = bool(ok)
                    h["done"] = True
                    done += 1
                    correct += 1 if ok else 0
        if h.get("done"):
            correct += 0
        out.append(h)
    graded = [h for h in out if h.get("done")]
    hit = {"n": len(graded),
           "correct": sum(1 for h in graded if h.get("correct")),
           "rate": None}
    if hit["n"]:
        hit["rate"] = round(hit["correct"] / hit["n"], 3)
    return out[-120:], hit


class Aipa(Plugin):
    name = "aipa"
    order = 60
    version = "0.2"
    desc = "AI 价格行为分析（方向概率/见顶/大盘阶段），只写 status 不下单"

    # ---------- 单次调用 ----------
    def _run(self, api, pos, st, c):
        key = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
        if not key:
            return {"ok": False, "why": "未配置 DEEPSEEK_API_KEY", "t": int(time.time())}
        data, fails = {}, 0
        for iid in list(pos)[:int(c.get("max_pos", 10))]:
            d = {}
            for bar, lim in (("15m", 96), ("1H", 72), ("4H", 48)):
                try:
                    d[bar] = api.candles(iid, bar, lim)
                except Exception:
                    fails += 1
            data[iid] = d
        got = 0
        for d in data.values():
            for df in d.values():
                try:
                    if df is not None and len(df):
                        got += 1
                except Exception:
                    pass
        if not got:
            return {"ok": False, "why": "K 线取不到", "t": int(time.time())}

        extra = {}
        for iid in list(pos)[:int(c.get("max_pos", 10))]:
            try:
                extra[iid] = _ctx_line(api, iid)
            except Exception:
                extra[iid] = ""
        prompt = build_prompt(pos, data, c, extra, market_snippet(data))
        t0 = time.time()
        try:
            j = _get(c.get("base_url", "https://api.deepseek.com").rstrip("/")
                     + "/chat/completions", key,
                     {"model": c.get("model", "deepseek-chat"),
                      "messages": [{"role": "system", "content": SYS},
                                   {"role": "user", "content": prompt}],
                      "temperature": 0.2,
                      "max_tokens": int(c.get("max_tokens", 900)),
                      "response_format": {"type": "json_object"}},
                     float(c.get("timeout", 30)))
        except Exception as e:
            return {"ok": False, "why": f"模型调用失败 {type(e).__name__}", "t": int(time.time())}
        content = ""
        try:
            content = j["choices"][0]["message"]["content"]
        except Exception:
            pass
        parsed, why = parse_reply(content, pos)
        usage = (j.get("usage") or {}) if isinstance(j, dict) else {}
        tokens_in = int(usage.get("prompt_tokens") or 0)
        tokens_out = int(usage.get("completion_tokens") or 0)
        cost = (tokens_in * float(c.get("price_in_cny", 2.0)) +
                tokens_out * float(c.get("price_out_cny", 8.0))) / 1e6
        if not parsed:
            return {"ok": False, "why": why, "t": int(time.time()),
                    "raw": str(content)[:200]}
        return {"ok": True, "t": int(time.time()),
                "model": c.get("model", "deepseek-chat"),
                "regime": parsed["regime"], "items": parsed["items"],
                "tokens_in": tokens_in, "tokens_out": tokens_out,
                "cost_cny": round(cost, 4),
                "latency_s": round(time.time() - t0, 1),
                "candle_fail": fails}

    # ---------- 状态钩子 ----------
    def on_status(self, payload=None, state=None, api=None, pos=None, **kw):
        c = self.cfg
        st = state if isinstance(state, dict) else {}
        now = time.time()
        pos = pos or {}
        last = st.get("ai_last") or {}
        key = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
        if not key:
            # 没配 Key 不算故障：明确写出来，手机面板会显示「未配置」
            self.count("no_key")
            if payload is not None:
                payload["ai"] = last or {"ok": False,
                                          "why": "未配置 DEEPSEEK_API_KEY（加到 GitHub secrets 后下一段对监控生效）",
                                          "t": int(now)}
            return {}
        interval = float(c.get("interval_h", 1)) * 3600
        run = bool(pos) and api is not None and \
            now - float(last.get("t") or 0) >= interval
        if run:
            res = self._run(api, pos, st, c)
            res["interval_h"] = float(c.get("interval_h", 1))
            res["horizon_h"] = float(c.get("shadow_horizon_h", 4))
            # 影子记账：用本次已经抓到的 1H K 线判上次的对错
            hist = st.get("ai_hist") or []
            # 补一条本次判断
            if res.get("ok"):
                for iid, it in (res.get("items") or {}).items():
                    if iid in pos and it.get("dir") in ("up", "down"):
                        hist.append({"inst": iid, "t": int(now), "dir": it["dir"],
                                     "p_up": it.get("p_up"),
                                     "price": float(pos[iid].get("mark") or 0)})
            try:
                c1h = {}
                for iid in {h.get("inst") for h in hist if not h.get("done")}:
                    if iid:
                        try:
                            c1h[iid] = api.candles(iid, "1H", 168)
                        except Exception:
                            pass
                hist, hit = eval_shadow(hist, c1h, now, c.get("shadow_horizon_h", 4))
                res["hit"] = hit
                st["ai_hist"] = hist
            except Exception as e:
                res["hit"] = None
                self.log(f"  aipa 影子记账失败: {type(e).__name__}")
            # 见顶/见底提醒：只提示，不动作
            alerts = []
            for iid, it in (res.get("items") or {}).items():
                p = pos.get(iid) or {}
                long_ = str(p.get("side")) == "long"
                if it.get("topping") and long_:
                    alerts.append(f"{iid.split('-')[0]} 多单见顶信号")
                if it.get("topping") and not long_:
                    pass
                if it.get("structure") and "底" in it["structure"] and not long_:
                    alerts.append(f"{iid.split('-')[0]} 空单见底信号")
            res["alerts"] = alerts
            st["ai_last"] = res
            self.count("runs")
            if res.get("ok"):
                self.count("ok")
                self.log(f"  AI 分析完成：{len(res.get('items') or {})} 仓 · "
                         f"{res.get('latency_s')}s · ~¥{res.get('cost_cny')}")
            else:
                self.count("fail")
                self.log(f"  AI 分析未完成：{res.get('why')}")
        if payload is not None:
            payload["ai"] = st.get("ai_last") or {"ok": False,
                                                  "why": "尚未运行（等下一轮 status）",
                                                  "t": int(now)}
        return {}


PLUGIN = Aipa
