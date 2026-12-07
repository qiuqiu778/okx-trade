"""插件总线：把「加速 / 决策 / 监控 / 分析」四类能力挂到交易进程上。

为什么要插件化（而不是继续往 trader.py 里堆 if）：
  trader.py 已经 1400 行，m15_live.py 又 370 行，每加一个「过滤/统计/告警」
  就要在 run_once 里插一段，最后没人敢动——这也是 12-06 那次「两套出场逻辑打架」
  的根因。插件把「看盘、算账、报警、加缓存」这些**不影响下单正确性**的东西
  隔离开：即使某个插件炸了，仓位管理、止盈止损、开仓逻辑照常跑。

用法（调用方）：
    import plugins as P
    P.load(cfg, api, log)          # 进程启动一次
    P.attach_state(state)          # 每次要用 state 的钩子之前挂上
    P.emit("candidate", inst=..., ev=..., frames=..., ret24=...)
    need = P.need(base_need)       # 合并各插件对门槛的建议
    verdict = P.decide(inst=..., ...)   # 合并否决/仓位系数
    P.hooks_for_status(payload)    # 让插件往 status.json 里加字段

开关：CFG["plugins"]，见 DEFAULT_CFG。任何插件都可以单独关掉，
关掉后调用方要走**不依赖插件**的原有代码路径（不能变成没插件就不能交易）。
"""
import threading
import traceback

from .base import Plugin

# 插件默认参数。CFG["plugins"] 里的同名子字典做浅合并覆盖。
DEFAULT_CFG = {
    "enabled": ["fast", "think", "sense", "trail", "radar", "analysis", "aipa"],
    "fast": {
        "workers": 8,            # 并行抓 K 线的线程数（IO 密集，8 个够）
        "max_req_per_sec": 12,   # 匀速放行：OKX 行情限 40 次/2 秒，12 次/秒留足余量
        "meta_ttl": 300,         # 合约参数缓存 5 分钟（一天也不变，纯为省请求）
        "ticker_ttl": 60,        # 全市场 tickers 缓存 1 分钟
        "bar_pad_sec": 2,        # K 线缓存到「下一根收线 +2 秒」，保证不漏新 bar
        "skip_legacy_scan": True,  # m15 模式下跳过老的 4H 全池扫描（省 ~60 次请求）
    },
    "think": {
        # 同方向最多几个仓。0 = 不限（用户 2026-12-07 要求「开仓多空不可限制」）；
        # 方向不再靠数量硬拦，改由 sense 插件按盘感裁决。
        "max_same_side": 0,
        "chop_need": 7,          # 震荡市把门槛从 6/7 提到 7/7
        "chop_avg24": 0.006,     # 24h 平均涨跌幅低于 0.6% 且上涨占比 40%-60% 算震荡
        "edge_min_n": 12,        # 至少这么多笔才看滚动期望
        "edge_warn_r": 0.0,      # 滚动期望 < 0 → 仓位打 5 折
        "edge_halt_r": -0.20,    # 滚动期望 < -0.2R → 暂停开新仓（自动恢复）
        "coin_min_n": 3,         # 单币样本 ≥ 3 笔才看它的战绩
        "coin_halt_r": -0.60,    # 单币平均 < -0.6R → 该币停 24 小时
        "coin_halt_h": 24,
        "risk_scale": True,      # 允许按滚动期望缩放仓位
        # 两道「只会减少成交」的闸门（2026-12-08 拆成可单独关）：
        "edge_gate": True,       # 滚动期望 < edge_halt_r → 暂停开新仓
        "coin_gate": True,       # 单币 3 笔均值 < coin_halt_r → 该币停 coin_halt_h 小时
        # 模拟盘专用（用户 2026-12-08 决定）：OKX_DEMO=1 时自动关掉上面两道闸门。
        # 理由：① 模拟盘不需要保护资金，需要的是成交样本；
        #       ② 按笔数滚动的闸门停机后没有新成交 → 窗口冻结 → 永远恢复不了（死锁）。
        # 上真钱（OKX_DEMO=0）自动恢复；仓位缩放/敞口/日亏/回撤熔断不受影响。
        "demo_gates_off": True,
    },
    "sense": {
        "bull_avg24": 0.012,     # 24h 平均 ≥ 1.2% 且上涨占比 ≥ 60% → 强多头，不做空
        "bull_up": 0.60,
        "bear_avg24": -0.012,    # 反向：≤ -1.2% 且 ≤ 40% → 强空头，不做多
        "bear_up": 0.40,
        "mild_avg24": 0.004,     # 轻度逆盘感：|平均| ≥ 0.4% 且方向相反 → 仓位打 5 折
        "mild_scale": 0.5,
        "gross_mult": 18.0,      # 敞口上限倍数（和 CFG.max_gross_hi 一致，缺省时用）
    },
    # 出场管理（2026-12-08 研究后加，见 plugins/trail.py 与 NOTES）：
    # 只收紧不放宽——插件返回的锁定档位和 ROI 阶梯取较大值，关掉/炸掉都退回原规则。
    "trail": {
        "mode": "tier",       # tier(默认,等于不改) | hybrid(保本+棘轮+ATR) | chandelier
        "breakeven_r": 0.5,   # 浮盈 ≥ 0.5R → 止损至少到成本
        "ratchet_from_r": 1.0,  # 浮盈 ≥ 1R 起锁住峰值浮盈的 ratchet_frac
        "ratchet_frac": 0.333,
        "atr_mult": 3.0,      # Chandelier：峰值价 − 3×ATR（LeBeau 原始参数）
        "cap_tp_frac": 0.85,  # 锁定位不超过止盈的 85%
        # 分批止盈（2026-12-08 用户选定）：到 1R 先平 50%，剩余仓位继续用阶梯追踪
        "partial": {
            "enabled": True,
            "at_r": 1.0,          # 浮盈到 1R 触发
            "frac": 0.5,          # 平掉的比例
            "lock_roi": 0.0,      # 减仓后剩余仓位止损（保证金 ROI，0=保本）
            "ai_conf": 0.6,       # AI 结论置信度 ≥ 这个值才提前落袋
            "ai_min_roi": 0.25,   # 但至少要有 25% 保证金浮盈
            "ai_frac": 0.5,
        },
        # AI 出场收紧：AI 判断见顶/反向 → 移动止盈起点提前（只收紧，不放宽）
        "ai_exit": {
            "enabled": True,
            "conf": 0.6,
            "trail_start_cap": 0.20,  # 30-40x 档原本 35% 起移损 → 提前到 20%
            "max_age_min": 90,        # AI 结果超过 90 分钟就不用了（aipa 每小时一次）
        },
    },
    "radar": {
        "near_miss": True,       # 记录「差 1 票」的机会
        "followup_bars": [16, 96],   # 记录后 4 小时 / 24 小时的价格变化（用来看门槛严不严）
        "keep": 40,              # state 里最多留多少条近失记录
        "stale_min": 20,         # 15m 数据超过 20 分钟没更新 → 告警
    },
    "analysis": {
        "min_n": 5,              # 样本少于这个数只显示笔数，不下结论
        "out_dir": "out",        # 日报写这里
    },
    # AI 价格行为分析：只写 status 给手机看，不下单（要配 DEEPSEEK_API_KEY 才跑）。
    "aipa": {
        # 2026-12-08 用户选「1 小时一次」：约 ¥0.7/天（7 个持仓时），
        # 面板上的方向/结构/见顶结论每小时刷新一次；只有持仓非空时才跑，空仓不花钱。
        "interval_h": 1,
        "max_pos": 10,               # 最多分析几个持仓
        "model": "deepseek-chat",
        "base_url": "https://api.deepseek.com",
        "bars_15m": 24, "bars_1h": 24, "bars_4h": 12,   # 每周期给模型几根 K 线
        "max_tokens": 900,
        "timeout": 30,
        "price_in_cny": 2.0,         # 仅用于展示成本估算（元/百万 token）
        "price_out_cny": 8.0,
        "shadow_horizon_h": 4,       # 按 4 小时后的价格判对错（影子命中率）
    },
}


def deep_merge(base, over):
    """只对 dict 做一层递归合并，其它类型直接覆盖。"""
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


class Bus:
    def __init__(self, cfg=None, api=None, log=None):
        self.cfg = deep_merge(DEFAULT_CFG, cfg or {})
        self.api = api
        self.log = log
        self.state = None
        self.plugins = []
        self.errors = {}         # 插件名 -> 最近一次异常摘要
        self.error_n = 0
        self.events = 0
        self.t0 = None           # 第一次 emit 的时间（算一轮耗时）

    # ---------- 注册 ----------
    def add(self, plugin):
        plugin.bus = self
        self.plugins.append(plugin)
        self.plugins.sort(key=lambda p: (p.order, p.name))
        return plugin

    def get(self, name):
        for p in self.plugins:
            if p.name == name:
                return p
        return None

    def attach(self, state):
        """挂上当前 state（插件直接读 bus.state 即可，不用层层传参）。"""
        self.state = state
        return state

    # ---------- 事件 ----------
    def emit(self, event, **payload):
        """触发事件。返回 {插件名: 返回值}；任何插件抛异常都只记一笔，不上抛。"""
        if self.t0 is None:
            self.t0 = _now()
        out = {}
        for p in self.plugins:
            fn = getattr(p, "on_" + event, None)
            if fn is None:
                continue
            try:
                r = fn(**payload)
            except Exception as e:
                self.error_n += 1
                self.errors[p.name] = f"{type(e).__name__}: {e}"
                if self.log:
                    last = traceback.format_exc().strip().splitlines()[-1]
                    self.log(f"    插件 {p.name}.on_{event} 异常（已跳过）: {last}")
                continue
            if isinstance(r, dict):
                out[p.name] = r
        self.events += 1
        return out

    # ---------- 合并型钩子 ----------
    def need(self, base, breadth=None):
        """合并各插件对「几个指标同向」的建议。取**最大值**：只会更严，不会更松。

        breadth = 大盘状态（avg24 / up_ratio / regime），think 用它判断震荡市。
        """
        need = int(base)
        why = []
        for name, r in self.emit("need", base=base, breadth=breadth).items():
            v = r.get("need")
            if isinstance(v, int) and v > need:
                need = v
                why.append(r.get("why") or name)
        return need, why

    def decide(self, **kw):
        """合并开单裁决：任何插件 veto 就否决；size_mult 相乘；reasons 汇总。"""
        verdict = {"veto": "", "size_mult": 1.0, "reasons": [], "by": {}}
        for name, r in self.emit("decide", **kw).items():
            if not isinstance(r, dict):
                continue
            v = r.get("veto")
            if v and not verdict["veto"]:
                verdict["veto"] = str(v)
            sm = r.get("size_mult")
            if isinstance(sm, (int, float)) and 0 < sm <= 2:
                verdict["size_mult"] *= float(sm)
                if sm != 1.0:
                    verdict["reasons"].append(f"{name}仓位×{sm:g}")
            verdict["by"][name] = r
        verdict["size_mult"] = round(min(verdict["size_mult"], 2.0), 3)
        return verdict

    def summary(self):
        return {"events": self.events, "errors": self.error_n, "last_error": self.errors,
                "plugins": [p.summary() for p in self.plugins]}

    def close(self):
        self.emit("exit", reason="")
        self.plugins = []


def _now():
    import time
    return time.time()


# ---------------- 单例入口 ----------------
_LOCK = threading.Lock()
_BUS = None


def load(cfg=None, api=None, log=None, force=False):
    """加载插件（进程内只真正加载一次；测试可用 force=True 重建）。"""
    global _BUS
    with _LOCK:
        if _BUS is not None and not force:
            return _BUS
        # 注意：调用方传的是**整份交易 CFG**，里面还有 "fast": 48 这种同名字段
        # （EMA 快线周期）。直接合并会把插件配置覆盖成 int，所以只取 plugins 子树。
        pc = {}
        if isinstance(cfg, dict):
            if isinstance(cfg.get("plugins"), dict):
                pc = cfg["plugins"]
            else:
                pc = cfg
        bus = Bus(pc, api, log)
        pcfg = bus.cfg
        enabled = pcfg.get("enabled") or []
        # 每个插件单独 try：某个插件 import 失败不能拖垮交易进程
        for name in enabled:
            try:
                mod = __import__(f"plugins.{name}", fromlist=["*"])
                cls = getattr(mod, "PLUGIN", None) or getattr(mod, "PLUGIN_CLASS")
                if cls is None:
                    raise RuntimeError("模块里没有 PLUGIN 类")
                bus.add(cls(pcfg.get(name) or {}))
            except Exception as e:
                bus.errors[name] = f"加载失败 {type(e).__name__}: {e}"
                bus.error_n += 1
                if log:
                    log(f"插件 {name} 加载失败（跳过）: {type(e).__name__}: {e}")
        _BUS = bus
        bus.emit("start", cfg=cfg or {}, api=api)
        return bus


def bus():
    """拿当前总线；没初始化时返回 None（调用方必须能容忍 None）。"""
    return _BUS


def get(name):
    b = _BUS
    if b is None:
        return None
    return b.get(name)


def emit(event, **payload):
    b = _BUS
    return b.emit(event, **payload) if b else {}


def attach_state(state):
    if _BUS is not None:
        _BUS.attach(state)
    return state


def need(base, breadth=None):
    b = _BUS
    return b.need(base, breadth) if b else (int(base), [])


def decide(**kw):
    b = _BUS
    if b is None:
        return {"veto": "", "size_mult": 1.0, "reasons": [], "by": {}}
    return b.decide(**kw)


def summary():
    b = _BUS
    if b is None:
        return {"events": 0, "errors": 0, "last_error": {}, "plugins": []}
    return b.summary()


def reset():
    """测试用：清掉单例。"""
    global _BUS
    _BUS = None


__all__ = ["Plugin", "Bus", "load", "bus", "get", "emit", "attach_state",
           "need", "decide", "summary", "reset", "DEFAULT_CFG", "deep_merge"]
