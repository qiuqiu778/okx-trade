"""策略注册表。

CFG["strategy"] 选主动略，CFG["shadow"] 选影子策略（只记账、不下单）。

为什么不用 plugins/ 那套 Bus：Bus 里的插件是「大家都跑、结果合并」，
策略是「只跑一个」。两者的出错语义也不同——插件坏了交易照跑，策略坏了就不开单。
所以单独一套注册表，别混用。
"""
_REG = {}


def register(cls):
    _REG[cls.name] = cls
    return cls


def names():
    return sorted(_REG)


def get(name, cfg=None):
    cls = _REG.get(name)
    if cls is None:
        raise KeyError(f"没有这个策略：{name}（可选 {names()}）")
    return cls(cfg)


def reset():
    _REG.clear()
    _load_builtin()


def _load_builtin():
    from . import m15, ema, xsm  # noqa: F401  内置策略在这里注册


_load_builtin()
