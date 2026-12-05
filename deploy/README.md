# VPS 部署手册

## 选机器

| 项 | 建议 |
|---|---|
| 地区 | **香港 / 新加坡 / 日本**。国内机房一样被墙，别买 |
| 配置 | 1 核 1G 内存足够（策略每 4 小时才算一次） |
| 系统 | Ubuntu 22.04 或 24.04 |
| 带宽 | 1M 就够，不跑行情推送 |
| 价格 | 轻量服务器约 ¥24-60/月 |

常见选择：腾讯云轻量（香港）、阿里云轻量（香港）、Vultr、DigitalOcean、搬瓦工。

**不需要开放任何入站端口**，程序只出不进。

## 上传代码

在手机或电脑上（`okxgrid-20261206.tar.gz` 已含历史数据）：

```bash
scp okxgrid-20261206.tar.gz root@你的VPS_IP:/root/
ssh root@你的VPS_IP
tar -xzf okxgrid-20261206.tar.gz -C /root/
```

## 安装

```bash
cd /root/okxgrid
bash deploy/setup.sh
```

脚本会做六件事：装依赖 → 拷到 `/opt/okx-trade` → 建虚拟环境 → 生成 `/etc/okx-trade.env` →
跑网络自检 → 装 systemd 服务并设为开机自启。

## 配密钥

```bash
nano /etc/okx-trade.env
```

```ini
OKX_API_KEY=你的key
OKX_SECRET_KEY=你的secret
OKX_PASSPHRASE=你的passphrase
OKX_DEMO=1
EXTRA_ARGS=
```

`EXTRA_ARGS` 留空 = **dry-run，只记录不下单**。这是刻意的默认值。

## 验证顺序（一步都别跳）

```bash
# 1. 网络：必须看到 TLS OK
/opt/okx-trade/.venv/bin/python /opt/okx-trade/netcheck.py

# 2. 只看信号
/opt/okx-trade/deploy/ctl.sh check

# 3. 模拟盘账户对账
/opt/okx-trade/deploy/ctl.sh check --demo
```

第 2 步会打印现价、bias、信号、当前持仓、目标持仓、张数。
**自己核对一遍**：`目标 BTC ÷ 0.01 = 张数`。

## 进入模拟盘下单

改 `/etc/okx-trade.env`：

```ini
OKX_DEMO=1
EXTRA_ARGS=--demo --send
```

```bash
/opt/okx-trade/deploy/ctl.sh restart
/opt/okx-trade/deploy/ctl.sh logs
```

## 日常命令

| 做什么 | 命令 |
|---|---|
| 启动 | `ctl.sh start` |
| 停止（写熔断标记） | `ctl.sh stop` |
| 清除熔断 | `ctl.sh resume` |
| 重启 | `ctl.sh restart` |
| 状态 | `ctl.sh status` |
| 看日志 | `ctl.sh logs 100` |
| 只看信号 | `ctl.sh check` |

（`ctl.sh` 全路径 `/opt/okx-trade/deploy/ctl.sh`，可以 `alias ctl=/opt/okx-trade/deploy/ctl.sh`）

## 实盘

确认模拟盘跑了至少两周、对账无误后：

```ini
OKX_DEMO=0
EXTRA_ARGS=--send --confirm-live
```

```bash
/opt/okx-trade/deploy/ctl.sh restart
```

代码里有三道闸：`--send` + `--confirm-live` 双确认、`STOP_TRADING` 文件、回撤 35% 熔断。

## 故障排查

| 现象 | 原因 | 处理 |
|---|---|---|
| `[NET] timed out` | VPS 到 OKX 不通 | 换地区；`netcheck.py` 定位 |
| `[50111]` | IP 不在白名单 | 把 VPS 公网 IP 加进 API 白名单 |
| `[50113]` | 签名错 | 检查 Secret 有没有多余空格/换行 |
| `[51008]` | 余额不足 | 检查 `tdMode`（代码用 cross 全仓） |
| 日志停在"休眠" | 正常 | 它在等下一根 4H K 线收盘 |
| 反复重启 | 鉴权错误 | `journalctl -u okx-trade -n 50` 看原因 |

## 升级代码

```bash
# 本地重新打包后
scp okxgrid-*.tar.gz root@IP:/root/
ssh root@IP 'tar -xzf /root/okxgrid-*.tar.gz -C /root/ && bash /root/okxgrid/deploy/setup.sh'
```

`setup.sh` 不会覆盖已有的 `/etc/okx-trade.env`，密钥安全。
