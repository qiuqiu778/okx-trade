# 对接 OKX API 的操作手册

## 第 0 步：先解决网络（绕不过去）

这台手机连不上 OKX：`www.okx.com` 的 DNS 被解析到 `169.254.0.2`，
`okx.com` 的 TLS 握手直接被 RST。**不是代码问题，是链路问题**。

两条路：

| 方案 | 优点 | 缺点 |
|---|---|---|
| 境外 VPS（香港/新加坡，1核1G 够用） | 7×24 稳定，延迟 20-40ms | 要花钱（约 ¥30-60/月） |
| 手机全局代理 | 零成本 | 断网/息屏就停，不适合实盘 |

真要跑实盘，选 VPS。手机可以做研究和看盘。

## 第 1 步：建 API Key

1. OKX → 账户 → API → 创建 API Key（建议先开**子账户**，别用主账户）
2. 权限只勾：**读取 + 交易**。提币**绝对不要勾**。
3. 绑定 IP 白名单：填 VPS 的公网 IP
4. 保存三样东西：API Key、Secret Key、Passphrase（Passphrase 是创建时自己设的密码）

> Secret Key 和 Passphrase 只在创建时显示一次。丢了只能重建。

**不要把这些值发到聊天里。** 写进环境变量，代码从 `os.environ` 读。

## 第 2 步：配环境

```bash
# VPS 上
apt update && apt install -y python3 python3-pip git
pip3 install pandas numpy
mkdir -p /opt/trade && cd /opt/trade
# 把 okxgrid 整个目录拷过来（scp 或 git）
```

配密钥，**不要写进代码文件**：

```bash
cat > /opt/trade/.env <<'EOF'
OKX_API_KEY=你的key
OKX_SECRET_KEY=你的secret
OKX_PASSPHRASE=你的passphrase
OKX_DEMO=1
EOF
chmod 600 /opt/trade/.env
```

运行时加载：

```bash
set -a; source /opt/trade/.env; set +a
```

## 第 3 步：按顺序验证（一步都不能跳）

**3.1 公开接口自检**（不需要 Key）

```bash
cd /opt/trade/okxgrid && python3 okx.py
```

应该打印服务器时间、合约参数、最近几根 4H K 线。这一步不通，后面都别谈。

**3.2 账户自检**（需要 Key）

```bash
set -a; source /opt/trade/.env; set +a
python3 okx.py
```

多打印余额和持仓。如果报 `50111`（IP 不在白名单）或 `50113`（签名错），
先查这两项。

**3.3 只看信号，不下单**

```bash
python3 live.py --check --demo
```

会打印：现价、bias、信号（+1/-1/0）、当前持仓、目标持仓、差额、张数。
**这一行是核对逻辑的关键**，张数对不对自己算一遍：`目标BTC / 0.01 = 张数`。

**3.4 模拟盘真实下单**

```bash
python3 live.py --demo --send
```

模拟盘余额是虚拟的，可以随便跑。确认成交、持仓、手续费都对得上。

**3.5 连续跑**

```bash
python3 live.py --demo --send --loop
```

用 `systemd` 或 `nohup` 挂后台。每根 4H K 线收盘后 5 秒触发一次。

## 第 4 步：实盘前的检查清单

- [ ] 模拟盘连续跑了至少 2 周，信号和实际成交一致
- [ ] 张数换算核对过（1 张 BTC-USDT-SWAP = 0.01 BTC）
- [ ] 佣金费率确认过（默认 taker 0.05%，大客户档位不同）
- [ ] 止损逻辑确认过：`ATR` 止损在实盘里是"下次触发时市价平仓"，不是挂单
- [ ] 有 `STOP_TRADING` 文件应急：`touch STOP_TRADING` 立刻停手
- [ ] 初始资金是**亏光也不影响生活**的钱
- [ ] 杠杆先用 1 倍，跑稳了再谈加

## 代码结构

```
okx.py    签名、REST 客户端、下单/查仓/查余额
live.py   每根 K 线算信号 -> 对账 -> 下单（默认 dry-run）
engine.py 回测引擎（live 复用了同样的信号公式）
```

**关键复用**：`live.py` 里的 `ema_bias()` 和回测里 `EMACross` 用的是同一个公式，
所以回测和实盘的信号一定一致。这是当初把信号计算独立出来的原因。

## 常见错误码

| code | 含义 | 怎么办 |
|---|---|---|
| 50111 | 签名错误 / IP 不在白名单 | 检查 timestamp 格式、IP 白名单 |
| 50113 | 签名无效 | 检查 Secret 有没有多余空格 |
| 51000 | 参数错误 | 检查 sz 是否满足 lotSz/minSz |
| 51008 | 余额不足 | 检查 tdMode（cross/isolated）和保证金 |
| 51121 | 张数不是整数倍 | `round_sz()` 已经处理，检查 lotSz |

## 不能承诺的部分

- 这套代码**没有在真实 OKX 上验证过**（本机网络不通），所以第 3 步的验证必须走完
- 回测结果不含真实滑点和盘口冲击，实盘大概率比回测差
- 4 年样本、6 个币，不足以证明策略长期有效
