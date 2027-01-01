# Metaculus 预测机器人

每 10 分钟看一次有没有新题，有就查资料、给概率、提交，并留一条私密评论（比赛规则要求）。

用你自己的 Claude 订阅运行，不另收费，但和你平时聊天共用额度。现在的设置按 Claude Pro 调过。

## 它怎么省额度

| 比赛 | 模型 | 怎么跑 |
|---|---|---|
| Spring 2027 正式赛 | Opus | 每题 1 次，最多查 10 次资料 |
| Market Pulse（每季度） | Opus | 每题 1 次，只在截止前 8 小时内做，因为只有截止时的预测算分 |
| MiniBench（每两周） | Sonnet | 每题 1 次，本周用量到 6 就停 |

- 全部比赛合起来，本周用量到 16 就停。这个数是同样的工作按 API 价格估算的美元数，只用来计量，不会扣钱。在 `config.json` 里改 `week_budget_usd`。
- 额度用完就等重置，重置后自动继续。
- 如果订阅额度用完、要动用 usage credits，它会立刻停下，不花钱。最稳妥的做法是在 claude.ai 的 Settings › Usage 里把 usage credits 关掉。
- 升级到 Max 以后，可以把 `runs` 改成 3，把 `week_budget_usd` 调高。

## 要填的密钥

在仓库的 Settings → Secrets and variables → Actions 里新建。名字要完全一样。

| 名字 | 必填 | 从哪里来 |
|---|---|---|
| `METACULUS_TOKEN` | 是 | Metaculus 的 Settings → My Forecasting Bots → Create Bot，复制 API Key |
| `CLAUDE_CODE_OAUTH_TOKEN` | 是 | 在自己电脑上装好 Claude Code，运行 `claude setup-token`。一年有效 |
| `GEMINI_API_KEY` | 建议 | Google AI Studio 的免费密钥，多一票。Claude 额度用完时，它会在截止前给有历史数据的数字题兜底 |
| `OPENROUTER_API_KEY` | 否 | 按量收费的备用，不填就不会用 |

密钥只填在这里，不要发给任何人，也不要贴进聊天。

## 启动

1. Actions → Forecast → Run workflow，选 `check`，确认登录都正常。
2. 再运行一次，选 `test`，它会去不计分的测试区提交一次。
3. 之后自动运行，不用管。暂停：Actions → Forecast → 右上角菜单 → Disable workflow。

## 安全

- 模型只能搜索和打开网页，不能运行命令，所以网页里的恶意内容读不到你的密钥。
- 仓库要设成公开，GitHub 才不限运行时长。日志里不会出现任何预测内容或密钥。

## 规则提醒

- 一个人只能有一个参加评奖的机器人。
- 不能看了它对未结束题目的预测再去改程序或手动重跑。改进只能基于已经结束的题。
- 公开仓库 60 天没有改动，GitHub 会停掉定时运行，到时候手动重新启用。

## 测试

`pip install pytest && python -m pytest -q tests`，全程用假的网站和假的模型，不联网、不花钱。
