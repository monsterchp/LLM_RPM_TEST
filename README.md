# LLM RPM 测试工具

一个桌面应用：填入 LLM 服务的 Base URL 和 API Key，即可列出该服务的所有模型（也可手动输入模型名），测试模型的 **RPM（Requests Per Minute）**，并在日志区实时显示与 LLM 收发的数据和测试步骤。

## 功能

- **列出模型**：调用 `GET /v1/models` 获取服务所有模型（Anthropic 自动翻页）；也可直接手动输入模型名
- **压测模式（固定并发，闭环）**：在设定时长内以设定并发数持续发请求，统计成功 / 429 限流 / 错误次数，得出实际可达 RPM、TPM、延迟 p50/p95/p99、首个 429 出现位置
- **目标 RPM 模式（匀速，开环）**：按设定的 RPM 匀速发请求，不受响应延迟影响，用于验证"能否稳定跑到 X RPM"；支持阶梯递增，自动找出出现 429 的速率拐点
- **单次模式**：顺序发送少量流式请求，测量首字节时间（TTF）、首 token 时间、总时长、输出 token 速度（含预热请求，避免 TLS 握手干扰）
- **服务端限额**：自动采集 `x-ratelimit-*` / `anthropic-ratelimit-*` 响应头，在报告中显示服务端声明的 RPM / TPM 限额
- **实时日志**：请求体 / 响应体（脱敏、超长截断）、步骤、限流与错误分级着色显示
- **结果导出**：测试完成后可导出 JSON（配置 + 报告 + 每请求明细）或 CSV（每请求明细），不含 API Key
- **双格式支持**：OpenAI 兼容（OpenAI / OpenRouter / DeepSeek / vLLM / Ollama 等）与 Anthropic 原生（`x-api-key` + `anthropic-version`）

## 安装与运行

```bash
pip install -r requirements.txt
python main.py
```

要求 Python 3.10+（使用了 `X | None` 联合类型语法）。

## 使用步骤

1. 填入 **Base URL**（如 `https://api.openai.com`、`https://api.anthropic.com`、`http://localhost:11434`），或从下拉框选择 `base_urls.csv` 中的预设（会同时填入 API Key）。URL **没有路径时**自动补 `/v1`；已带路径（如 `https://ark.cn-beijing.volces.com/api/v3`、`https://openrouter.ai/api/v1`）则原样使用。
2. 填入 **API Key**（手动输入的 Key 默认仅存于内存、不进日志；点 **保存到 CSV** 才会写入 `base_urls.csv`）。
3. 选择 **API 格式**（OpenAI 兼容 / Anthropic 原生 / 自动识别）。
4. 点 **列出模型**，从下拉框选模型，或直接输入模型名。模型很多时可在 **名称过滤** 输入关键词（如 `deepseek`，不区分大小写，空格分隔多个关键词需同时包含），下拉框只列出匹配的模型。
5. 选 **模式**，设置参数：
   - 压测模式：时长（秒）、并发数
   - 目标 RPM 模式：时长（秒）、目标 RPM、阶梯步长 RPM（0 = 不递增）、每阶秒数、最大在途请求数
   - 单次模式：请求次数（≤50）。切到单次模式时 max_tokens 自动改为 1024、请求内容自动改为长输出 prompt（"请写一篇 500 字左右的短文…"），因为输出太短时 tok/s 不准
   - 通用：max_tokens、读超时（秒）、请求内容（各模式分别记忆，压测 / 目标 RPM 模式默认短输出 `max_tokens=64`）
6. 点 **▶ 开始测试**；运行中可点 **■ 停止**。完成后可点 **导出结果**。

## Base URL 预设（base_urls.csv）

程序目录下的 `base_urls.csv`（首次启动自动创建为空文件，已加入 `.gitignore`）保存常用的 Base URL 与 API Key，按以下格式追加，改完点 **重新加载 CSV** 即可：

```
#1,opencode
#base_url="https://opencode.ai/zen/v1",
#api_key="sk-xxxxxxxxx"
#2,xxxxxx
#base_url="https://xxxxxx",
#api_key="sk-xxxxxxxxx"
```

也可以在界面中直接维护：

- **保存到 CSV**：手动填写的 Base URL + API Key（CSV 中尚不存在）可点此按钮保存，输入名称后追加为最后一条。
- **从 CSV 删除**：从下拉框选中已加载的条目后点此按钮，确认后从 CSV 中删除。

保存 / 删除后会整体重写文件，条目序号自动重排为连续的 `#1、#2、#3…`。

## 项目结构

| 文件 | 职责 |
|---|---|
| `main.py` | Tkinter GUI + 线程 / 队列调度 + 输入校验 |
| `providers.py` | OpenAI / Anthropic 统一抽象层（list_models / chat / chat_stream） |
| `rpm_tester.py` | 压测引擎 + 目标 RPM 引擎 + 单次延迟引擎 + 结果统计 |
| `exporter.py` | 测试结果导出（JSON / CSV） |
| `presets.py` | 读取 / 创建 / 保存 `base_urls.csv` 预设 |
| `tests/` | pytest 单元测试（全部使用 mock，不访问真实 API） |
| `requirements.txt` | 运行依赖（仅 `requests`） |
| `requirements-dev.txt` | 开发依赖（`pytest`） |

依赖方向单向：`main.py → rpm_tester.py / exporter.py → providers.py`。

## 说明

- **RPM 口径**：`发出 RPM`（统计窗口内发起的请求速率）与 `实测 RPM(成功)`（主指标）。统计窗口 = 从开始到停止发新请求（即设定时长，或手动停止 / 自动终止的时刻），截止后才返回的在途请求计入结果但不拉长分母。时长 ≥60s 时额外给出 **滑动 60s 窗口峰值成功数**（最接近服务端按分钟计的限流口径）；不足 60s 时 RPM 为外推值。报告附带按时间分段的时间线。
- **两种模式的区别**：压测模式是闭环的，可达 RPM 约为 `并发数 × 60 / 平均延迟`，并发不够时测不到上限；目标 RPM 模式是开环的，严格按速率发送，在途请求达到上限时会在本地丢弃并在报告中计为"本地丢弃"（此时应调大"最大在途"）。
- **429 退避**（压测模式）：收到限流即遵守服务端的 `retry-after-ms` / `Retry-After`（秒数或 HTTP 日期），没有时指数退避（0.5s 起，上限 30s）；网络错误 / 5xx 也会指数退避（上限 10s），避免无间隔刷请求。目标 RPM 模式不退避，以便观察限流拐点。
- **自动终止**：连续 5 次 HTTP 400/401/403/404/405/422（单次模式为 1 次）会判定为 URL / Key / 模型名配置错误，自动终止测试。
- **限额信息**：报告中的"服务端限额响应头"是所有响应中限流相关头（`x-ratelimit*` / `x-rate-limit*` / `anthropic-ratelimit*` / `ratelimit*` / `rate-limit*`）的合并结果，取最新值；首个 429 会额外记录"此前累计成功次数"（可作限额参考）、Retry-After 以及完整响应头（已去除 Cookie 等敏感字段）。服务端只返回 `scope` / `window` 而不返回具体额度时，以"首个 429 前累计成功次数"推断限额。
- **默认值**：压测 / 目标 RPM 模式默认时长 60 秒（覆盖一个完整的分钟窗口），单次模式默认 5 次；各模式的时长 / 次数分别记忆。
- **单次模式速度口径**：`(输出 tokens − 1) ÷ (末 token 时间 − 首 token 时间)`，只计解码阶段；末 token 之后服务端迟迟不结束流的时间单独显示为"尾部等待"，不计入速度。推理模型的思考内容（`reasoning_content` / Anthropic `thinking_delta`）也算作 token。报告同时给出汇总速度（Σtokens / Σ解码时长）和单次速度的中位数（不受个别异常请求影响）。平均输出少于 50 tokens 或 max_tokens < 512 时会提示速度不具参考性。
- **流量采样**：压测 / 目标 RPM 模式默认只打印前 20 条成功请求的收发明细，之后每 20 条打印 1 条；429 / 错误永远全量打印。勾选"详细流量日志"可强制全量。
- **停止**：点击停止后最多再等约 2 秒在途请求，超时即放弃（不计入统计）。
- **流式用量**：OpenAI 兼容格式的流式请求会带 `stream_options.include_usage` 以获取 token 用量；服务端不支持时自动去掉重试。
- **新模型参数**：服务端提示需使用 `max_completion_tokens`（如 OpenAI o 系列）时自动切换重试。
- **可选打包**：`pyinstaller --onefile --windowed main.py`。

## 测试

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```
