# LLM RPM 测试工具

一个桌面应用：填入 LLM 服务的 Base URL 和 API Key，即可列出该服务的所有模型（也可手动输入模型名），测试模型的 **RPM（Requests Per Minute）**，并在日志区实时显示与 LLM 收发的数据和测试步骤。

## 功能

- **列出模型**：调用 `GET /v1/models` 获取服务所有模型；也可直接手动输入模型名
- **压测模式**：在设定时长内以设定并发数持续发请求，统计成功 / 429 限流 / 错误次数，得出实际可达 RPM 上限、延迟 p50/p95、首个 429 出现位置
- **单次模式**：顺序发送少量流式请求，测量首字节时间（TTF）、总时长、输出 token 速度（含预热请求，避免 TLS 握手干扰）
- **实时日志**：请求体 / 响应体（脱敏、超长截断）、步骤、限流与错误分级着色显示
- **双格式支持**：OpenAI 兼容（OpenAI / OpenRouter / DeepSeek / vLLM / Ollama 等）与 Anthropic 原生（`x-api-key` + `anthropic-version`）

## 安装与运行

```bash
pip install -r requirements.txt
python main.py
```

要求 Python 3.10+（使用了 `X | None` 联合类型语法）。

## 使用步骤

1. 填入 **Base URL**（如 `https://api.openai.com`、`https://api.anthropic.com`、`http://localhost:11434`），或从下拉框选择 `base_urls.csv` 中的预设（会同时填入 API Key）。没有 `/v1` 后缀时会自动补上。
2. 填入 **API Key**（手动输入的 Key 默认仅存于内存、不进日志；点 **保存到 CSV** 才会写入 `base_urls.csv`）。
3. 选择 **API 格式**（OpenAI 兼容 / Anthropic 原生 / 自动识别）。
4. 点 **列出模型**，从下拉框选模型，或直接输入模型名。模型很多时可在 **名称过滤** 输入关键词（如 `deepseek`，不区分大小写，空格分隔多个关键词需同时包含），下拉框只列出匹配的模型。
5. 选 **模式**（压测 / 单次），设置时长（秒）或次数、并发数、max_tokens、请求内容。
6. 点 **▶ 开始测试**；运行中可点 **■ 停止**。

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
| `main.py` | Tkinter GUI + 线程 / 队列调度 |
| `providers.py` | OpenAI / Anthropic 统一抽象层（list_models / chat / chat_stream） |
| `rpm_tester.py` | 压测引擎 + 单次延迟引擎 + 结果统计 |
| `presets.py` | 读取 / 创建 / 保存 `base_urls.csv` 预设 |
| `requirements.txt` | 依赖（仅 `requests`） |

依赖方向单向：`main.py → rpm_tester.py → providers.py`。

## 说明

- **RPM 两个口径**：`发出 RPM`（总请求速率）与 `实测 RPM(成功)`（主指标，成功请求折算每分钟）。
- **429 退避**：压测遇到限流会读取 `Retry-After` 或指数退避，让统计更接近"可持续 RPM"而非瞬时爆发值。
- **流量采样**：压测默认只全量打印前 20 条及每 20 条 1 条；429 / 错误永远全量打印。勾选"详细流量日志"可强制全量。
- **可选打包**：`pyinstaller --onefile --windowed main.py`。