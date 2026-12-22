# -*- coding: utf-8 -*-
"""Provider 抽象层：统一 OpenAI 兼容格式与 Anthropic 原生格式。

上层（rpm_tester / main）只使用以下公开方法：
    list_models() / chat() / chat_stream() / build_request_preview() / close()
所有格式差异收敛在子类的钩子方法里：
    _headers / _endpoint / _chat_body / _parse_response / _parse_stream_line
    / _adapt_after_error / _first_page_params / _next_page_params
"""

import json
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from time import monotonic
from urllib.parse import urlparse

import requests


class ProviderError(Exception):
    """provider 层的确定性错误（如 list_models 失败），携带可读中文信息。"""


# 日志中请求/响应体超过该长度时截断
MAX_DUMP_LEN = 1200
# 模型列表最多翻页次数（防止服务端分页实现异常导致死循环）
MAX_MODEL_PAGES = 50

# 限流相关响应头前缀（OpenAI / Anthropic / IETF 草案 / 各类网关常见写法）
_RATELIMIT_PREFIXES = ("x-ratelimit", "x-rate-limit", "anthropic-ratelimit",
                       "ratelimit", "rate-limit")
# 错误响应头中不记录的字段（可能含会话凭据）
_SENSITIVE_HEADERS = frozenset({"set-cookie", "cookie", "authorization", "x-api-key"})


def _truncate(text: str, limit: int = MAX_DUMP_LEN) -> str:
    """超长文本截断，尾部标注原始长度。"""
    if len(text) <= limit:
        return text
    return text[:limit] + f" …[截断，共 {len(text)} 字符]"


def _mask_key(text: str, api_key: str) -> str:
    """脱敏：日志文本中若意外包含 API key，替换为前 4 位 + ***。"""
    if api_key and len(api_key) > 4 and api_key in text:
        return text.replace(api_key, api_key[:4] + "***")
    return text


def _looks_rate_limited(text: str) -> bool:
    """部分兼容服务用 503/自定义码表达限流，按错误文本兜底识别。"""
    t = text.lower()
    return any(k in t for k in ("rate limit", "rate_limit", "too many requests"))


def parse_retry_after(headers) -> float | None:
    """解析退避时间（秒）：retry-after-ms > retry-after(秒数 / HTTP-date)。"""
    ms = headers.get("retry-after-ms")
    if ms:
        try:
            return max(float(ms) / 1000, 0.0)
        except ValueError:
            pass
    ra = headers.get("retry-after")
    if not ra:
        return None
    try:
        return max(float(ra), 0.0)
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(ra)
    except (TypeError, ValueError, IndexError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return max((dt - datetime.now(timezone.utc)).total_seconds(), 0.0)


def extract_ratelimit_headers(headers) -> dict[str, str]:
    """提取服务端声明的限额信息（如 x-ratelimit-limit-requests）。"""
    return {k.lower(): v for k, v in headers.items()
            if k.lower().startswith(_RATELIMIT_PREFIXES)}


def _mark_token(state: dict) -> None:
    """记录流式 token 片段到达时间（首个 + 最后一个）。"""
    now = monotonic()
    if state.get("first_text_at") is None:
        state["first_text_at"] = now
    state["last_text_at"] = now


@dataclass
class ChatResult:
    ok: bool = False
    status_code: int = 0          # HTTP 状态码，网络异常时为 0
    is_429: bool = False          # HTTP 429
    is_rate_limited: bool = False # 429 或错误文本疑似限流
    retry_after: float | None = None  # 服务端建议的退避时间（秒）
    text: str = ""
    latency_ms: float = 0.0
    ttf_ms: float | None = None       # 首字节时间（仅流式，首个非空 SSE 行）
    first_text_ms: float | None = None  # 首个 token 片段（正文或推理内容）的时间（仅流式）
    last_text_ms: float | None = None   # 最后一个 token 片段的时间（仅流式）
    input_tokens: int | None = None
    output_tokens: int | None = None
    request_dump: str = ""        # 请求体（已脱敏/截断，供日志）
    response_dump: str = ""       # 响应体（已截断，供日志）
    error: str | None = None
    cancelled: bool = False       # 流式读取被取消
    ratelimit_headers: dict = field(default_factory=dict)
    error_headers: dict = field(default_factory=dict)  # 非 2xx 时的完整响应头（已去除敏感字段）


@dataclass
class ModelInfo:
    id: str


def normalize_base_url(url: str) -> str:
    """去空格/尾部斜杠；仅当 URL 没有路径时自动补 /v1，已有路径则原样使用
    （兼容 /api/v3、/api/paas/v4、/v1beta/openai 等非标准前缀）。"""
    url = url.strip().rstrip("/")
    if not url:
        raise ProviderError("Base URL 不能为空")
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    if not urlparse(url).path:
        url += "/v1"
    return url


class BaseProvider(ABC):
    """所有 provider 的公共骨架。

    注意：requests.Session 不是线程安全的 —— 每个工作线程必须
    通过 provider_factory 各自创建独立的 Provider 实例。
    """

    def __init__(self, base_url: str, api_key: str, timeout: float = 120.0):
        self.base_url = normalize_base_url(base_url)
        self.api_key = api_key
        self.timeout = timeout
        self.session = requests.Session()

    # ---------- 子类钩子 ----------

    @abstractmethod
    def _headers(self) -> dict: ...

    @abstractmethod
    def _endpoint(self) -> str:
        """相对 base_url 的聊天端点，如 /chat/completions。"""

    @abstractmethod
    def _chat_body(self, model: str, prompt: str, max_tokens: int, stream: bool) -> dict: ...

    @abstractmethod
    def _parse_response(self, data: dict) -> tuple[str, int | None, int | None]:
        """非流式响应 -> (文本, input_tokens, output_tokens)"""

    @abstractmethod
    def _parse_stream_line(self, state: dict, line: str) -> None:
        """解析一行 SSE，累加到 state（text/output_tokens/input_tokens/done/error）。"""

    def _adapt_after_error(self, result: ChatResult) -> bool:
        """请求失败后，若能通过调整请求格式修复（如参数名不兼容），
        调整内部状态并返回 True，调用方会立即重试一次。"""
        return False

    def _first_page_params(self) -> dict:
        return {}

    def _next_page_params(self, data: dict, params: dict) -> dict | None:
        """模型列表分页：返回下一页查询参数，None 表示没有下一页。"""
        return None

    # ---------- 公共实现 ----------

    def close(self) -> None:
        self.session.close()

    def _dump(self, obj) -> str:
        try:
            text = json.dumps(obj, ensure_ascii=False)
        except (TypeError, ValueError):
            text = str(obj)
        return _truncate(_mask_key(text, self.api_key))

    def build_request_preview(self, model: str, prompt: str, max_tokens: int,
                              stream: bool = False) -> str:
        """供日志展示的请求体（已脱敏/截断）。"""
        return self._dump(self._chat_body(model, prompt, max_tokens, stream))

    def list_models(self) -> list[ModelInfo]:
        url = f"{self.base_url}/models"
        params = self._first_page_params()
        ids: list[str] = []
        for _ in range(MAX_MODEL_PAGES):
            try:
                resp = self.session.get(url, headers=self._headers(),
                                        params=params or None, timeout=(10, 30))
            except requests.RequestException as e:
                raise ProviderError(f"请求 {url} 失败: {_mask_key(str(e), self.api_key)}") from e
            if resp.status_code != 200:
                raise ProviderError(
                    f"GET /models 返回 HTTP {resp.status_code}: {_truncate(resp.text, 300)}"
                )
            try:
                data = resp.json()
                items = data.get("data", [])
                ids += [m["id"] for m in items if isinstance(m, dict) and "id" in m]
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                raise ProviderError(f"无法解析模型列表响应: {_truncate(resp.text, 300)}") from e
            params = self._next_page_params(data, params)
            if params is None:
                break
        return [ModelInfo(id=i) for i in ids]

    def chat(self, model: str, prompt: str, max_tokens: int = 64,
             timeout: float | tuple | None = None) -> ChatResult:
        """非流式聊天。返回统一 ChatResult，不抛异常。"""
        result = ChatResult()
        for _ in range(3):
            result = self._chat_once(model, prompt, max_tokens, timeout)
            if result.ok or not self._adapt_after_error(result):
                break
        return result

    def chat_stream(self, model: str, prompt: str, max_tokens: int = 64,
                    timeout: float | tuple | None = None,
                    cancel_event: threading.Event | None = None) -> ChatResult:
        """流式聊天，测量首字节时间 (TTF)。返回统一 ChatResult，不抛异常。
        cancel_event 被设置时在下一行 SSE 到达时中断读取。"""
        result = ChatResult()
        for _ in range(3):
            result = self._chat_stream_once(model, prompt, max_tokens, timeout, cancel_event)
            if result.ok or result.cancelled or not self._adapt_after_error(result):
                break
        return result

    def _chat_once(self, model, prompt, max_tokens, timeout) -> ChatResult:
        body = self._chat_body(model, prompt, max_tokens, stream=False)
        url = self.base_url + self._endpoint()
        result = ChatResult(request_dump=self._dump(body))
        t0 = monotonic()
        try:
            resp = self.session.post(
                url, headers=self._headers(), json=body,
                timeout=timeout if timeout is not None else self.timeout,
            )
        except requests.RequestException as e:
            result.latency_ms = (monotonic() - t0) * 1000
            result.error = _mask_key(str(e), self.api_key)
            result.response_dump = result.error
            return result
        result.latency_ms = (monotonic() - t0) * 1000
        result.status_code = resp.status_code
        result.ratelimit_headers = extract_ratelimit_headers(resp.headers)
        result.response_dump = _truncate(_mask_key(resp.text, self.api_key))
        self._classify_error(result, resp)
        if result.ok:
            try:
                result.text, result.input_tokens, result.output_tokens = \
                    self._parse_response(resp.json())
            except (ValueError, KeyError, TypeError, IndexError, AttributeError) as e:
                result.ok = False
                result.error = f"响应解析失败: {e}"
                result.is_rate_limited = _looks_rate_limited(resp.text)
        return result

    def _chat_stream_once(self, model, prompt, max_tokens, timeout,
                          cancel_event) -> ChatResult:
        body = self._chat_body(model, prompt, max_tokens, stream=True)
        url = self.base_url + self._endpoint()
        result = ChatResult(request_dump=self._dump(body))
        state = {"text": [], "input_tokens": None, "output_tokens": None,
                 "done": False, "error": None, "first_text_at": None,
                 "last_text_at": None}
        t0 = monotonic()
        try:
            resp = self.session.post(
                url, headers=self._headers(), json=body, stream=True,
                timeout=timeout if timeout is not None else self.timeout,
            )
        except requests.RequestException as e:
            result.latency_ms = (monotonic() - t0) * 1000
            result.error = _mask_key(str(e), self.api_key)
            result.response_dump = result.error
            return result
        result.status_code = resp.status_code
        result.ratelimit_headers = extract_ratelimit_headers(resp.headers)
        got_line = False
        try:
            if resp.status_code != 200:
                result.response_dump = _truncate(_mask_key(resp.text, self.api_key))
                self._classify_error(result, resp)
                result.latency_ms = (monotonic() - t0) * 1000
                return result
            for line in resp.iter_lines(decode_unicode=True):
                if cancel_event is not None and cancel_event.is_set():
                    result.cancelled = True
                    break
                if not line:
                    continue
                if result.ttf_ms is None:
                    result.ttf_ms = (monotonic() - t0) * 1000  # 首个非空行 = 首字节
                got_line = True
                self._parse_stream_line(state, line)
                if state["done"]:
                    break
        except requests.RequestException as e:
            result.error = _mask_key(str(e), self.api_key)
        finally:
            resp.close()
        result.latency_ms = (monotonic() - t0) * 1000
        result.text = "".join(state["text"])
        result.input_tokens = state["input_tokens"]
        result.output_tokens = state["output_tokens"]
        # 首/末 token 片段时间（OpenAI 首包常是空 role 块；末片段之后的等待不算生成）
        if state["first_text_at"] is not None:
            result.first_text_ms = (state["first_text_at"] - t0) * 1000
        if state["last_text_at"] is not None:
            result.last_text_ms = (state["last_text_at"] - t0) * 1000
        if state["error"]:
            # 200 状态下流内返回的错误（如 Anthropic error 事件）
            result.error = _truncate(_mask_key(str(state["error"]), self.api_key), 300)
            result.is_rate_limited = _looks_rate_limited(result.error)
        elif result.cancelled:
            result.error = "已取消"
        elif result.error is None and not got_line:
            result.error = "空响应：未收到任何流式数据"
        result.ok = result.error is None
        result.response_dump = _truncate(
            _mask_key(json.dumps({"text": result.text,
                                  "output_tokens": result.output_tokens,
                                  "error": result.error},
                                 ensure_ascii=False), self.api_key))
        return result

    def _classify_error(self, result: ChatResult, resp) -> None:
        """填充 ok / is_429 / is_rate_limited / retry_after / error。"""
        if 200 <= resp.status_code < 300:
            result.ok = True
            return
        result.is_429 = resp.status_code == 429
        result.is_rate_limited = result.is_429 or _looks_rate_limited(resp.text)
        result.retry_after = parse_retry_after(resp.headers)
        result.error_headers = {k.lower(): v for k, v in resp.headers.items()
                                if k.lower() not in _SENSITIVE_HEADERS}
        # 尝试从错误体提取可读信息，两种格式都兼容
        msg = resp.text
        try:
            data = resp.json()
            if isinstance(data, dict):
                if "error" in data and isinstance(data["error"], dict):
                    msg = data["error"].get("message", msg)   # OpenAI / Anthropic 风格
                elif "message" in data:
                    msg = data["message"]
        except ValueError:
            pass
        result.error = _truncate(_mask_key(str(msg), self.api_key), 300)


class OpenAIProvider(BaseProvider):
    """OpenAI 兼容格式：OpenAI / OpenRouter / DeepSeek / vLLM / Ollama 等。"""

    def __init__(self, base_url: str, api_key: str, timeout: float = 120.0):
        super().__init__(base_url, api_key, timeout)
        # 新模型（o 系列等）只接受 max_completion_tokens；遇到对应 400 时自动切换
        self.use_max_completion_tokens = False
        # 流式请求带 stream_options.include_usage 以获取 token 用量；
        # 个别兼容服务不认该字段，遇到对应 400 时自动去掉
        self.stream_usage = True

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _endpoint(self) -> str:
        return "/chat/completions"

    def _chat_body(self, model: str, prompt: str, max_tokens: int, stream: bool) -> dict:
        tokens_key = "max_completion_tokens" if self.use_max_completion_tokens else "max_tokens"
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            tokens_key: max_tokens,
        }
        if stream:
            body["stream"] = True
            if self.stream_usage:
                body["stream_options"] = {"include_usage": True}
        return body

    def _adapt_after_error(self, result: ChatResult) -> bool:
        if result.status_code != 400:
            return False
        msg = f"{result.error or ''} {result.response_dump}".lower()
        if not self.use_max_completion_tokens and "max_completion_tokens" in msg:
            self.use_max_completion_tokens = True
            return True
        if self.stream_usage and ("stream_options" in msg or "include_usage" in msg):
            self.stream_usage = False
            return True
        return False

    def _parse_response(self, data: dict) -> tuple[str, int | None, int | None]:
        text = data["choices"][0]["message"]["content"] or ""
        usage = data.get("usage") or {}
        return text, usage.get("prompt_tokens"), usage.get("completion_tokens")

    def _parse_stream_line(self, state: dict, line: str) -> None:
        if not line.startswith("data:"):
            return
        payload = line[len("data:"):].strip()
        if payload == "[DONE]":
            state["done"] = True
            return
        try:
            data = json.loads(payload)
        except ValueError:
            return
        if not isinstance(data, dict):
            return
        err = data.get("error")
        if err:
            state["error"] = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            state["done"] = True
            return
        try:
            delta = data["choices"][0].get("delta") or {}
        except (KeyError, IndexError, TypeError, AttributeError):
            delta = {}
        chunk = delta.get("content")
        if chunk:
            state["text"].append(chunk)
            _mark_token(state)
        elif delta.get("reasoning_content") or delta.get("reasoning"):
            _mark_token(state)  # 推理模型的思考内容同样计入 completion_tokens
        usage = data.get("usage")
        if isinstance(usage, dict):
            state["input_tokens"] = usage.get("prompt_tokens", state["input_tokens"])
            state["output_tokens"] = usage.get("completion_tokens", state["output_tokens"])


class AnthropicProvider(BaseProvider):
    """Anthropic 原生格式：/v1/messages，x-api-key + anthropic-version 头。"""

    ANTHROPIC_VERSION = "2023-06-01"

    def _headers(self) -> dict:
        return {
            "x-api-key": self.api_key,
            "anthropic-version": self.ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        }

    def _endpoint(self) -> str:
        return "/messages"

    def _first_page_params(self) -> dict:
        return {"limit": 1000}   # 默认每页仅 20 条

    def _next_page_params(self, data: dict, params: dict) -> dict | None:
        if data.get("has_more") and data.get("last_id"):
            return {**params, "after_id": data["last_id"]}
        return None

    def _chat_body(self, model: str, prompt: str, max_tokens: int, stream: bool) -> dict:
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,  # Anthropic 必填
        }
        if stream:
            body["stream"] = True
        return body

    def _parse_response(self, data: dict) -> tuple[str, int | None, int | None]:
        text = "".join(
            b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"
        )
        usage = data.get("usage") or {}
        return text, usage.get("input_tokens"), usage.get("output_tokens")

    def _parse_stream_line(self, state: dict, line: str) -> None:
        # Anthropic SSE 由 `event:` 行 + `data:` 行成对组成，只解析 data 行即可，
        # 事件类型可从 data 内的 "type" 字段判断。
        if not line.startswith("data:"):
            return
        payload = line[len("data:"):].strip()
        try:
            data = json.loads(payload)
        except ValueError:
            return
        if not isinstance(data, dict):
            return
        etype = data.get("type")
        if etype == "message_start":
            usage = (data.get("message") or {}).get("usage") or {}
            state["input_tokens"] = usage.get("input_tokens", state["input_tokens"])
        elif etype == "content_block_delta":
            delta = data.get("delta") or {}
            if delta.get("type") == "text_delta":
                chunk = delta.get("text", "")
                if chunk:
                    state["text"].append(chunk)
                    _mark_token(state)
            elif delta.get("type") == "thinking_delta" and delta.get("thinking"):
                _mark_token(state)
        elif etype == "message_delta":
            usage = data.get("usage") or {}
            if "output_tokens" in usage:
                state["output_tokens"] = usage["output_tokens"]
        elif etype == "message_stop":
            state["done"] = True
        elif etype == "error":
            err = data.get("error") or {}
            state["error"] = f"{err.get('type', 'error')}: {err.get('message', '')}"
            state["done"] = True


# ---------- 工厂 ----------

KIND_OPENAI = "OpenAI 兼容"
KIND_ANTHROPIC = "Anthropic 原生"
KIND_AUTO = "自动识别"


def detect_provider_kind(base_url: str) -> str:
    """自动识别的启发式（保守策略）：域名含 anthropic.com 判 Anthropic，
    其余默认 OpenAI 兼容。更精确的探测由 GUI 在 list_models 失败时提示用户手选。"""
    if "anthropic.com" in base_url.lower():
        return KIND_ANTHROPIC
    return KIND_OPENAI


def create_provider(kind: str, base_url: str, api_key: str,
                    timeout: float = 120.0) -> BaseProvider:
    if kind == KIND_AUTO:
        kind = detect_provider_kind(base_url)
    if kind == KIND_ANTHROPIC:
        return AnthropicProvider(base_url, api_key, timeout)
    return OpenAIProvider(base_url, api_key, timeout)
