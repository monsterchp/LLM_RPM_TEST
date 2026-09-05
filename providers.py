# -*- coding: utf-8 -*-
"""Provider 抽象层：统一 OpenAI 兼容格式与 Anthropic 原生格式。

上层（rpm_tester / main）只使用三个方法：
    list_models() / chat() / chat_stream()
所有格式差异收敛在子类的钩子方法里：
    _headers / _endpoint / _chat_body / _parse_response / _parse_stream
"""

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from time import monotonic

import requests


class ProviderError(Exception):
    """provider 层的确定性错误（如 list_models 失败），携带可读中文信息。"""


# 日志中请求/响应体超过该长度时截断
MAX_DUMP_LEN = 1200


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


@dataclass
class ChatResult:
    ok: bool = False
    status_code: int = 0          # HTTP 状态码，网络异常时为 0
    is_429: bool = False          # HTTP 429
    is_rate_limited: bool = False # 429 或错误文本疑似限流
    retry_after: float | None = None  # Retry-After 头（秒）
    text: str = ""
    latency_ms: float = 0.0
    ttf_ms: float | None = None       # 首字节时间（仅流式）
    first_text_ms: float | None = None  # 首个含文本片段（仅流式）
    input_tokens: int | None = None
    output_tokens: int | None = None
    request_dump: str = ""        # 请求体（已脱敏/截断，供日志）
    response_dump: str = ""       # 响应体（已截断，供日志）
    error: str | None = None


@dataclass
class ModelInfo:
    id: str


def normalize_base_url(url: str) -> str:
    """去空格/尾部斜杠；没有 /v1 后缀时自动补上。"""
    url = url.strip().rstrip("/")
    if not url:
        raise ProviderError("Base URL 不能为空")
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    if not url.endswith("/v1"):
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
        """解析一行 SSE，累加到 state（text/output_tokens/input_tokens/done）。"""

    # ---------- 公共实现 ----------

    def _dump(self, obj) -> str:
        try:
            text = json.dumps(obj, ensure_ascii=False)
        except (TypeError, ValueError):
            text = str(obj)
        return _truncate(_mask_key(text, self.api_key))

    def list_models(self) -> list[ModelInfo]:
        url = f"{self.base_url}/models"
        try:
            resp = self.session.get(url, headers=self._headers(), timeout=(10, 30))
        except requests.RequestException as e:
            raise ProviderError(f"请求 {url} 失败: {_mask_key(str(e), self.api_key)}") from e
        if resp.status_code != 200:
            raise ProviderError(
                f"GET /models 返回 HTTP {resp.status_code}: {_truncate(resp.text, 300)}"
            )
        try:
            data = resp.json()
            items = data.get("data", [])
            ids = [m["id"] for m in items if isinstance(m, dict) and "id" in m]
        except (ValueError, KeyError, TypeError) as e:
            raise ProviderError(f"无法解析模型列表响应: {_truncate(resp.text, 300)}") from e
        return [ModelInfo(id=i) for i in ids]

    def chat(self, model: str, prompt: str, max_tokens: int = 64,
             timeout: float | tuple | None = None) -> ChatResult:
        """非流式聊天。返回统一 ChatResult，不抛异常。"""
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
        result.response_dump = _truncate(_mask_key(resp.text, self.api_key))
        self._classify_error(result, resp)
        if result.ok:
            try:
                result.text, result.input_tokens, result.output_tokens = \
                    self._parse_response(resp.json())
            except (ValueError, KeyError, TypeError, IndexError) as e:
                result.ok = False
                result.error = f"响应解析失败: {e}"
        return result

    def chat_stream(self, model: str, prompt: str, max_tokens: int = 64,
                    timeout: float | tuple | None = None) -> ChatResult:
        """流式聊天，测量首字节时间 (TTF)。返回统一 ChatResult，不抛异常。"""
        body = self._chat_body(model, prompt, max_tokens, stream=True)
        url = self.base_url + self._endpoint()
        result = ChatResult(request_dump=self._dump(body))
        state = {"text": [], "input_tokens": None, "output_tokens": None, "done": False,
                 "raw_lines": []}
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
        try:
            if resp.status_code != 200:
                result.response_dump = _truncate(_mask_key(resp.text, self.api_key))
                self._classify_error(result, resp)
                result.latency_ms = (monotonic() - t0) * 1000
                return result
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                if result.ttf_ms is None:
                    result.ttf_ms = (monotonic() - t0) * 1000  # 首个非空行 = 首字节
                state["raw_lines"].append(line)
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
        # 首个含文本片段的时间（OpenAI 首包常是空 role 块，这个更接近感知）
        # 由子类在 _parse_stream_line 中写入 state["first_text_at"]
        if state.get("first_text_at") is not None:
            result.first_text_ms = (state["first_text_at"] - t0) * 1000
        if result.error is None and resp.status_code == 200:
            result.ok = True
        result.response_dump = _truncate(
            _mask_key(json.dumps({"text": result.text,
                                  "output_tokens": result.output_tokens},
                                 ensure_ascii=False), self.api_key))
        return result

    def _classify_error(self, result: ChatResult, resp) -> None:
        """填充 ok / is_429 / is_rate_limited / retry_after / error。"""
        if 200 <= resp.status_code < 300:
            result.ok = True
            return
        result.is_429 = resp.status_code == 429
        result.is_rate_limited = result.is_429 or _looks_rate_limited(resp.text)
        ra = resp.headers.get("retry-after")
        if ra:
            try:
                result.retry_after = float(ra)
            except ValueError:
                pass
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
        result.error = _truncate(_mask_key(msg, self.api_key), 300)


class OpenAIProvider(BaseProvider):
    """OpenAI 兼容格式：OpenAI / OpenRouter / DeepSeek / vLLM / Ollama 等。"""

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _endpoint(self) -> str:
        return "/chat/completions"

    def _chat_body(self, model: str, prompt: str, max_tokens: int, stream: bool) -> dict:
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
        }
        if stream:
            body["stream"] = True
        return body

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
        try:
            delta = data["choices"][0].get("delta", {})
        except (KeyError, IndexError, TypeError):
            delta = {}
        chunk = delta.get("content")
        if chunk:
            state["text"].append(chunk)
            if state.get("first_text_at") is None:
                state["first_text_at"] = monotonic()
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
                    if state.get("first_text_at") is None:
                        state["first_text_at"] = monotonic()
        elif etype == "message_delta":
            usage = data.get("usage") or {}
            if "output_tokens" in usage:
                state["output_tokens"] = usage["output_tokens"]
        elif etype == "message_stop":
            state["done"] = True
        elif etype == "error":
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