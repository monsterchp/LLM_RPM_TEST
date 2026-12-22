import json
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import pytest
from requests.structures import CaseInsensitiveDict

from providers import (
    AnthropicProvider, OpenAIProvider, ProviderError,
    normalize_base_url, parse_retry_after,
)


class FakeResponse:
    def __init__(self, status=200, body=None, lines=None, headers=None):
        self.status_code = status
        self._body = body
        self._lines = lines or []
        self.headers = CaseInsensitiveDict(headers or {})

    @property
    def text(self):
        if self._body is None:
            return "\n".join(self._lines)
        return self._body if isinstance(self._body, str) else json.dumps(self._body)

    def json(self):
        if isinstance(self._body, (dict, list)):
            return self._body
        return json.loads(self.text)

    def iter_lines(self, decode_unicode=True):
        yield from self._lines

    def close(self):
        pass


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, headers=None, json=None, **kw):
        self.calls.append({"url": url, "json": json, **kw})
        return self.responses.pop(0)

    def get(self, url, headers=None, params=None, **kw):
        self.calls.append({"url": url, "params": dict(params or {})})
        return self.responses.pop(0)

    def close(self):
        pass


def make(cls, responses, url="https://api.example.com"):
    p = cls(url, "sk-test-key-123")
    p.session = FakeSession(responses)
    return p


def sse(*objs):
    return [f"data: {o if isinstance(o, str) else json.dumps(o)}" for o in objs]


@pytest.mark.parametrize("raw, expected", [
    ("https://api.openai.com", "https://api.openai.com/v1"),
    ("api.deepseek.com/", "https://api.deepseek.com/v1"),
    ("http://localhost:11434", "http://localhost:11434/v1"),
    ("https://opencode.ai/zen/v1/", "https://opencode.ai/zen/v1"),
    ("https://ark.cn-beijing.volces.com/api/v3", "https://ark.cn-beijing.volces.com/api/v3"),
    ("https://generativelanguage.googleapis.com/v1beta/openai",
     "https://generativelanguage.googleapis.com/v1beta/openai"),
])
def test_normalize_base_url_only_appends_v1_without_path(raw, expected):
    assert normalize_base_url(raw) == expected


def test_normalize_base_url_rejects_empty():
    with pytest.raises(ProviderError):
        normalize_base_url("   ")


def test_parse_retry_after_formats():
    assert parse_retry_after(CaseInsensitiveDict({"Retry-After": "7"})) == 7.0
    assert parse_retry_after(CaseInsensitiveDict({"retry-after-ms": "1500",
                                                  "retry-after": "9"})) == 1.5
    future = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=30), usegmt=True)
    assert 25 <= parse_retry_after(CaseInsensitiveDict({"Retry-After": future})) <= 30
    assert parse_retry_after(CaseInsensitiveDict({"Retry-After": "garbage"})) is None
    assert parse_retry_after(CaseInsensitiveDict()) is None


def test_openai_stream_requests_usage_and_measures_first_text():
    lines = sse(
        {"choices": [{"delta": {"role": "assistant"}}]},
        {"choices": [{"delta": {"content": "Hi"}}]},
        {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 3}},
        "[DONE]",
    )
    p = make(OpenAIProvider, [FakeResponse(lines=lines)])
    r = p.chat_stream("m", "hello", 16)
    assert r.ok and r.text == "Hi"
    assert (r.input_tokens, r.output_tokens) == (5, 3)
    assert r.first_text_ms is not None and r.ttf_ms is not None
    assert p.session.calls[0]["json"]["stream_options"] == {"include_usage": True}


def test_stream_reasoning_counts_as_token_timing():
    lines = sse(
        {"choices": [{"delta": {"reasoning_content": "thinking"}}]},
        {"choices": [{"delta": {"content": "Hi"}}]},
        {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 9}},
        "[DONE]",
    )
    r = make(OpenAIProvider, [FakeResponse(lines=lines)]).chat_stream("m", "x")
    assert r.ok and r.text == "Hi"
    assert r.first_text_ms is not None
    assert r.last_text_ms is not None and r.last_text_ms >= r.first_text_ms

    lines = sse(
        {"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "hm"}},
        {"type": "message_stop"},
    )
    r = make(AnthropicProvider, [FakeResponse(lines=lines)]).chat_stream("m", "x")
    assert r.ok and r.text == "" and r.first_text_ms is not None


def test_openai_stream_error_chunk_is_failure():
    lines = sse({"error": {"message": "Rate limit exceeded, slow down"}})
    r = make(OpenAIProvider, [FakeResponse(lines=lines)]).chat_stream("m", "x")
    assert not r.ok
    assert r.is_rate_limited
    assert "Rate limit" in r.error


def test_anthropic_stream_error_event_is_failure():
    lines = sse(
        {"type": "message_start", "message": {"usage": {"input_tokens": 4}}},
        {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
    )
    r = make(AnthropicProvider, [FakeResponse(lines=lines)]).chat_stream("m", "x")
    assert not r.ok
    assert not r.is_rate_limited
    assert "overloaded_error" in r.error


def test_stream_without_any_data_is_failure():
    r = make(OpenAIProvider, [FakeResponse(lines=[])]).chat_stream("m", "x")
    assert not r.ok and "空响应" in r.error


def test_openai_drops_stream_options_when_rejected():
    rejected = FakeResponse(400, {"error": {"message": "Unknown parameter: 'stream_options'"}})
    ok = FakeResponse(lines=sse({"choices": [{"delta": {"content": "ok"}}]}, "[DONE]"))
    p = make(OpenAIProvider, [rejected, ok])
    r = p.chat_stream("m", "x")
    assert r.ok
    assert "stream_options" not in p.session.calls[1]["json"]


def test_openai_switches_to_max_completion_tokens():
    rejected = FakeResponse(400, {"error": {"message":
        "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead."}})
    ok = FakeResponse(200, {"choices": [{"message": {"content": "hi"}}],
                            "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
    p = make(OpenAIProvider, [rejected, ok])
    r = p.chat("o3", "x", 32)
    assert r.ok
    body = p.session.calls[1]["json"]
    assert body["max_completion_tokens"] == 32 and "max_tokens" not in body


def test_429_parses_retry_after_and_ratelimit_headers():
    resp = FakeResponse(429, {"error": {"message": "Too Many Requests"}}, headers={
        "Retry-After": "2", "x-ratelimit-limit-requests": "500",
        "x-ratelimit-remaining-requests": "0", "content-type": "application/json",
        "X-RateLimit-Scope": "ip", "Set-Cookie": "session=secret"})
    r = make(OpenAIProvider, [resp]).chat("m", "x")
    assert not r.ok and r.is_429 and r.is_rate_limited
    assert r.retry_after == 2.0
    assert r.ratelimit_headers == {"x-ratelimit-limit-requests": "500",
                                   "x-ratelimit-remaining-requests": "0",
                                   "x-ratelimit-scope": "ip"}
    assert r.error_headers["retry-after"] == "2"
    assert "set-cookie" not in r.error_headers


def test_anthropic_list_models_follows_pagination():
    page1 = FakeResponse(200, {"data": [{"id": "a"}, {"id": "b"}],
                               "has_more": True, "last_id": "b"})
    page2 = FakeResponse(200, {"data": [{"id": "c"}], "has_more": False, "last_id": "c"})
    p = make(AnthropicProvider, [page1, page2], url="https://api.anthropic.com")
    assert [m.id for m in p.list_models()] == ["a", "b", "c"]
    assert p.session.calls[0]["params"] == {"limit": 1000}
    assert p.session.calls[1]["params"] == {"limit": 1000, "after_id": "b"}
