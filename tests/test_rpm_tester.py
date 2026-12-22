import queue
import threading
import time

from providers import ChatResult
from rpm_tester import (
    SAMPLE_EVERY, SAMPLE_HEAD, LogBus, RateConfig, RateTester,
    SingleConfig, SingleTester, StressConfig, StressTester, peak_window_count,
)


class FakeProvider:
    """chat() 按 responder(call_index) 返回结果；可选模拟延迟。"""

    def __init__(self, responder, delay=0.0):
        self.responder = responder
        self.delay = delay
        self.calls = 0
        self.lock = threading.Lock()

    def chat(self, *a, **kw):
        with self.lock:
            self.calls += 1
            n = self.calls
        if self.delay:
            time.sleep(self.delay)
        return self.responder(n)

    def chat_stream(self, *a, **kw):
        return self.chat()

    def build_request_preview(self, *a, **kw):
        return "{}"

    def close(self):
        pass


def ok(**kw):
    return ChatResult(ok=True, status_code=200, latency_ms=10, **kw)


def run(tester_cls, cfg, provider, stop_after=None):
    q = queue.Queue()
    stop = threading.Event()
    tester = tester_cls(lambda: provider, cfg, stop, LogBus(q))
    if stop_after is not None:
        threading.Timer(stop_after, stop.set).start()
    t0 = time.monotonic()
    tester.run()
    elapsed = time.monotonic() - t0
    items = []
    while not q.empty():
        items.append(q.get())
    report = next(i[1] for i in items if i[0] == "done")
    logs = [i for i in items if i[0] == "log"]
    return report, logs, elapsed


def test_stress_aborts_on_repeated_auth_errors():
    p = FakeProvider(lambda n: ChatResult(status_code=401, error="invalid api key"))
    report, _, elapsed = run(StressTester, StressConfig("m", "x", duration_sec=30), p)
    assert report.aborted_reason and "401" in report.aborted_reason
    assert report.errors == 5
    assert elapsed < 10


def test_stress_backs_off_on_network_errors():
    p = FakeProvider(lambda n: ChatResult(status_code=0, error="connection refused"))
    report, _, _ = run(StressTester, StressConfig("m", "x", duration_sec=2), p)
    assert report.aborted_reason is None
    assert 2 <= report.errors <= 6   # 不退避时会是成千上万次


def test_stress_honors_retry_after_on_first_429():
    def responder(n):
        if n == 3:
            return ChatResult(status_code=429, is_429=True, is_rate_limited=True,
                              retry_after=0.5, error="slow down",
                              ratelimit_headers={"x-ratelimit-limit": "100"},
                              error_headers={"retry-after": "0.5", "x-ratelimit-limit": "100"})
        return ok(ratelimit_headers={"x-ratelimit-scope": "ip"})
    p = FakeProvider(responder, delay=0.2)
    report, logs, _ = run(StressTester, StressConfig("m", "x", duration_sec=1.5), p)
    first, second = report.records[2], report.records[3]
    assert first.outcome == "429"
    assert second.t_start_s - first.t_end_s >= 0.45
    assert report.first_429_at_request == 3
    assert report.first_429_success_before == 2 and report.first_429_retry_after == 0.5
    # 只在 429 里出现的额度不会被后续成功响应覆盖掉
    assert report.ratelimit_headers == {"x-ratelimit-scope": "ip", "x-ratelimit-limit": "100"}
    assert report.first_429_headers["retry-after"] == "0.5"
    assert any("首个429的完整响应头" in text for _, _, text in logs)


def test_stress_rpm_uses_window_not_tail():
    p = FakeProvider(lambda n: ok(), delay=0.6)
    report, _, _ = run(StressTester, StressConfig("m", "x", duration_sec=1), p)
    assert report.total == 2               # t=0 与 t=0.6 发起，后者在 1.2s 才返回
    assert report.window_sec == 1
    assert report.elapsed_sec > 1.1
    assert report.rpm_total == 120


def test_stress_samples_success_traffic_logs():
    p = FakeProvider(lambda n: ok(), delay=0.005)
    report, logs, _ = run(StressTester, StressConfig("m", "x", duration_sec=1), p)
    assert report.success > SAMPLE_HEAD + SAMPLE_EVERY
    expected = sum(1 for s in range(1, report.success + 1)
                   if s <= SAMPLE_HEAD or s % SAMPLE_EVERY == 0)
    assert sum(1 for _, lvl, _ in logs if lvl == "REQ") == expected


def test_stress_stop_abandons_slow_inflight_requests():
    p = FakeProvider(lambda n: ok(), delay=20)
    report, _, elapsed = run(StressTester, StressConfig("m", "x", duration_sec=60), p,
                             stop_after=0.3)
    assert elapsed < 5
    assert report.stopped_by_user and report.total == 0


def test_rate_mode_sends_at_target_rate_regardless_of_latency():
    p = FakeProvider(lambda n: ok(input_tokens=10, output_tokens=5), delay=0.5)
    cfg = RateConfig("m", "x", target_rpm=600, duration_sec=2, max_concurrency=20)
    report, _, _ = run(RateTester, cfg, p)
    assert 19 <= report.total <= 21
    assert report.dropped == 0
    assert 570 <= report.rpm_total <= 630
    assert report.tpm_output is not None and report.tpm_output > 0


def test_rate_mode_drops_when_inflight_limit_reached():
    p = FakeProvider(lambda n: ok(), delay=1.0)
    cfg = RateConfig("m", "x", target_rpm=600, duration_sec=1, max_concurrency=2)
    report, _, _ = run(RateTester, cfg, p)
    assert report.total == 2
    assert report.dropped >= 7


def test_rate_ramp_stops_after_stage_with_429():
    p = FakeProvider(lambda n: ChatResult(status_code=429, is_429=True,
                                          is_rate_limited=True, error="rl"))
    cfg = RateConfig("m", "x", target_rpm=1800, ramp_step_rpm=600, step_sec=1)
    assert [r for r, _ in cfg.stages()] == [600, 1200, 1800]
    report, _, _ = run(RateTester, cfg, p)
    assert len(report.stages) == 1
    assert report.sustainable_rpm is None


def test_single_speed_uses_first_to_last_token_span():
    # 复现真实日志：4 个 token 在 231ms 内吐完，之后服务端拖了 12 秒才结束流
    slow_tail = ChatResult(ok=True, status_code=200, latency_ms=20988, ttf_ms=8669,
                           first_text_ms=8669, last_text_ms=8900, output_tokens=4)
    p = FakeProvider(lambda n: slow_tail)
    cfg = SingleConfig("m", "x", max_tokens=64, iterations=1, warmup=False)
    report, logs, _ = run(SingleTester, cfg, p)
    assert round(report.tokens_per_sec, 1) == round(3 / 0.231, 1)
    assert report.tail_max_ms == 20988 - 8900
    assert report.first_text_avg == 8669 and len(report.records) == 1
    assert report.records[0].last_text_ms == 8900
    # 输出过短 + max_tokens 偏小都要提示
    assert report.short_output
    assert any("速度不具参考性" in line for line in report.summary_lines())
    assert any(lvl == "WARN" and "max_tokens" in text for _, lvl, text in logs)


def test_single_speed_median_resists_outlier_and_fallback():
    normal = ChatResult(ok=True, status_code=200, latency_ms=11000, ttf_ms=500,
                        first_text_ms=1000, last_text_ms=10990, output_tokens=1000)
    # 整段一次返回（首末片段同一时刻）→ 退回 总时长 - 首 token 口径：100 tok / 10s
    one_chunk = ChatResult(ok=True, status_code=200, latency_ms=11000, ttf_ms=500,
                           first_text_ms=1000, last_text_ms=1000, output_tokens=100)
    p = FakeProvider(lambda n: normal if n != 2 else one_chunk)
    cfg = SingleConfig("m", "x", iterations=3, warmup=False)
    report, _, _ = run(SingleTester, cfg, p)
    assert round(SingleTester._speed(one_chunk)) == 10
    assert round(report.tokens_per_sec_median, 1) == 100.0  # 999 tok / 9.99s
    assert report.tokens_per_sec < 80                        # 汇总被慢请求拉低
    assert not report.short_output


def test_single_aborts_on_fatal_error():
    p = FakeProvider(lambda n: ChatResult(status_code=404, error="model not found"))
    cfg = SingleConfig("m", "x", iterations=5, warmup=False)
    report, _, elapsed = run(SingleTester, cfg, p)
    assert report.aborted_reason and p.calls == 1
    assert elapsed < 2


def test_peak_window_count():
    assert peak_window_count([0, 10, 59.9, 60, 61, 119]) == 4
    assert peak_window_count([]) == 0
