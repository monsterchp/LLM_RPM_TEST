# -*- coding: utf-8 -*-
"""测试引擎：压测模式（探测限流/实测 RPM）+ 单次模式（延迟详情）。

本模块不知道 HTTP/API 格式 —— 通过 provider_factory 闭包获取
线程独享的 Provider（requests.Session 非线程安全，每线程一个）。
所有输出通过 LogBus 投递到队列，由 GUI 主线程渲染。
"""

import statistics
import threading
from dataclasses import dataclass
from time import monotonic, sleep

from providers import ChatResult


# ---------- 配置 ----------

@dataclass
class StressConfig:
    model: str
    prompt: str
    max_tokens: int = 64
    duration_sec: int = 60
    concurrency: int = 1
    verbose_traffic: bool = False   # True=打印全部请求/响应明细


@dataclass
class SingleConfig:
    model: str
    prompt: str
    max_tokens: int = 128
    iterations: int = 5
    warmup: bool = True             # 先做一次预热请求（含 TLS 握手），不计数
    verbose_traffic: bool = False   # True=打印请求 body 与完整回复文本


# ---------- 报告 ----------

@dataclass
class StressReport:
    total: int = 0
    success: int = 0
    count_429: int = 0
    errors: int = 0
    elapsed_sec: float = 0.0
    rpm_total: float = 0.0
    rpm_success: float = 0.0
    avg_latency_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    first_429_at_request: int | None = None
    first_429_at_sec: float | None = None
    stopped_by_user: bool = False

    def summary_lines(self) -> list[str]:
        lines = [
            "══ 压测报告 ══",
            f"实测RPM(成功)={self.rpm_success:.1f} | 发出RPM={self.rpm_total:.1f}",
            f"总请求={self.total} 成功={self.success} 429={self.count_429} 错误={self.errors}",
            f"耗时={self.elapsed_sec:.1f}s"
            + ("（用户手动停止）" if self.stopped_by_user else ""),
        ]
        if self.success:
            lines.append(
                f"延迟 avg={self.avg_latency_ms:.0f}ms "
                f"p50={self.p50_ms:.0f}ms p95={self.p95_ms:.0f}ms"
            )
        if self.first_429_at_request is not None:
            lines.append(
                f"首个429出现于第{self.first_429_at_request}个请求"
                f"({self.first_429_at_sec:.1f}s)"
            )
        return lines


@dataclass
class SingleReport:
    iterations: int = 0
    success: int = 0
    ttf_min: float | None = None
    ttf_avg: float | None = None
    ttf_max: float | None = None
    avg_total_ms: float = 0.0
    total_output_tokens: int = 0
    tokens_per_sec: float | None = None   # 按 (总时长 - TTF) 口径
    stopped_by_user: bool = False

    def summary_lines(self) -> list[str]:
        lines = ["══ 单次性能报告 ══",
                 f"完成 {self.success}/{self.iterations} 次"
                 + ("（用户手动停止）" if self.stopped_by_user else "")]
        if self.ttf_min is not None:
            lines.append(
                f"首字节 TTF: min={self.ttf_min:.0f}ms "
                f"avg={self.ttf_avg:.0f}ms max={self.ttf_max:.0f}ms"
            )
        lines.append(f"平均总时长: {self.avg_total_ms:.0f}ms")
        if self.tokens_per_sec is not None:
            lines.append(
                f"输出 tokens 合计={self.total_output_tokens} | "
                f"速度≈{self.tokens_per_sec:.1f} tok/s（按生成时长口径）"
            )
        else:
            lines.append("输出 tokens: 服务未返回用量，速度不可得")
        return lines


# ---------- 日志总线 ----------

class LogBus:
    """工作线程 -> 队列的日志接口。队列消息格式：
    ("log", level, text) / ("counter", dict) / ("done", report)
    """

    def __init__(self, queue):
        self._q = queue

    def _log(self, level: str, msg: str):
        self._q.put(("log", level, msg))

    def step(self, msg):  self._log("STEP", msg)
    def info(self, msg):  self._log("INFO", msg)
    def warn(self, msg):  self._log("WARN", msg)
    def error(self, msg): self._log("ERROR", msg)

    def request(self, msg):
        self._log("REQ", msg)

    def response(self, msg):
        self._log("RSP", msg)

    def counter(self, **kwargs):
        self._q.put(("counter", kwargs))

    def finished(self, report):
        self._q.put(("done", report))


# ---------- 压测模式 ----------

class StressTester:
    """固定并发线程数，在 duration_sec 内持续发非流式请求。"""

    def __init__(self, provider_factory, cfg: StressConfig,
                 stop_event: threading.Event, bus: LogBus):
        self.factory = provider_factory
        self.cfg = cfg
        self.stop_event = stop_event
        self.bus = bus
        self._lock = threading.Lock()
        self._latencies: list[float] = []
        self._t_start = 0.0
        self.success = 0
        self.count_429 = 0
        self.errors = 0
        self.total = 0
        self.first_429_at_request: int | None = None
        self.first_429_at_sec: float | None = None

    def run(self):
        cfg = self.cfg
        deadline = monotonic() + cfg.duration_sec
        self.bus.step(
            f"开始压测 | 模型={cfg.model} 并发={cfg.concurrency} "
            f"时长={cfg.duration_sec}s max_tokens={cfg.max_tokens}"
        )
        threads = [
            threading.Thread(target=self._worker, args=(deadline, i),
                             name=f"stress-worker-{i}", daemon=True)
            for i in range(cfg.concurrency)
        ]
        self._t_start = monotonic()
        for t in threads:
            t.start()
        # 主循环：每秒汇报一次计数
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(timeout=1.0)
            self.bus.counter(success=self.success, c429=self.count_429,
                             errors=self.errors, total=self.total,
                             elapsed=monotonic() - self._t_start)
        elapsed = monotonic() - self._t_start
        report = self._build_report(elapsed)
        for line in report.summary_lines():
            self.bus.step(line)
        self.bus.finished(report)

    def _worker(self, deadline: float, worker_id: int):
        cfg = self.cfg
        provider = self.factory()   # 线程独享的 Session
        consecutive_429 = 0
        while not self.stop_event.is_set() and monotonic() < deadline:
            r = provider.chat(cfg.model, cfg.prompt, cfg.max_tokens,
                              timeout=(10, 30))
            self._record(r, worker_id)
            if r.is_rate_limited:
                consecutive_429 += 1
                # 退避：优先 Retry-After，否则指数退避，避免刷爆服务端
                wait = r.retry_after if r.retry_after else \
                    min(0.4 * (2 ** consecutive_429), 10.0)
                if consecutive_429 >= 3:
                    self._sleep_or_stop(wait)
                else:
                    self._sleep_or_stop(0.2)
            else:
                consecutive_429 = 0

    def _sleep_or_stop(self, sec: float):
        """可被停止按钮打断的睡眠。"""
        self.stop_event.wait(sec)

    def _record(self, r: ChatResult, worker_id: int):
        with self._lock:
            self.total += 1
            n = self.total
            if r.ok:
                self.success += 1
                self._latencies.append(r.latency_ms)
                # 只有勾选"详细流量日志"才打印每条成功请求的收发明细
                if self.cfg.verbose_traffic:
                    self.bus.request(f"[w{worker_id}#{n}] {r.request_dump}")
                    self.bus.response(
                        f"[w{worker_id}#{n}] {r.status_code} OK "
                        f"{r.latency_ms:.0f}ms | {r.response_dump}"
                    )
            elif r.is_rate_limited:
                self.count_429 += 1
                if self.first_429_at_request is None:
                    self.first_429_at_request = n
                    self.first_429_at_sec = monotonic() - self._t_start
                ra = f" retry-after={r.retry_after}s" if r.retry_after else ""
                self.bus.error(
                    f"[w{worker_id}#{n}] HTTP {r.status_code} 限流{ra} | "
                    f"{r.response_dump}"
                )
            else:
                self.errors += 1
                self.bus.error(
                    f"[w{worker_id}#{n}] HTTP {r.status_code} 错误 | "
                    f"{r.error or r.response_dump}"
                )

    def _build_report(self, elapsed: float) -> StressReport:
        report = StressReport(
            total=self.total, success=self.success,
            count_429=self.count_429, errors=self.errors,
            elapsed_sec=elapsed,
            stopped_by_user=self.stop_event.is_set(),
        )
        if elapsed > 0:
            report.rpm_total = self.total / elapsed * 60
            report.rpm_success = self.success / elapsed * 60
        if self._latencies:
            s = sorted(self._latencies)
            report.avg_latency_ms = statistics.mean(s)
            report.p50_ms = s[len(s) // 2]
            idx = min(int(len(s) * 0.95), len(s) - 1)
            report.p95_ms = s[idx]
        report.first_429_at_request = self.first_429_at_request
        report.first_429_at_sec = self.first_429_at_sec
        return report


# ---------- 单次模式 ----------

class SingleTester:
    """顺序发送少量流式请求，测量首字节时间 / 总时长 / token 速度。"""

    def __init__(self, provider_factory, cfg: SingleConfig,
                 stop_event: threading.Event, bus: LogBus):
        self.factory = provider_factory
        self.cfg = cfg
        self.stop_event = stop_event
        self.bus = bus

    def run(self):
        cfg = self.cfg
        provider = self.factory()
        self.bus.step(
            f"开始单次性能测试 | 模型={cfg.model} 次数={cfg.iterations} "
            f"max_tokens={cfg.max_tokens}"
        )
        if cfg.warmup and not self.stop_event.is_set():
            self.bus.info("预热请求（含 TLS 握手，不计入统计）…")
            r = provider.chat_stream(cfg.model, cfg.prompt, cfg.max_tokens,
                                     timeout=(10, 120))
            if r.ok:
                self.bus.info(f"预热完成 {r.latency_ms:.0f}ms")
            else:
                self.bus.warn(f"预热失败: {r.error or r.response_dump}")

        details = []
        for i in range(1, cfg.iterations + 1):
            if self.stop_event.is_set():
                break
            self.bus.step(f"第 {i}/{cfg.iterations} 次请求")
            if cfg.verbose_traffic:
                self.bus.request(f"body: {self._body_preview(provider, cfg)}")
            r = provider.chat_stream(cfg.model, cfg.prompt, cfg.max_tokens,
                                     timeout=(10, 120))
            if r.ok:
                ttf = r.ttf_ms if r.ttf_ms is not None else 0.0
                gen_ms = max(r.latency_ms - ttf, 1.0)
                speed = (r.output_tokens or 0) / (gen_ms / 1000) if r.output_tokens else None
                self.bus.response(
                    f"{r.status_code} OK | TTF={ttf:.0f}ms 总时长={r.latency_ms:.0f}ms "
                    f"输出={r.output_tokens if r.output_tokens is not None else '-'}tok "
                    f"速度={f'{speed:.1f}' if speed else '-'} tok/s"
                )
                if cfg.verbose_traffic:
                    self.bus.info(f"回复: {r.response_dump}")
                details.append(r)
            else:
                tag = "限流" if r.is_rate_limited else "错误"
                self.bus.error(
                    f"第 {i} 次失败({tag}) HTTP {r.status_code}: "
                    f"{r.error or r.response_dump}"
                )
                if r.is_rate_limited and r.retry_after:
                    self.bus.warn(f"被限流，等待 {r.retry_after}s 后继续")
                    self.stop_event.wait(r.retry_after)
            # 每次间隔 1 秒，防止误触限流
            if i < cfg.iterations:
                self.stop_event.wait(1.0)

        report = self._build_report(details, cfg)
        for line in report.summary_lines():
            self.bus.step(line)
        self.bus.finished(report)

    @staticmethod
    def _body_preview(provider, cfg: SingleConfig) -> str:
        body = provider._chat_body(cfg.model, cfg.prompt, cfg.max_tokens, True)
        return provider._dump(body)

    def _build_report(self, details: list[ChatResult], cfg: SingleConfig) -> SingleReport:
        report = SingleReport(iterations=cfg.iterations, success=len(details),
                              stopped_by_user=self.stop_event.is_set())
        if not details:
            return report
        ttfs = [r.ttf_ms for r in details if r.ttf_ms is not None]
        if ttfs:
            report.ttf_min = min(ttfs)
            report.ttf_max = max(ttfs)
            report.ttf_avg = statistics.mean(ttfs)
        report.avg_total_ms = statistics.mean(r.latency_ms for r in details)
        report.total_output_tokens = sum(r.output_tokens or 0 for r in details)
        gen_total = sum(
            max(r.latency_ms - (r.ttf_ms or 0), 1.0) for r in details
        )
        if report.total_output_tokens and gen_total > 0:
            report.tokens_per_sec = report.total_output_tokens / (gen_total / 1000)
        return report