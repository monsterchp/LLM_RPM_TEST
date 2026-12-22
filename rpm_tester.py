# -*- coding: utf-8 -*-
"""测试引擎：压测模式（固定并发闭环）+ 目标 RPM 模式（匀速开环）
+ 单次模式（延迟详情）。

本模块不知道 HTTP/API 格式 —— 通过 provider_factory 闭包获取
线程独享的 Provider（requests.Session 非线程安全，每线程一个）。
所有输出通过 LogBus 投递到队列，由 GUI 主线程渲染。
"""

import math
import random
import statistics
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, fields
from time import monotonic, sleep

from providers import ChatResult

CONNECT_TIMEOUT = 10
# 确定性错误：重试也不会成功，连续出现则判定为配置错误并自动终止
FATAL_STATUS = frozenset({400, 401, 403, 404, 405, 422})
FATAL_ABORT_THRESHOLD = 5
# 非详细模式下成功请求的日志采样：前 N 条全打印，之后每 M 条打印 1 条
SAMPLE_HEAD = 20
SAMPLE_EVERY = 20
# 点击停止后最多再等在途请求的时间，超时即放弃（结果不计入）
STOP_GRACE_SEC = 2.0
# 时间线最多输出的行数
TIMELINE_MAX_ROWS = 30
# 单次模式：测 tok/s 需要足够长的输出
SINGLE_DEFAULT_PROMPT = "请写一篇 500 字左右的短文，介绍人工智能的发展历程。"
SINGLE_DEFAULT_MAX_TOKENS = 1024
SINGLE_MIN_MAX_TOKENS = 512        # 低于此值时提示速度可能不准
SHORT_OUTPUT_TOKENS = 50           # 平均输出低于此值时速度不具参考性
SPEED_HINT = "建议 max_tokens≥512，并让 prompt 要求长输出（如「请写一篇 500 字的短文」）"


def backoff_seconds(attempt: int, base: float, cap: float) -> float:
    """指数退避 + ±20% 抖动；attempt 从 1 开始。"""
    return min(base * (2 ** (attempt - 1)), cap) * random.uniform(0.8, 1.2)


# ---------- 配置 ----------

@dataclass
class StressConfig:
    model: str
    prompt: str
    max_tokens: int = 64
    duration_sec: int = 60
    concurrency: int = 1
    verbose_traffic: bool = False   # True=打印全部请求/响应明细
    read_timeout: float = 60.0


@dataclass
class RateConfig:
    """按目标 RPM 匀速发请求（开环），不受响应延迟影响。
    ramp_step_rpm > 0 时阶梯递增：step, 2*step, …, target，每阶 step_sec 秒，
    某阶出现 429 后不再继续递增。"""
    model: str
    prompt: str
    max_tokens: int = 64
    target_rpm: int = 60
    duration_sec: int = 60          # 不递增时的总时长
    ramp_step_rpm: int = 0
    step_sec: int = 30
    max_concurrency: int = 50       # 在途请求上限，满了则本地丢弃
    verbose_traffic: bool = False
    read_timeout: float = 60.0

    def stages(self) -> list[tuple[int, int]]:
        """[(rpm, 秒数), …]"""
        if self.ramp_step_rpm > 0:
            rpms = list(range(self.ramp_step_rpm, self.target_rpm, self.ramp_step_rpm))
            return [(r, self.step_sec) for r in rpms + [self.target_rpm]]
        return [(self.target_rpm, self.duration_sec)]


@dataclass
class SingleConfig:
    model: str
    prompt: str
    max_tokens: int = SINGLE_DEFAULT_MAX_TOKENS
    iterations: int = 5
    warmup: bool = True             # 先做一次预热请求（含 TLS 握手），不计数
    verbose_traffic: bool = False   # True=打印请求 body 与完整回复文本
    read_timeout: float = 120.0


# ---------- 明细与报告 ----------

@dataclass
class RequestRecord:
    seq: int
    worker: str
    t_start_s: float                # 相对测试开始的发起时间
    t_end_s: float
    status: int
    outcome: str                    # ok / 429 / error
    latency_ms: float
    ttf_ms: float | None = None
    first_text_ms: float | None = None
    last_text_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    retry_after: float | None = None
    stage_rpm: int | None = None
    error: str | None = None


def _outcome(r: ChatResult) -> str:
    if r.ok:
        return "ok"
    return "429" if r.is_rate_limited else "error"


def _percentiles(values: list[float]) -> tuple[float, float, float]:
    """(p50, p95, p99)"""
    if len(values) == 1:
        return values[0], values[0], values[0]
    q = statistics.quantiles(values, n=100, method="inclusive")
    return statistics.median(values), q[94], q[98]


def peak_window_count(times: list[float], window: float = 60.0) -> int:
    """任意长度为 window 的时间窗口内的最大事件数。"""
    times = sorted(times)
    best = j = 0
    for i, t in enumerate(times):
        while t - times[j] >= window:
            j += 1
        best = max(best, i - j + 1)
    return best


class _ReportMixin:
    def to_dict(self) -> dict:
        """不含明细的报告字段（供导出）。"""
        return {f.name: getattr(self, f.name) for f in fields(self) if f.name != "records"}


@dataclass
class StressReport(_ReportMixin):
    mode: str = "stress"            # stress / rate
    total: int = 0
    success: int = 0
    count_429: int = 0
    errors: int = 0
    dropped: int = 0                # 目标 RPM 模式：本地在途已满而未发出
    elapsed_sec: float = 0.0        # 实际总耗时（含收尾）
    window_sec: float = 0.0         # 统计窗口：从开始到停止发新请求
    rpm_total: float = 0.0
    rpm_success: float = 0.0
    peak_60s_success: int | None = None
    tpm_input: float | None = None
    tpm_output: float | None = None
    avg_latency_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    first_429_at_request: int | None = None
    first_429_at_sec: float | None = None
    first_429_success_before: int | None = None   # 首个 429 之前累计成功数，可作限额参考
    first_429_retry_after: float | None = None
    first_429_headers: dict = field(default_factory=dict)
    stopped_by_user: bool = False
    aborted_reason: str | None = None
    ratelimit_headers: dict = field(default_factory=dict)
    timeline: list[dict] = field(default_factory=list)
    target_rpm: int | None = None
    stages: list[dict] = field(default_factory=list)
    sustainable_rpm: int | None = None
    records: list[RequestRecord] = field(default_factory=list, repr=False)

    def summary_lines(self) -> list[str]:
        title = "══ 目标 RPM 测试报告 ══" if self.mode == "rate" else "══ 压测报告 ══"
        lines = [title]
        if self.target_rpm is not None:
            lines.append(f"目标RPM={self.target_rpm}")
        lines += [
            f"实测RPM(成功)={self.rpm_success:.1f} | 发出RPM={self.rpm_total:.1f}",
            f"总请求={self.total} 成功={self.success} 429={self.count_429} 错误={self.errors}"
            + (f" 本地丢弃={self.dropped}" if self.dropped else ""),
            f"统计窗口={self.window_sec:.1f}s 总耗时={self.elapsed_sec:.1f}s"
            + ("（用户手动停止）" if self.stopped_by_user else ""),
        ]
        if self.aborted_reason:
            lines.append(f"自动终止: {self.aborted_reason}")
        if self.peak_60s_success is not None:
            lines.append(f"滑动 60s 窗口峰值成功数={self.peak_60s_success}")
        elif self.window_sec < 60:
            lines.append("统计窗口不足 60s，RPM 为按比例外推值，建议时长 ≥60s")
        if self.tpm_output is not None:
            lines.append(f"TPM: 输入≈{self.tpm_input:.0f} 输出≈{self.tpm_output:.0f}")
        if self.success:
            lines.append(
                f"延迟 avg={self.avg_latency_ms:.0f}ms p50={self.p50_ms:.0f}ms "
                f"p95={self.p95_ms:.0f}ms p99={self.p99_ms:.0f}ms"
            )
        if self.first_429_at_request is not None:
            ra = (f"，Retry-After={self.first_429_retry_after:g}s"
                  if self.first_429_retry_after is not None else "")
            lines.append(
                f"首个429出现于第{self.first_429_at_request}个请求"
                f"({self.first_429_at_sec:.1f}s)，此前累计成功"
                f"{self.first_429_success_before}次（可作限额参考）{ra}"
            )
        if self.ratelimit_headers:
            hdrs = " ".join(f"{k}={v}" for k, v in sorted(self.ratelimit_headers.items()))
            lines.append(f"服务端限额响应头(所有响应合并，取最新值): {hdrs}")
        if self.first_429_headers:
            hdrs = " ".join(f"{k}={v}" for k, v in sorted(self.first_429_headers.items()))
            lines.append(f"首个429的完整响应头: {hdrs}")
        if self.stages:
            lines.append("各阶段: 目标RPM | 发出 | 成功 | 429 | 错误 | 丢弃")
            for s in self.stages:
                lines.append(f"  {s['rpm']:>6} | {s['sent']:>4} | {s['success']:>4} | "
                             f"{s['c429']:>4} | {s['errors']:>4} | {s['dropped']:>4}")
            if self.sustainable_rpm is not None:
                lines.append(f"可持续 RPM ≈ {self.sustainable_rpm}（最后一个无 429 的阶段）")
        if len(self.timeline) > 1:
            lines.append("时间线（按发起时间分段，折算为每分钟）:")
            for b in self.timeline:
                lines.append(
                    f"  {b['start_s']:>5.0f}-{b['end_s']:<5.0f}s 成功RPM={b['success_rpm']:.0f} "
                    f"429={b['c429']} 错误={b['errors']}"
                )
        return lines


@dataclass
class SingleReport(_ReportMixin):
    mode: str = "single"
    iterations: int = 0
    success: int = 0
    ttf_min: float | None = None
    ttf_avg: float | None = None
    ttf_max: float | None = None
    first_text_min: float | None = None
    first_text_avg: float | None = None
    first_text_max: float | None = None
    avg_total_ms: float = 0.0
    total_output_tokens: int = 0
    avg_output_tokens: float | None = None
    tokens_per_sec: float | None = None         # 汇总：Σtokens / Σ解码时长
    tokens_per_sec_median: float | None = None  # 每次速度的中位数，不受单个异常值左右
    tail_avg_ms: float | None = None            # 末 token → 流结束 的等待
    tail_max_ms: float | None = None
    short_output: bool = False                  # 输出过短，速度不具参考性
    stopped_by_user: bool = False
    aborted_reason: str | None = None
    records: list[RequestRecord] = field(default_factory=list, repr=False)

    def summary_lines(self) -> list[str]:
        lines = ["══ 单次性能报告 ══",
                 f"完成 {self.success}/{self.iterations} 次"
                 + ("（用户手动停止）" if self.stopped_by_user else "")]
        if self.aborted_reason:
            lines.append(f"自动终止: {self.aborted_reason}")
        if self.ttf_min is not None:
            lines.append(
                f"首字节 TTF: min={self.ttf_min:.0f}ms "
                f"avg={self.ttf_avg:.0f}ms max={self.ttf_max:.0f}ms"
            )
        if self.first_text_min is not None:
            lines.append(
                f"首 token: min={self.first_text_min:.0f}ms "
                f"avg={self.first_text_avg:.0f}ms max={self.first_text_max:.0f}ms"
            )
        lines.append(f"平均总时长: {self.avg_total_ms:.0f}ms")
        if self.tokens_per_sec is not None:
            lines.append(
                f"输出 tokens 合计={self.total_output_tokens} "
                f"平均={self.avg_output_tokens:.0f}/次 | "
                f"速度: 汇总≈{self.tokens_per_sec:.1f} tok/s "
                f"中位数≈{self.tokens_per_sec_median:.1f} tok/s（首→末 token 口径）"
            )
            if self.tail_avg_ms is not None:
                lines.append(f"尾部等待（末 token→流结束，不计入速度）: "
                             f"avg={self.tail_avg_ms:.0f}ms max={self.tail_max_ms:.0f}ms")
            if self.short_output:
                lines.append(f"⚠ 平均输出仅 {self.avg_output_tokens:.0f} tok，"
                             f"速度不具参考性；{SPEED_HINT}")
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


# ---------- 压测 / 目标 RPM 公共基类 ----------

class _LoadTesterBase:
    mode = ""

    def __init__(self, provider_factory, cfg, stop_event: threading.Event, bus: LogBus):
        self.factory = provider_factory
        self.cfg = cfg
        self.stop_event = stop_event
        self.bus = bus
        self._lock = threading.Lock()
        self._abort = threading.Event()
        self.aborted_reason: str | None = None
        self._closed = False
        self._records: list[RequestRecord] = []
        self._ratelimit_headers: dict = {}
        self._t_start = 0.0
        self._stop_at: float | None = None   # 相对时间：停止发新请求的时刻
        self._consecutive_fatal = 0
        self._last_counter = 0.0
        self.success = 0
        self.count_429 = 0
        self.errors = 0
        self.total = 0
        self.dropped = 0
        self.first_429_at_request: int | None = None
        self.first_429_at_sec: float | None = None
        self.first_429_success_before: int | None = None
        self.first_429_retry_after: float | None = None
        self.first_429_headers: dict = {}

    def _now(self) -> float:
        return monotonic() - self._t_start

    def _should_stop(self) -> bool:
        return self.stop_event.is_set() or self._abort.is_set()

    def _mark_stop(self):
        if self._stop_at is None:
            self._stop_at = self._now()

    def _sleep(self, sec: float):
        """可被停止按钮 / 自动终止打断的睡眠。"""
        end = monotonic() + sec
        while not self._should_stop():
            remain = end - monotonic()
            if remain <= 0:
                return
            self.stop_event.wait(min(remain, 0.2))

    def _emit_counter(self, force: bool = False):
        now = monotonic()
        if force or now - self._last_counter >= 1.0:
            self._last_counter = now
            self.bus.counter(success=self.success, c429=self.count_429,
                             errors=self.errors, total=self.total,
                             elapsed=now - self._t_start)

    def _wait_until_idle(self, is_busy) -> None:
        """等待在途请求结束；停止后最多再等 STOP_GRACE_SEC，之后放弃。"""
        stop_seen = None
        while is_busy():
            self._emit_counter()
            if self._should_stop():
                self._mark_stop()
                stop_seen = stop_seen or monotonic()
                if monotonic() - stop_seen > STOP_GRACE_SEC:
                    self.bus.warn("已放弃仍在途的请求（结果不计入统计）")
                    break
            sleep(0.1)
        with self._lock:
            self._closed = True
        self._emit_counter(force=True)

    def _record(self, r: ChatResult, worker: str, t_start: float,
                stage_rpm: int | None = None) -> None:
        t_end = self._now()
        with self._lock:
            if self._closed:
                return
            self.total += 1
            n = self.total
            if r.ratelimit_headers:
                # 有的服务只在部分响应（如 429）里带具体额度，合并而不是覆盖
                self._ratelimit_headers.update(r.ratelimit_headers)
            outcome = _outcome(r)
            self._records.append(RequestRecord(
                seq=n, worker=worker, t_start_s=round(t_start, 3), t_end_s=round(t_end, 3),
                status=r.status_code, outcome=outcome, latency_ms=round(r.latency_ms, 1),
                input_tokens=r.input_tokens, output_tokens=r.output_tokens,
                retry_after=r.retry_after, stage_rpm=stage_rpm,
                error=None if r.ok else (r.error or r.response_dump)[:300],
            ))
            tag = f"[{worker}#{n}]"
            if outcome == "ok":
                self.success += 1
                self._consecutive_fatal = 0
                s = self.success
                if self.cfg.verbose_traffic or s <= SAMPLE_HEAD or s % SAMPLE_EVERY == 0:
                    self.bus.request(f"{tag} {r.request_dump}")
                    self.bus.response(
                        f"{tag} {r.status_code} OK {r.latency_ms:.0f}ms | {r.response_dump}")
                    if not self.cfg.verbose_traffic and s == SAMPLE_HEAD:
                        self.bus.info(f"后续成功请求每 {SAMPLE_EVERY} 条打印 1 条"
                                      "（勾选「详细流量日志」可全量打印）")
            elif outcome == "429":
                self.count_429 += 1
                self._consecutive_fatal = 0
                if self.first_429_at_request is None:
                    self.first_429_at_request = n
                    self.first_429_at_sec = t_end
                    self.first_429_success_before = self.success
                    self.first_429_retry_after = r.retry_after
                    self.first_429_headers = dict(r.error_headers)
                    if r.error_headers:
                        hdrs = " ".join(f"{k}={v}" for k, v in sorted(r.error_headers.items()))
                        self.bus.info(f"{tag} 首个429的完整响应头: {hdrs}")
                ra = f" retry-after={r.retry_after:g}s" if r.retry_after is not None else ""
                self.bus.error(f"{tag} HTTP {r.status_code} 限流{ra} | {r.response_dump}")
            else:
                self.errors += 1
                self.bus.error(f"{tag} HTTP {r.status_code} 错误 | "
                               f"{r.error or r.response_dump}")
                if r.status_code in FATAL_STATUS:
                    self._consecutive_fatal += 1
                    if (self._consecutive_fatal >= FATAL_ABORT_THRESHOLD
                            and not self._abort.is_set()):
                        self.aborted_reason = (
                            f"连续 {self._consecutive_fatal} 次 HTTP {r.status_code}，"
                            "疑似 URL / Key / 模型名配置错误")
                        self._abort.set()
                        self._mark_stop()
                        self.bus.error(f"测试已自动终止：{self.aborted_reason}")
                else:
                    self._consecutive_fatal = 0

    def _build_report(self, window: float, elapsed: float, **extra) -> StressReport:
        recs = list(self._records)
        report = StressReport(
            mode=self.mode, total=self.total, success=self.success,
            count_429=self.count_429, errors=self.errors, dropped=self.dropped,
            elapsed_sec=elapsed, window_sec=window,
            stopped_by_user=self.stop_event.is_set(),
            aborted_reason=self.aborted_reason,
            ratelimit_headers=dict(self._ratelimit_headers),
            first_429_at_request=self.first_429_at_request,
            first_429_at_sec=self.first_429_at_sec,
            first_429_success_before=self.first_429_success_before,
            first_429_retry_after=self.first_429_retry_after,
            first_429_headers=self.first_429_headers,
            records=recs, **extra,
        )
        ok = [r for r in recs if r.outcome == "ok"]
        # 所有记录都在窗口内发起，用窗口时长（而非含收尾的总耗时）做分母
        if window > 0:
            report.rpm_total = len(recs) / window * 60
            report.rpm_success = len(ok) / window * 60
            if any(r.output_tokens is not None for r in ok):
                report.tpm_input = sum(r.input_tokens or 0 for r in ok) / window * 60
                report.tpm_output = sum(r.output_tokens or 0 for r in ok) / window * 60
        if window >= 60:
            report.peak_60s_success = peak_window_count([r.t_start_s for r in ok])
        if ok:
            lat = [r.latency_ms for r in ok]
            report.avg_latency_ms = statistics.mean(lat)
            report.p50_ms, report.p95_ms, report.p99_ms = _percentiles(lat)
        report.timeline = self._timeline(recs, window)
        return report

    @staticmethod
    def _timeline(recs: list[RequestRecord], window: float) -> list[dict]:
        if window <= 0 or not recs:
            return []
        bucket = max(10, math.ceil(window / TIMELINE_MAX_ROWS / 10) * 10)
        n = max(math.ceil(window / bucket), 1)
        rows = [{"start_s": i * bucket, "end_s": min((i + 1) * bucket, window),
                 "success": 0, "c429": 0, "errors": 0} for i in range(n)]
        for r in recs:
            row = rows[min(int(r.t_start_s // bucket), n - 1)]
            key = {"ok": "success", "429": "c429"}.get(r.outcome, "errors")
            row[key] += 1
        for row in rows:
            span = max(row["end_s"] - row["start_s"], 1e-6)
            row["success_rpm"] = row["success"] / span * 60
        return rows


# ---------- 压测模式（固定并发，闭环） ----------

class StressTester(_LoadTesterBase):
    """固定并发线程数，在 duration_sec 内持续发非流式请求。"""
    mode = "stress"

    def run(self):
        cfg = self.cfg
        self.bus.step(
            f"开始压测 | 模型={cfg.model} 并发={cfg.concurrency} "
            f"时长={cfg.duration_sec}s max_tokens={cfg.max_tokens}"
        )
        self._t_start = monotonic()
        deadline = self._t_start + cfg.duration_sec
        threads = [
            threading.Thread(target=self._worker, args=(deadline, i),
                             name=f"stress-worker-{i}", daemon=True)
            for i in range(cfg.concurrency)
        ]
        for t in threads:
            t.start()
        self._wait_until_idle(lambda: any(t.is_alive() for t in threads))
        elapsed = self._now()
        window = min(cfg.duration_sec, self._stop_at if self._stop_at is not None else math.inf)
        report = self._build_report(window, elapsed)
        for line in report.summary_lines():
            self.bus.step(line)
        self.bus.finished(report)

    def _worker(self, deadline: float, worker_id: int):
        cfg = self.cfg
        provider = self.factory()   # 线程独享的 Session
        n429 = nerr = 0
        try:
            while not self._should_stop() and monotonic() < deadline:
                t0 = self._now()
                r = provider.chat(cfg.model, cfg.prompt, cfg.max_tokens,
                                  timeout=(CONNECT_TIMEOUT, cfg.read_timeout))
                self._record(r, f"w{worker_id}", t0)
                if r.ok:
                    n429 = nerr = 0
                    continue
                if r.is_rate_limited:
                    # 优先遵守服务端 Retry-After，否则指数退避
                    n429, nerr = n429 + 1, 0
                    wait = r.retry_after if r.retry_after is not None \
                        else backoff_seconds(n429, 0.5, 30.0)
                else:
                    # 网络错误 / 5xx 等也退避，避免无间隔地刷请求
                    nerr, n429 = nerr + 1, 0
                    wait = backoff_seconds(nerr, 0.5, 10.0)
                self._sleep(min(wait, max(deadline - monotonic(), 0.0)))
        finally:
            provider.close()


# ---------- 目标 RPM 模式（匀速，开环） ----------

class RateTester(_LoadTesterBase):
    """按目标速率匀速发请求（不因 429 退避），用于验证能否稳定达到 X RPM。"""
    mode = "rate"

    def __init__(self, provider_factory, cfg: RateConfig,
                 stop_event: threading.Event, bus: LogBus):
        super().__init__(provider_factory, cfg, stop_event, bus)
        self._tls = threading.local()
        self._providers: list = []
        self._inflight = 0
        self._stage_stats: list[dict] = []

    def run(self):
        cfg = self.cfg
        stages = cfg.stages()
        ramp = len(stages) > 1
        self.bus.step(
            f"开始目标 RPM 测试 | 模型={cfg.model} 目标RPM={cfg.target_rpm} "
            + (f"阶梯步长={cfg.ramp_step_rpm} 每阶={cfg.step_sec}s"
               if ramp else f"时长={cfg.duration_sec}s")
            + f" 在途上限={cfg.max_concurrency} max_tokens={cfg.max_tokens}"
        )
        pool = ThreadPoolExecutor(max_workers=cfg.max_concurrency,
                                  thread_name_prefix="rate-worker")
        self._t_start = monotonic()
        stage_start = 0.0
        try:
            for idx, (rpm, sec) in enumerate(stages):
                if self._should_stop():
                    break
                st = {"rpm": rpm, "sec": sec, "sent": 0, "success": 0,
                      "c429": 0, "errors": 0, "dropped": 0}
                self._stage_stats.append(st)
                if ramp:
                    self.bus.step(f"阶段 {idx + 1}/{len(stages)}: 目标 {rpm} RPM，持续 {sec}s")
                self._dispatch_stage(pool, st, stage_start, stage_start + sec)
                stage_start += sec
                if ramp and st["c429"] > 0 and idx < len(stages) - 1:
                    self.bus.warn(f"阶段 {rpm} RPM 已出现 429，停止继续递增")
                    break
            self._mark_stop()
            self._wait_until_idle(lambda: self._inflight > 0)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
            with self._lock:
                providers = list(self._providers)
            for p in providers:
                try:
                    p.close()
                except Exception:
                    pass
        elapsed = self._now()
        window = self._stop_at if self._stop_at is not None else elapsed
        sustainable = None
        if ramp:
            for st in self._stage_stats:
                if st["c429"] > 0:
                    break
                sustainable = st["rpm"]
        report = self._build_report(window, elapsed, target_rpm=cfg.target_rpm,
                                    stages=self._stage_stats if ramp else [],
                                    sustainable_rpm=sustainable)
        for line in report.summary_lines():
            self.bus.step(line)
        self.bus.finished(report)

    def _dispatch_stage(self, pool, st: dict, t_begin: float, t_end: float):
        interval = 60.0 / st["rpm"]
        k = 0
        warned = False
        while not self._should_stop():
            t_next = t_begin + k * interval
            if t_next >= t_end:
                # 等到阶段结束再切换，保证统计窗口与计划时长一致
                t_next = t_end
            while not self._should_stop() and self._now() < t_next:
                self._emit_counter()
                self.stop_event.wait(min(t_next - self._now(), 0.2))
            if self._should_stop() or t_next >= t_end:
                break
            with self._lock:
                full = self._inflight >= self.cfg.max_concurrency
                if full:
                    self.dropped += 1
                    st["dropped"] += 1
                else:
                    self._inflight += 1
                    st["sent"] += 1
            if full:
                if not warned:
                    warned = True
                    self.bus.warn(f"在途请求已达上限 {self.cfg.max_concurrency}，"
                                  "本地丢弃请求（可调大并发数）")
            else:
                pool.submit(self._fire, st)
            k += 1
            self._emit_counter()

    def _provider(self):
        p = getattr(self._tls, "provider", None)
        if p is None:
            p = self._tls.provider = self.factory()
            with self._lock:
                self._providers.append(p)
        return p

    def _fire(self, st: dict):
        cfg = self.cfg
        try:
            t0 = self._now()
            r = self._provider().chat(cfg.model, cfg.prompt, cfg.max_tokens,
                                      timeout=(CONNECT_TIMEOUT, cfg.read_timeout))
            self._record(r, threading.current_thread().name.replace("rate-worker_", "r"),
                         t0, stage_rpm=st["rpm"])
            with self._lock:
                if not self._closed:
                    key = {"ok": "success", "429": "c429"}.get(_outcome(r), "errors")
                    st[key] += 1
        except Exception as e:  # 兜底，避免线程池吞掉异常
            self.bus.error(f"请求线程异常: {e}")
        finally:
            with self._lock:
                self._inflight -= 1


# ---------- 单次模式 ----------

class SingleTester:
    """顺序发送少量流式请求，测量首字节时间 / 首 token / 总时长 / token 速度。"""

    def __init__(self, provider_factory, cfg: SingleConfig,
                 stop_event: threading.Event, bus: LogBus):
        self.factory = provider_factory
        self.cfg = cfg
        self.stop_event = stop_event
        self.bus = bus
        self.aborted_reason: str | None = None

    def _call(self, provider) -> ChatResult | None:
        """在辅助线程中发请求，停止后最多等 STOP_GRACE_SEC；放弃时返回 None。"""
        cfg = self.cfg
        box: dict = {}

        def target():
            try:
                box["r"] = provider.chat_stream(cfg.model, cfg.prompt, cfg.max_tokens,
                                                timeout=(CONNECT_TIMEOUT, cfg.read_timeout),
                                                cancel_event=self.stop_event)
            except Exception as e:  # 被放弃后 Session 关闭等情况
                box["r"] = ChatResult(error=f"请求异常: {e}")

        t = threading.Thread(target=target, daemon=True)
        t.start()
        while t.is_alive():
            t.join(0.2)
            if self.stop_event.is_set():
                t.join(STOP_GRACE_SEC)
                break
        return box.get("r")

    def run(self):
        cfg = self.cfg
        provider = self.factory()
        self.bus.step(
            f"开始单次性能测试 | 模型={cfg.model} 次数={cfg.iterations} "
            f"max_tokens={cfg.max_tokens}"
        )
        if cfg.max_tokens < SINGLE_MIN_MAX_TOKENS:
            self.bus.warn(f"max_tokens={cfg.max_tokens} 偏小，输出过短时 tok/s 不准；{SPEED_HINT}")
        t_begin = monotonic()
        records: list[RequestRecord] = []
        details: list[ChatResult] = []
        try:
            if cfg.warmup and not self.stop_event.is_set():
                self.bus.info("预热请求（含 TLS 握手，不计入统计）…")
                r = self._call(provider)
                if r is not None and r.ok:
                    self.bus.info(f"预热完成 {r.latency_ms:.0f}ms")
                elif r is not None and not r.cancelled:
                    self.bus.warn(f"预热失败: {r.error or r.response_dump}")

            for i in range(1, cfg.iterations + 1):
                if self.stop_event.is_set() or self.aborted_reason:
                    break
                self.bus.step(f"第 {i}/{cfg.iterations} 次请求")
                if cfg.verbose_traffic:
                    self.bus.request("body: " + provider.build_request_preview(
                        cfg.model, cfg.prompt, cfg.max_tokens, stream=True))
                t0 = monotonic() - t_begin
                r = self._call(provider)
                if r is None or r.cancelled:
                    break
                records.append(RequestRecord(
                    seq=i, worker="single", t_start_s=round(t0, 3),
                    t_end_s=round(monotonic() - t_begin, 3), status=r.status_code,
                    outcome=_outcome(r), latency_ms=round(r.latency_ms, 1),
                    ttf_ms=r.ttf_ms, first_text_ms=r.first_text_ms,
                    last_text_ms=r.last_text_ms,
                    input_tokens=r.input_tokens, output_tokens=r.output_tokens,
                    retry_after=r.retry_after,
                    error=None if r.ok else (r.error or r.response_dump)[:300],
                ))
                if r.ok:
                    speed = self._speed(r)
                    tail = self._tail_ms(r)
                    ft = f"{r.first_text_ms:.0f}ms" if r.first_text_ms is not None else "-"
                    ttf = f"{r.ttf_ms:.0f}ms" if r.ttf_ms is not None else "-"
                    self.bus.response(
                        f"{r.status_code} OK | TTF={ttf} 首token={ft} "
                        f"总时长={r.latency_ms:.0f}ms "
                        f"输出={r.output_tokens if r.output_tokens is not None else '-'}tok "
                        f"速度={f'{speed:.1f}' if speed else '-'} tok/s"
                        + (f" 尾部等待={tail:.0f}ms" if tail is not None else "")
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
                    if r.status_code in FATAL_STATUS:
                        self.aborted_reason = (f"HTTP {r.status_code}，"
                                               "疑似 URL / Key / 模型名配置错误")
                        self.bus.error(f"测试已自动终止：{self.aborted_reason}")
                        break
                    if r.is_rate_limited:
                        wait = r.retry_after if r.retry_after is not None else 5.0
                        self.bus.warn(f"被限流，等待 {wait:g}s 后继续")
                        self.stop_event.wait(wait)
                # 每次间隔 1 秒，防止误触限流
                if i < cfg.iterations:
                    self.stop_event.wait(1.0)
        finally:
            provider.close()

        report = self._build_report(details, cfg)
        report.records = records
        report.aborted_reason = self.aborted_reason
        for line in report.summary_lines():
            self.bus.step(line)
        self.bus.finished(report)

    @staticmethod
    def _decode(r: ChatResult) -> tuple[int, float] | None:
        """解码阶段的 (tokens, 毫秒)。

        优先用首→末 token 片段的间隔，(N-1) 个 token 对应 N 个片段之间的时间，
        末片段之后服务端迟迟不结束流的等待不计入。片段时间不可用（如整段一次
        返回）时退回 总时长 - 首 token 时间。
        """
        n = r.output_tokens
        if not n:
            return None
        first, last = r.first_text_ms, r.last_text_ms
        if n > 1 and first is not None and last is not None and last - first >= 1.0:
            return n - 1, last - first
        start = first if first is not None else (r.ttf_ms or 0.0)
        return n, max(r.latency_ms - start, 1.0)

    @classmethod
    def _speed(cls, r: ChatResult) -> float | None:
        d = cls._decode(r)
        return d[0] / (d[1] / 1000) if d else None

    @staticmethod
    def _tail_ms(r: ChatResult) -> float | None:
        if r.last_text_ms is None:
            return None
        return max(r.latency_ms - r.last_text_ms, 0.0)

    def _build_report(self, details: list[ChatResult], cfg: SingleConfig) -> SingleReport:
        report = SingleReport(iterations=cfg.iterations, success=len(details),
                              stopped_by_user=self.stop_event.is_set())
        if not details:
            return report
        ttfs = [r.ttf_ms for r in details if r.ttf_ms is not None]
        if ttfs:
            report.ttf_min, report.ttf_max = min(ttfs), max(ttfs)
            report.ttf_avg = statistics.mean(ttfs)
        fts = [r.first_text_ms for r in details if r.first_text_ms is not None]
        if fts:
            report.first_text_min, report.first_text_max = min(fts), max(fts)
            report.first_text_avg = statistics.mean(fts)
        report.avg_total_ms = statistics.mean(r.latency_ms for r in details)
        with_usage = [r for r in details if r.output_tokens]
        report.total_output_tokens = sum(r.output_tokens for r in with_usage)
        if with_usage:
            decodes = [self._decode(r) for r in with_usage]
            report.tokens_per_sec = (sum(n for n, _ in decodes)
                                     / (sum(ms for _, ms in decodes) / 1000))
            report.tokens_per_sec_median = statistics.median(
                n / (ms / 1000) for n, ms in decodes)
            report.avg_output_tokens = report.total_output_tokens / len(with_usage)
            report.short_output = report.avg_output_tokens < SHORT_OUTPUT_TOKENS
        tails = [t for t in (self._tail_ms(r) for r in details) if t is not None]
        if tails:
            report.tail_avg_ms, report.tail_max_ms = statistics.mean(tails), max(tails)
        return report
