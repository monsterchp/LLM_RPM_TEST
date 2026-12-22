# -*- coding: utf-8 -*-
"""LLM RPM 测试工具 — Tkinter GUI 入口。

线程模型：一切网络调用在子线程；一切 Tk 控件操作在主线程；
两者只通过 queue.Queue 通信（("log", level, text) / ("counter", dict)
/ ("done", report) / ("models", list)）。
"""

import ctypes
import queue
import re
import threading
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, simpledialog, ttk
from urllib.parse import urlparse

from exporter import export_report
from providers import (
    KIND_ANTHROPIC, KIND_AUTO, KIND_OPENAI,
    ProviderError, create_provider, detect_provider_kind,
)
from presets import PRESET_FILENAME, Preset, load_presets, preset_path, save_presets
from rpm_tester import (
    SINGLE_DEFAULT_MAX_TOKENS, SINGLE_DEFAULT_PROMPT,
    LogBus, RateConfig, RateTester, SingleConfig, SingleTester,
    StressConfig, StressTester,
)

# Windows 高 DPI 感知（失败也无妨）
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

UI_FONT = ("Microsoft YaHei UI", 9)
MONO_FONT = ("Consolas", 9)

# 日志等级 -> (中文标签, tag 名, 颜色)
LEVEL_STYLE = {
    "STEP":  ("步骤", "step", "#1565C0"),
    "INFO":  ("信息", "info", "#333333"),
    "WARN":  ("警告", "warn", "#E65100"),
    "ERROR": ("错误", "error", "#C62828"),
    "REQ":   ("请求", "traffic", "#616161"),
    "RSP":   ("响应", "traffic", "#616161"),
}

LOG_MAX_LINES = 8000
LOG_TRIM_TO = 6000

MODE_STRESS = "压测模式（固定并发，测 RPM 上限）"
MODE_RATE = "目标 RPM 模式（匀速发送）"
MODE_SINGLE = "单次模式（测延迟详情）"

MAX_CONCURRENCY = 200
MAX_SINGLE_ITERATIONS = 50
DEFAULT_DURATION_SEC = 60          # 压测 / 目标 RPM 模式默认时长，覆盖一个完整的分钟窗口
DEFAULT_SINGLE_ITERATIONS = 5
DEFAULT_PROMPT = "Say hi in one short sentence."
DEFAULT_MAX_TOKENS = 64


class InputError(ValueError):
    """界面参数校验失败。"""


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.q: queue.Queue = queue.Queue()
        self.stop_event = threading.Event()
        self.worker_thread: threading.Thread | None = None
        self.busy = False
        self.last_result: tuple | None = None   # (report, config, meta) 供导出
        self._pending: tuple | None = None       # 运行中测试的 (config, meta)
        self._settings_by_mode: dict[str, tuple[int, int, int, str]] = {}
        self._build_ui()
        self._poll_queue()
        root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---------- UI 构建 ----------

    def _build_ui(self):
        self.root.title("LLM RPM 测试工具")
        self.root.geometry("1000x760")
        style = ttk.Style()
        style.configure(".", font=UI_FONT)

        main = ttk.Frame(self.root, padding=8)
        main.pack(fill=tk.BOTH, expand=True)

        # 1) 连接配置
        conn = ttk.LabelFrame(main, text="连接配置", padding=6)
        conn.pack(fill=tk.X)
        conn.columnconfigure(1, weight=1)

        ttk.Label(conn, text="Base URL:").grid(row=0, column=0, sticky="w")
        self.url_var = tk.StringVar(value="")
        self.presets: list[Preset] = []
        self.url_combo = ttk.Combobox(conn, textvariable=self.url_var, height=25)
        self.url_combo.grid(row=0, column=1, sticky="ew", padx=4, pady=2)
        self.url_combo.bind("<<ComboboxSelected>>", self._on_preset_selected)
        self.reload_btn = ttk.Button(conn, text="重新加载 CSV", command=self._load_presets)
        self.reload_btn.grid(row=0, column=2, sticky="w", padx=4)
        ttk.Label(conn, text=f"可从下拉选择（来自 {PRESET_FILENAME}），也可直接输入；自动补 /v1")\
            .grid(row=3, column=1, columnspan=2, sticky="w", padx=4)

        ttk.Label(conn, text="API Key:").grid(row=1, column=0, sticky="w")
        self.key_var = tk.StringVar(value="")
        self.key_entry = ttk.Entry(conn, textvariable=self.key_var, show="*")
        self.key_entry.grid(row=1, column=1, sticky="ew", padx=4, pady=2)
        preset_btns = ttk.Frame(conn)
        preset_btns.grid(row=1, column=2, sticky="w", padx=4)
        self.save_preset_btn = ttk.Button(preset_btns, text="保存到 CSV",
                                          command=self.on_save_preset, state=tk.DISABLED)
        self.save_preset_btn.pack(side=tk.LEFT)
        self.del_preset_btn = ttk.Button(preset_btns, text="从 CSV 删除",
                                         command=self.on_delete_preset, state=tk.DISABLED)
        self.del_preset_btn.pack(side=tk.LEFT, padx=(4, 0))
        self.url_var.trace_add("write", self._update_preset_buttons)
        self.key_var.trace_add("write", self._update_preset_buttons)

        ttk.Label(conn, text="API 格式:").grid(row=2, column=0, sticky="w")
        self.kind_var = tk.StringVar(value=KIND_OPENAI)
        kind_box = ttk.Combobox(conn, textvariable=self.kind_var, width=16,
                                values=[KIND_OPENAI, KIND_ANTHROPIC, KIND_AUTO],
                                state="readonly")
        kind_box.grid(row=2, column=1, sticky="w", padx=4, pady=2)
        self.list_btn = ttk.Button(conn, text="列出模型", command=self.on_list_models)
        self.list_btn.grid(row=2, column=2, sticky="w", padx=4)

        # 2) 模型选择
        model = ttk.LabelFrame(main, text="模型", padding=6)
        model.pack(fill=tk.X, pady=(6, 0))
        model.columnconfigure(1, weight=1)
        ttk.Label(model, text="模型名称:").grid(row=0, column=0, sticky="w")
        self.model_var = tk.StringVar(value="")
        self.all_models: list[str] = []
        self.model_combo = ttk.Combobox(model, textvariable=self.model_var, height=25)
        self.model_combo.grid(row=0, column=1, sticky="ew", padx=4)
        ttk.Label(model, text="可从下拉选择，也可直接输入").grid(row=0, column=2, sticky="w", padx=4)

        ttk.Label(model, text="名称过滤:").grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.filter_var = tk.StringVar(value="")
        ttk.Entry(model, textvariable=self.filter_var)\
            .grid(row=1, column=1, sticky="ew", padx=4, pady=(4, 0))
        self.filter_hint = ttk.Label(model, text="如 deepseek（不区分大小写，空格分隔多个关键词）")
        self.filter_hint.grid(row=1, column=2, sticky="w", padx=4, pady=(4, 0))
        self.filter_var.trace_add("write", lambda *_: self._apply_model_filter())

        # 3) 测试配置
        test = ttk.LabelFrame(main, text="测试配置", padding=6)
        test.pack(fill=tk.X, pady=(6, 0))
        test.columnconfigure(9, weight=1)

        ttk.Label(test, text="模式:").grid(row=0, column=0, sticky="w")
        self.mode_var = tk.StringVar(value=MODE_STRESS)
        mode_box = ttk.Combobox(
            test, textvariable=self.mode_var, width=30, state="readonly",
            values=[MODE_STRESS, MODE_RATE, MODE_SINGLE])
        mode_box.grid(row=0, column=1, columnspan=2, sticky="w", padx=4)

        ttk.Label(test, text="时长(秒)/次数:").grid(row=0, column=3, sticky="w", padx=(8, 0))
        self.duration_var = tk.IntVar(value=DEFAULT_DURATION_SEC)
        self.duration_spin = ttk.Spinbox(test, from_=1, to=3600, width=6,
                                         textvariable=self.duration_var)
        self.duration_spin.grid(row=0, column=4, padx=4)
        self.duration_hint = ttk.Label(test, text="压测时长(秒)")
        self.duration_hint.grid(row=0, column=5, columnspan=3, sticky="w")
        mode_box.bind("<<ComboboxSelected>>", self._on_mode_change)

        self.concurrency_label = ttk.Label(test, text="并发数:")
        self.concurrency_label.grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.concurrency_var = tk.IntVar(value=1)
        self.concurrency_spin = ttk.Spinbox(test, from_=1, to=MAX_CONCURRENCY, width=6,
                                            textvariable=self.concurrency_var)
        self.concurrency_spin.grid(row=1, column=1, sticky="w", padx=4, pady=(4, 0))

        ttk.Label(test, text="max_tokens:").grid(row=1, column=3, sticky="w", padx=(8, 0), pady=(4, 0))
        self.max_tokens_var = tk.IntVar(value=DEFAULT_MAX_TOKENS)
        ttk.Spinbox(test, from_=1, to=32768, width=6,
                    textvariable=self.max_tokens_var)\
            .grid(row=1, column=4, padx=4, pady=(4, 0))

        self.verbose_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(test, text="详细流量日志（打印每条请求/响应）",
                        variable=self.verbose_var)\
            .grid(row=1, column=5, columnspan=3, sticky="w", padx=(8, 0), pady=(4, 0))

        ttk.Label(test, text="读超时(秒):").grid(row=2, column=0, sticky="w", pady=(4, 0))
        self.timeout_var = tk.IntVar(value=60)
        ttk.Spinbox(test, from_=5, to=600, width=6, textvariable=self.timeout_var)\
            .grid(row=2, column=1, sticky="w", padx=4, pady=(4, 0))

        # 目标 RPM 模式参数（其他模式下禁用）
        ttk.Label(test, text="目标RPM:").grid(row=2, column=3, sticky="w", padx=(8, 0), pady=(4, 0))
        self.target_rpm_var = tk.IntVar(value=60)
        self.target_rpm_spin = ttk.Spinbox(test, from_=1, to=100000, width=6,
                                           textvariable=self.target_rpm_var)
        self.target_rpm_spin.grid(row=2, column=4, padx=4, pady=(4, 0))
        ttk.Label(test, text="阶梯步长RPM(0=不递增):")\
            .grid(row=2, column=5, sticky="w", padx=(8, 0), pady=(4, 0))
        self.ramp_step_var = tk.IntVar(value=0)
        self.ramp_step_spin = ttk.Spinbox(test, from_=0, to=100000, width=6,
                                          textvariable=self.ramp_step_var)
        self.ramp_step_spin.grid(row=2, column=6, sticky="w", padx=4, pady=(4, 0))
        ttk.Label(test, text="每阶(秒):").grid(row=2, column=7, sticky="w", padx=(8, 0), pady=(4, 0))
        self.step_sec_var = tk.IntVar(value=60)
        self.step_sec_spin = ttk.Spinbox(test, from_=5, to=3600, width=6,
                                         textvariable=self.step_sec_var)
        self.step_sec_spin.grid(row=2, column=8, sticky="w", padx=4, pady=(4, 0))
        self.rate_widgets = (self.target_rpm_spin, self.ramp_step_spin, self.step_sec_spin)

        ttk.Label(test, text="请求内容:").grid(row=3, column=0, sticky="w", pady=(4, 0))
        self.prompt_var = tk.StringVar(value=DEFAULT_PROMPT)
        ttk.Entry(test, textvariable=self.prompt_var)\
            .grid(row=3, column=1, columnspan=8, sticky="ew", padx=4, pady=(4, 0))

        btn_row = ttk.Frame(main)
        btn_row.pack(fill=tk.X, pady=6)
        self.start_btn = ttk.Button(btn_row, text="▶ 开始测试", command=self.on_start)
        self.start_btn.pack(side=tk.LEFT)
        self.stop_btn = ttk.Button(btn_row, text="■ 停止", command=self.on_stop,
                                   state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=6)
        self.export_btn = ttk.Button(btn_row, text="导出结果", command=self.on_export,
                                     state=tk.DISABLED)
        self.export_btn.pack(side=tk.LEFT)
        self.status_var = tk.StringVar(value="就绪")
        ttk.Label(btn_row, textvariable=self.status_var, foreground="#1565C0")\
            .pack(side=tk.LEFT, padx=12)

        # 4) 日志区
        log_frame = ttk.LabelFrame(main, text="日志", padding=4)
        log_frame.pack(fill=tk.BOTH, expand=True)
        self.log_text = tk.Text(log_frame, wrap=tk.WORD, font=MONO_FONT,
                                state=tk.DISABLED, background="#FAFAFA")
        scroll = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scroll.set)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        bold_font = (MONO_FONT[0], MONO_FONT[1], "bold")
        for _lvl, (_zh, tag, color) in LEVEL_STYLE.items():
            if tag == "step":
                self.log_text.tag_configure(tag, foreground=color, font=bold_font)
            else:
                self.log_text.tag_configure(tag, foreground=color)

        self._on_mode_change()
        self._load_presets()

    # ---------- 预设 Base URL / API Key ----------

    def _load_presets(self):
        path = preset_path()
        try:
            self.presets = load_presets(path)
        except Exception as e:
            self.presets = []
            self._append_log("ERROR", f"读取 {path} 失败: {e}")
            self._refresh_preset_combo()
            return
        self._refresh_preset_combo()
        self._append_log("INFO", f"从 {path} 加载了 {len(self.presets)} 个 Base URL 预设")

    def _refresh_preset_combo(self):
        self.url_combo["values"] = [p.label for p in self.presets]
        self._update_preset_buttons()

    def _current_url_key(self) -> tuple[str, str]:
        return self.url_var.get().strip(), self.key_var.get().strip()

    @staticmethod
    def _find_preset(presets: list[Preset], url: str, key: str) -> Preset | None:
        return next((p for p in presets if p.base_url == url and p.api_key == key), None)

    def _update_preset_buttons(self, *_):
        """当前 URL+Key 已在 CSV 中 -> 可删除；否则（手动填写）-> 可保存。"""
        url, key = self._current_url_key()
        exists = self._find_preset(self.presets, url, key) is not None
        self.save_preset_btn.config(state=tk.NORMAL if url and not exists else tk.DISABLED)
        self.del_preset_btn.config(state=tk.NORMAL if exists else tk.DISABLED)

    def on_save_preset(self):
        url, key = self._current_url_key()
        if not url:
            self._append_log("ERROR", "请先填写 Base URL")
            return
        if any(c in url + key for c in "#\r\n\""):
            self._append_log("ERROR", "Base URL / API Key 不能包含 # 、引号或换行，无法保存到 CSV")
            return
        path = preset_path()
        try:
            presets = load_presets(path)  # 以磁盘为准，避免覆盖外部修改
        except Exception as e:
            self._append_log("ERROR", f"读取 {path} 失败: {e}")
            return
        dup = self._find_preset(presets, url, key)
        if dup is not None:
            self.presets = presets
            self._refresh_preset_combo()
            self._append_log("WARN", f"CSV 中已存在相同条目 #{dup.index} {dup.name}，未重复保存")
            return
        default_name = urlparse(url if "://" in url else f"http://{url}").hostname or ""
        name = simpledialog.askstring("保存到 CSV", "请输入该条目的名称：",
                                      initialvalue=default_name, parent=self.root)
        if name is None:
            return
        name = re.sub(r"[#\r\n]", " ", name).strip().strip(",").strip()
        presets.append(Preset(index="", name=name, base_url=url, api_key=key))
        try:
            self.presets = save_presets(presets, path)
        except Exception as e:
            self._append_log("ERROR", f"写入 {path} 失败: {e}")
            return
        self._refresh_preset_combo()
        p = self.presets[-1]
        self._append_log("INFO", f"已保存到 CSV: #{p.index} {p.name}: {p.base_url}")

    def on_delete_preset(self):
        url, key = self._current_url_key()
        target = self._find_preset(self.presets, url, key)
        if target is None:
            self._append_log("ERROR", "当前 Base URL / API Key 不在 CSV 中")
            return
        if not messagebox.askyesno("从 CSV 删除", f"确定从 CSV 删除以下条目？\n\n{target.label}",
                                   parent=self.root):
            return
        path = preset_path()
        try:
            presets = load_presets(path)
        except Exception as e:
            self._append_log("ERROR", f"读取 {path} 失败: {e}")
            return
        match = next((p for p in presets if (p.name, p.base_url, p.api_key)
                      == (target.name, target.base_url, target.api_key)), None)
        if match is None:
            self.presets = presets
            self._refresh_preset_combo()
            self._append_log("WARN", "CSV 已被外部修改，未找到该条目，已重新加载")
            return
        presets.remove(match)
        try:
            self.presets = save_presets(presets, path)
        except Exception as e:
            self._append_log("ERROR", f"写入 {path} 失败: {e}")
            return
        self._refresh_preset_combo()
        self._append_log("INFO", f"已从 CSV 删除 #{target.index} {target.name}: {target.base_url}，"
                                 f"剩余 {len(self.presets)} 条（序号已重排）")

    def _on_preset_selected(self, _event=None):
        idx = self.url_combo.current()
        if not 0 <= idx < len(self.presets):
            return
        p = self.presets[idx]
        # 下拉显示的是「名称 | URL」，选中后只保留 URL
        self.url_var.set(p.base_url)
        self.key_var.set(p.api_key)
        self.all_models = []
        self._apply_model_filter()
        self.model_var.set("")
        self._append_log("INFO", f"已选择预设 #{p.index} {p.name}: {p.base_url}")

    def _on_mode_change(self, _event=None):
        mode = self.mode_var.get()
        rate_state = tk.NORMAL if mode == MODE_RATE else tk.DISABLED
        for w in self.rate_widgets:
            w.config(state=rate_state)
        self.concurrency_label.config(text="最大在途:" if mode == MODE_RATE else "并发数:")
        self.concurrency_spin.config(state=tk.DISABLED if mode == MODE_SINGLE else tk.NORMAL)
        if mode == MODE_SINGLE:
            self.duration_hint.config(text="请求次数")
        else:
            self.duration_hint.config(
                text="时长(秒)，阶梯递增时忽略" if mode == MODE_RATE else "压测时长(秒)")
        # 各模式分别记忆「并发数/最大在途」、时长/次数、max_tokens、请求内容：
        # 压测/目标 RPM 用短输出以压低单请求耗时；单次模式测 tok/s 需要长输出
        prev = getattr(self, "_prev_mode", None)
        if prev is not None and prev != mode:
            d_conc, d_dur, d_tok, _ = self._mode_defaults(prev)
            self._settings_by_mode[prev] = (
                self._safe_int(self.concurrency_var, d_conc),
                self._safe_int(self.duration_var, d_dur),
                self._safe_int(self.max_tokens_var, d_tok),
                self.prompt_var.get(),
            )
            concurrency, duration, max_tokens, prompt = self._settings_by_mode.get(
                mode, self._mode_defaults(mode))
            self.concurrency_var.set(concurrency)
            self.duration_var.set(duration)
            self.max_tokens_var.set(max_tokens)
            self.prompt_var.set(prompt)
        self._prev_mode = mode

    @staticmethod
    def _mode_defaults(mode: str) -> tuple[int, int, int, str]:
        """(并发数/最大在途, 时长秒/请求次数, max_tokens, 请求内容)"""
        if mode == MODE_SINGLE:
            return 1, DEFAULT_SINGLE_ITERATIONS, SINGLE_DEFAULT_MAX_TOKENS, SINGLE_DEFAULT_PROMPT
        concurrency = 50 if mode == MODE_RATE else 1
        return concurrency, DEFAULT_DURATION_SEC, DEFAULT_MAX_TOKENS, DEFAULT_PROMPT

    @staticmethod
    def _safe_int(var: tk.Variable, default: int) -> int:
        try:
            return int(var.get())
        except (tk.TclError, ValueError):
            return default

    @staticmethod
    def _read_int(var: tk.Variable, label: str, lo: int, hi: int) -> int:
        """读取并校验整数输入，非法时抛 InputError（不改变界面状态）。"""
        try:
            value = int(var.get())
        except (tk.TclError, ValueError):
            raise InputError(f"「{label}」必须是整数") from None
        if not lo <= value <= hi:
            raise InputError(f"「{label}」需在 {lo} ~ {hi} 之间，当前为 {value}")
        return value

    # ---------- 日志渲染（仅主线程调用） ----------

    def _append_log(self, level: str, msg: str):
        _zh, tag, _c = LEVEL_STYLE.get(level, ("信息", "info", "#333333"))
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, f"[{ts}] [{_zh}] {msg}\n", tag)
        self.log_text.see(tk.END)
        # 自限长，防止长时间压测内存膨胀
        line_count = int(self.log_text.index("end-1c").split(".")[0])
        if line_count > LOG_MAX_LINES:
            self.log_text.delete("1.0", f"{line_count - LOG_TRIM_TO}.0")
        self.log_text.configure(state=tk.DISABLED)

    # ---------- 队列轮询 ----------

    def _poll_queue(self):
        for _ in range(200):  # 每轮最多消费 200 条，避免卡住事件循环
            try:
                item = self.q.get_nowait()
            except queue.Empty:
                break
            kind = item[0]
            if kind == "log":
                _, level, text = item
                self._append_log(level, text)
            elif kind == "counter":
                d = item[1]
                self.status_var.set(
                    f"成功 {d.get('success', 0)} | 429 {d.get('c429', 0)} | "
                    f"错误 {d.get('errors', 0)} | 已运行 {d.get('elapsed', 0):.0f}s")
            elif kind == "models":
                self._fill_models(item[1])
            elif kind == "done":
                self._on_worker_done(item[1])
        self.root.after(50, self._poll_queue)

    def _fill_models(self, models: list):
        self.all_models = list(models)
        shown = self._apply_model_filter()
        if shown and not self.model_var.get():
            self.model_var.set(shown[0])
        self.list_btn.config(state=tk.NORMAL)
        self.busy = False

    def _apply_model_filter(self) -> list[str]:
        """按名称过滤下拉列表：所有关键词都包含即保留（不区分大小写）。"""
        words = self.filter_var.get().lower().split()
        shown = [m for m in self.all_models if all(w in m.lower() for w in words)]
        self.model_combo["values"] = shown
        if self.all_models:
            self.filter_hint.config(text=f"显示 {len(shown)} / {len(self.all_models)} 个模型")
        else:
            self.filter_hint.config(text="如 deepseek（不区分大小写，空格分隔多个关键词）")
        return shown

    # ---------- 动作 ----------

    def _make_factory(self):
        """provider_factory 闭包：每个工作线程各自新建 Provider（独立 Session）。"""
        kind = self.kind_var.get()
        url = self.url_var.get().strip()
        key = self.key_var.get().strip()
        def factory():
            return create_provider(kind, url, key)
        return factory

    def on_list_models(self):
        if self.busy:
            return
        url = self.url_var.get().strip()
        key = self.key_var.get().strip()
        if not url:
            self._append_log("ERROR", "请先填写 Base URL")
            return
        kind = self.kind_var.get()
        if kind == KIND_AUTO:
            kind = detect_provider_kind(url)
            self._append_log("INFO", f"自动识别 API 格式: {kind}")
        self.busy = True
        self.list_btn.config(state=tk.DISABLED)
        self._append_log("STEP", f"请求模型列表: {url} ({kind})")

        def task():
            try:
                provider = create_provider(kind, url, key)
                models = [m.id for m in provider.list_models()]
                self.q.put(("models", models))
                self.q.put(("log", "STEP", f"获取到 {len(models)} 个模型"))
            except ProviderError as e:
                self.q.put(("log", "ERROR", f"列出模型失败: {e}"))
                if kind == KIND_OPENAI and ("x-api-key" in str(e) or "anthropic" in str(e).lower()):
                    self.q.put(("log", "WARN", "响应提示这是 Anthropic 格式，请将 API 格式改为「Anthropic 原生」重试"))
                self.q.put(("models", []))
            except Exception as e:  # 兜底
                self.q.put(("log", "ERROR", f"列出模型失败: {e}"))
                self.q.put(("models", []))

        threading.Thread(target=task, daemon=True).start()

    def _build_test_config(self, model: str, prompt: str):
        """校验界面输入并生成配置；非法输入抛 InputError。"""
        mode = self.mode_var.get()
        common = dict(
            model=model, prompt=prompt,
            max_tokens=self._read_int(self.max_tokens_var, "max_tokens", 1, 1_000_000),
            verbose_traffic=self.verbose_var.get(),
            read_timeout=float(self._read_int(self.timeout_var, "读超时(秒)", 1, 3600)),
        )
        if mode == MODE_SINGLE:
            return SingleConfig(iterations=self._read_int(
                self.duration_var, "请求次数", 1, MAX_SINGLE_ITERATIONS), **common)
        duration = self._read_int(self.duration_var, "时长(秒)", 1, 24 * 3600)
        concurrency_label = "最大在途" if mode == MODE_RATE else "并发数"
        concurrency = self._read_int(self.concurrency_var, concurrency_label, 1, MAX_CONCURRENCY)
        if mode == MODE_RATE:
            return RateConfig(
                target_rpm=self._read_int(self.target_rpm_var, "目标RPM", 1, 100_000),
                duration_sec=duration,
                ramp_step_rpm=self._read_int(self.ramp_step_var, "阶梯步长RPM", 0, 100_000),
                step_sec=self._read_int(self.step_sec_var, "每阶(秒)", 1, 24 * 3600),
                max_concurrency=concurrency, **common)
        return StressConfig(duration_sec=duration, concurrency=concurrency, **common)

    def on_start(self):
        if self.busy:
            return
        model = self.model_var.get().strip()
        url = self.url_var.get().strip()
        if not url:
            self._append_log("ERROR", "请先填写 Base URL")
            return
        if not model:
            self._append_log("ERROR", "请先选择或输入模型名称")
            return
        prompt = self.prompt_var.get().strip() or self._mode_defaults(self.mode_var.get())[3]
        try:
            cfg = self._build_test_config(model, prompt)
        except InputError as e:
            self._append_log("ERROR", f"参数错误: {e}")
            return

        self.stop_event = threading.Event()
        self.busy = True
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.list_btn.config(state=tk.DISABLED)
        self.export_btn.config(state=tk.DISABLED)
        factory = self._make_factory()
        bus = LogBus(self.q)
        self._pending = (cfg, {"base_url": url, "api_format": self.kind_var.get(),
                               "mode": self.mode_var.get()})

        if isinstance(cfg, StressConfig):
            tester = StressTester(factory, cfg, self.stop_event, bus)
            self.status_var.set("压测运行中…")
        elif isinstance(cfg, RateConfig):
            tester = RateTester(factory, cfg, self.stop_event, bus)
            self.status_var.set("目标 RPM 测试运行中…")
        else:
            tester = SingleTester(factory, cfg, self.stop_event, bus)
            self.status_var.set("单次测试运行中…")

        self.worker_thread = threading.Thread(target=self._run_tester,
                                              args=(tester, bus), daemon=True)
        self.worker_thread.start()

    def _run_tester(self, tester, bus: LogBus):
        try:
            tester.run()
        except Exception as e:  # 测试引擎内部异常兜底
            bus.error(f"测试异常终止: {e}")
            bus.finished(None)

    def on_stop(self):
        if not self.busy:
            return
        self._append_log("WARN", "正在停止（在途请求最多再等几秒，超时则放弃）…")
        self.stop_event.set()

    def _on_worker_done(self, report):
        self.busy = False
        self.worker_thread = None
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.list_btn.config(state=tk.NORMAL)
        if report is not None and self._pending is not None:
            cfg, meta = self._pending
            self.last_result = (report, cfg, meta)
            self.export_btn.config(state=tk.NORMAL)
        if report is None:
            self.status_var.set("测试异常终止")
        elif getattr(report, "aborted_reason", None):
            self.status_var.set("已自动终止（配置错误？）")
        elif getattr(report, "stopped_by_user", False):
            self.status_var.set("已停止")
        else:
            self.status_var.set("测试完成")

    def on_export(self):
        if self.last_result is None:
            return
        report, cfg, meta = self.last_result
        default = f"rpm_{report.mode}_{datetime.now():%Y%m%d_%H%M%S}.json"
        path = filedialog.asksaveasfilename(
            parent=self.root, title="导出测试结果", initialfile=default,
            defaultextension=".json",
            filetypes=[("JSON（报告 + 明细）", "*.json"), ("CSV（每请求明细）", "*.csv")])
        if not path:
            return
        try:
            export_report(path, report, cfg, meta)
        except Exception as e:
            self._append_log("ERROR", f"导出失败: {e}")
            return
        self._append_log("INFO", f"已导出 {len(report.records)} 条明细到 {path}")

    def _on_close(self):
        """关窗：先通知工作线程停止，再销毁窗口。"""
        self.stop_event.set()
        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=3)
        self.root.destroy()


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()