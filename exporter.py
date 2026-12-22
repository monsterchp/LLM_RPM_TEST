# -*- coding: utf-8 -*-
"""测试结果导出：JSON（配置 + 报告 + 每请求明细）/ CSV（每请求明细）。

导出内容不包含 API Key。
"""

import csv
import json
from dataclasses import asdict, fields
from datetime import datetime
from pathlib import Path

from rpm_tester import RequestRecord


def build_export(report, config, meta: dict | None = None) -> dict:
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "meta": dict(meta or {}),
        "config": asdict(config) if config is not None else None,
        "report": report.to_dict(),
        "records": [asdict(r) for r in report.records],
    }


def export_json(path, report, config, meta: dict | None = None) -> None:
    data = build_export(report, config, meta)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def export_csv(path, report) -> None:
    # utf-8-sig：Excel 直接打开不乱码
    names = [f.name for f in fields(RequestRecord)]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        for r in report.records:
            writer.writerow(asdict(r))


def export_report(path, report, config, meta: dict | None = None) -> None:
    """按扩展名选择格式（.csv 为明细表，其余为 JSON）。"""
    if str(path).lower().endswith(".csv"):
        export_csv(path, report)
    else:
        export_json(path, report, config, meta)
