# -*- coding: utf-8 -*-
"""从程序目录下的 base_urls.csv 读取预设的 Base URL / API Key。

文件格式（每条 3 行，按序号递增追加即可）：
    #1,opencode
    #base_url="https://opencode.ai/zen/v1",
    #api_key="sk-xxxxxxxxx"
"""

import re
import sys
from dataclasses import dataclass
from pathlib import Path

PRESET_FILENAME = "base_urls.csv"

TEMPLATE = (
    "#1,opencode\n"
    '#base_url="https://opencode.ai/zen/v1",\n'
    '#api_key="sk-xxxxxxxxx"\n'
)

_HEADER_RE = re.compile(r"^(\d+)\s*[,.、]\s*(.*?)\s*,?$")
_FIELD_RE = re.compile(r"""^(base_url|api_key)\s*[=:]\s*["']?(.*?)["']?\s*[,;]?$""", re.IGNORECASE)

# 中文输入法下常见的全角标点 -> 半角
_FULLWIDTH = str.maketrans({
    "，": ",", "＝": "=", "：": ":", "；": ";", "＃": "#", "。": ".",
    "“": '"', "”": '"', "‘": "'", "’": "'", "\u3000": " ",
})


@dataclass
class Preset:
    index: str
    name: str
    base_url: str = ""
    api_key: str = ""

    @property
    def label(self) -> str:
        name = f" {self.name}" if self.name else ""
        return f"#{self.index}{name} | {self.base_url}"


def preset_path() -> Path:
    """打包成 exe 时用 exe 所在目录，否则用脚本所在目录。"""
    base = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).parent
    return base / PRESET_FILENAME


def parse_presets(text: str) -> list[Preset]:
    presets: list[Preset] = []
    current: Preset | None = None
    text = text.translate(_FULLWIDTH)
    # 以换行和 '#' 切分，兼容多条写在同一行的情况
    for frag in re.split(r"[\r\n#]+", text):
        frag = frag.strip()
        if not frag:
            continue
        m = _HEADER_RE.match(frag)
        if m:
            current = Preset(index=m.group(1), name=m.group(2).strip().strip('"\''))
            presets.append(current)
            continue
        m = _FIELD_RE.match(frag)
        if m and current is not None:
            setattr(current, m.group(1).lower(), m.group(2).strip())
    return [p for p in presets if p.base_url]


def load_presets(path: Path | None = None) -> list[Preset]:
    """读取预设；文件不存在时按模板创建。"""
    path = path or preset_path()
    if not path.exists():
        path.write_text(TEMPLATE, encoding="utf-8")
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "gbk"):
        try:
            return parse_presets(raw.decode(enc))
        except UnicodeDecodeError:
            continue
    return parse_presets(raw.decode("utf-8", errors="replace"))
