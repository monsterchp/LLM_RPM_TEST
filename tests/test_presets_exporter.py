import csv
import json

from presets import Preset, format_presets, load_presets, parse_presets, save_presets
from exporter import export_report
from rpm_tester import RequestRecord, StressConfig, StressReport


def test_parse_presets_handles_fullwidth_and_skips_entries_without_url():
    text = ('#1，opencode\n#base_url＝“https://opencode.ai/zen/v1”，\n#api_key="sk-1"\n'
            '#2,empty\n#api_key="sk-2"\n')
    presets = parse_presets(text)
    assert [(p.index, p.name, p.base_url, p.api_key) for p in presets] == \
        [("1", "opencode", "https://opencode.ai/zen/v1", "sk-1")]


def test_save_presets_renumbers_and_round_trips(tmp_path):
    path = tmp_path / "base_urls.csv"
    items = [Preset("7", "a", "https://a.example/v1", "k1"),
             Preset("9", "b", "https://b.example", "")]
    saved = save_presets(items, path)
    assert [p.index for p in saved] == ["1", "2"]
    assert load_presets(path) == saved
    assert parse_presets(format_presets(saved)) == saved


def test_export_json_and_csv(tmp_path):
    rec = RequestRecord(seq=1, worker="w0", t_start_s=0.0, t_end_s=0.5, status=200,
                        outcome="ok", latency_ms=500.0, output_tokens=3)
    report = StressReport(total=1, success=1, records=[rec])
    cfg = StressConfig("m", "hello")

    jpath = tmp_path / "r.json"
    export_report(jpath, report, cfg, {"base_url": "https://x"})
    data = json.loads(jpath.read_text(encoding="utf-8"))
    assert data["config"]["model"] == "m"
    assert data["report"]["success"] == 1 and "records" not in data["report"]
    assert data["records"][0]["latency_ms"] == 500.0

    cpath = tmp_path / "r.csv"
    export_report(cpath, report, cfg)
    with open(cpath, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["outcome"] == "ok" and rows[0]["output_tokens"] == "3"
