"""Наскрізний прогін пайплайна на офлайн-бекенді `stub`.

Модель тут не перевіряється — перевіряється склеювання: кожен прохід отримує
те, що очікує, артефакти лягають на місце, тайминги не зрушують, кеш працює.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from ty3.cli import main
from ty3.config import Config
from ty3.model.backends import build_backend
from ty3.model.backends.base import Prompt
from ty3.model.schemas import ChunkTranslation, SpeakerMap
from ty3.pipeline import Pipeline
from ty3.srtio.parse import parse_file

FIXTURE = Path(__file__).parent / "fixtures" / "sample.en.srt"
TIMING = re.compile(r"^[0-9:,]+ --> .*$", re.MULTILINE)


def _run(tmp_path: Path):
    return Pipeline(Config(), backend_name="stub", out_root=tmp_path).run(FIXTURE)


def test_full_run_writes_every_artifact(tmp_path):
    result = _run(tmp_path)
    assert result.out_dir == tmp_path / "sample"
    for name in (
        "dossier.json", "speakers.json", "bible.json", "bible.md",
        "draft.srt", "final.uk.srt", "qa-report.md", "run.log",
    ):
        assert (result.out_dir / name).is_file(), name


def test_every_cue_translated_and_timings_identical(tmp_path):
    result = _run(tmp_path)
    source = FIXTURE.read_text(encoding="utf-8")
    final = result.final_srt.read_text(encoding="utf-8")
    assert TIMING.findall(final) == TIMING.findall(source)

    cues = parse_file(result.final_srt)
    assert len(cues) == len(parse_file(FIXTURE))
    assert all(cue.flat_text.strip() for cue in cues)
    assert not any(issue.code == "TIMING_CHANGED" for issue in result.issues)


def test_second_run_is_served_from_cache(tmp_path):
    _run(tmp_path)
    log = (tmp_path / "sample" / "run.log").read_text(encoding="utf-8").splitlines()
    first = [json.loads(line) for line in log]
    assert first and not any(entry["from_cache"] for entry in first)

    _run(tmp_path)
    log = (tmp_path / "sample" / "run.log").read_text(encoding="utf-8").splitlines()
    second = [json.loads(line) for line in log][len(first):]
    assert second and all(entry["from_cache"] for entry in second)


def test_cli_translate_with_stub(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    code = main(["translate", str(FIXTURE), "--backend", "stub", "--out", "out"])
    assert code == 0
    assert (tmp_path / "out" / "sample" / "final.uk.srt").is_file()


def test_stub_answers_every_requested_index():
    backend = build_backend("stub")
    speakers = backend.complete_structured(
        Prompt(system="", user="Індекси, які мусять бути у відповіді: [3, 4, 9]"),
        SpeakerMap,
    )
    assert [item["cue"] for item in speakers.data["cues"]] == [3, 4, 9]

    body = "#5 КОНТЕКСТ  EN: ignored\n\n#6 [dialogue] 1.0с budget=8\nEN: Hi"
    chunk = backend.complete_structured(Prompt(system="", user=body), ChunkTranslation)
    assert [item["cue"] for item in chunk.data["cues"]] == [6]
    assert len(chunk.data["cues"][0]["uk"]) <= 8
