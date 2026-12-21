"""Сайдкар наскрізно: фальшивий Jellyfin + справжні файли + бекенд stub."""

from __future__ import annotations

import json
import shutil
import threading
import urllib.request
from pathlib import Path

import pytest

from fake_jellyfin import API_KEY, FakeJellyfin, sub
from ty3.jellyfin.config import SidecarConfig
from ty3.jellyfin.service import Service, _handler
from ty3.jellyfin.worker import Worker

FIXTURE = Path(__file__).parent / "fixtures" / "sample.en.srt"


@pytest.fixture
def env(tmp_path):
    media = tmp_path / "media"
    fake = FakeJellyfin(media)
    fake.add_library("Movies", "lib-movies")
    fake.add_library("Music", "lib-music", collection="music")
    fake.add_library("Shows", "lib-shows", collection="tvshows")
    yield fake, media, tmp_path
    fake.close()


def _service(fake: FakeJellyfin, media: Path, tmp_path: Path, **changes) -> Service:
    settings = dict(
        jellyfin_url=fake.url, jellyfin_api_key=API_KEY, backend="stub",
        path_map={"/media": str(media)}, state_dir=tmp_path / "state",
    )
    cfg = SidecarConfig(**{**settings, **changes})
    service = Service(cfg)
    service.worker = Worker(cfg, service.client, verify_timeout_s=0.2, poll_s=0.05)
    return service


def _add_movie(fake: FakeJellyfin, media: Path, item_id: str, name: str, *,
               external_en: bool = True, extra_streams: list[dict] | None = None) -> Path:
    folder = media / "Movies" / name
    folder.mkdir(parents=True)
    video = folder / f"{name}.mkv"
    video.write_bytes(b"not really a video")
    streams = list(extra_streams or [])
    if external_en:
        shutil.copyfile(FIXTURE, folder / f"{name}.en.srt")
        streams.append(sub("eng", external_path=fake.jf_path(f"Movies/{name}/{name}.en.srt")))
    fake.add_item("lib-movies", {
        "Id": item_id, "Type": "Movie", "Name": name, "ProductionYear": 2024,
        "Path": fake.jf_path(f"Movies/{name}/{name}.mkv"), "MediaStreams": streams,
        "People": [{"Name": "Ann", "Role": "Elena", "Type": "Actor"}],
    })
    return folder


def test_scan_queues_only_items_that_need_translation(env):
    fake, media, tmp = env
    _add_movie(fake, media, "m1", "Night Shift")
    _add_movie(fake, media, "m2", "Has Ukrainian", extra_streams=[sub("ukr")])
    _add_movie(fake, media, "m3", "Bitmap Only", external_en=False,
               extra_streams=[sub("eng", codec="PGSSUB", text=False)])

    service = _service(fake, media, tmp)
    report = service.scan()
    assert report.seen == 3 and report.queued == 1
    assert [job.item_id for job in service.store.list("pending")] == ["m1"]
    assert all(f'Token="{API_KEY}"' in header for header in fake.auth_headers)
    # Повторне сканування не дублює
    assert service.scan().queued == 0


def test_job_writes_uk_srt_and_refreshes_jellyfin(env):
    fake, media, tmp = env
    folder = _add_movie(fake, media, "m1", "Night Shift")
    service = _service(fake, media, tmp)
    service.scan()

    assert service.run_one()
    job = service.store.get("m1")
    assert job.status == "done", job.last_error
    output = folder / "Night Shift.uk.srt"
    assert job.output_path == str(output) and output.is_file()
    # Тайминги — точно як у джерелі
    source_times = [l for l in FIXTURE.read_text(encoding="utf-8").splitlines() if "-->" in l]
    output_times = [l for l in output.read_text(encoding="utf-8").splitlines() if "-->" in l]
    assert source_times == output_times
    # Jellyfin повідомлено про файл і елемент перечитано
    assert ("POST", "/Library/Media/Updated") in fake.calls
    assert ("POST", "/Items/m1/Refresh?Default") in fake.calls
    assert "Jellyfin ще не показує" not in (job.note or "")
    # Контекст із метаданих Jellyfin дійшов до пайплайна
    context = tmp / "state" / "work" / "m1" / "jellyfin-context.md"
    assert "Ann → Elena" in context.read_text(encoding="utf-8")
    # Наступне сканування бачить UK-дорожку й нічого не додає
    assert service.scan().queued == 0


def test_full_refresh_used_when_default_does_not_pick_up_file(env):
    fake, media, tmp = env
    _add_movie(fake, media, "m1", "Night Shift")
    fake.refresh_picks_up_on = "FullRefresh"
    service = _service(fake, media, tmp)
    service.scan()
    service.run_one()
    assert ("POST", "/Items/m1/Refresh?FullRefresh") in fake.calls
    assert service.store.get("m1").status == "done"


def test_item_gaining_ukrainian_before_run_is_skipped(env):
    fake, media, tmp = env
    _add_movie(fake, media, "m1", "Night Shift")
    service = _service(fake, media, tmp)
    service.scan()
    fake.items["m1"]["MediaStreams"].append(sub("ukr"))
    service.run_one()
    job = service.store.get("m1")
    assert job.status == "skipped" and "українські" in job.note
    assert not (media / "Movies/Night Shift/Night Shift.uk.srt").exists()


def test_library_filter_by_name(env):
    fake, media, tmp = env
    _add_movie(fake, media, "m1", "Night Shift")
    service = _service(fake, media, tmp, libraries=("Shows",))
    assert service.scan().seen == 0
    assert service.consider("m1") == "не в обраних бібліотеках"


def test_webhook_path_enqueues(env):
    fake, media, tmp = env
    _add_movie(fake, media, "m1", "Night Shift")
    service = _service(fake, media, tmp)
    assert service.consider("m1") == "у черзі"
    assert service.consider("m1") == "уже в черзі/оброблено"


def test_missing_media_mount_fails_with_hint(env):
    fake, media, tmp = env
    folder = _add_movie(fake, media, "m1", "Night Shift")
    service = _service(fake, media, tmp, max_attempts=1)
    service.scan()
    shutil.rmtree(folder.parent)  # «медіа не змонтовано»
    folder.mkdir(parents=True)
    (folder / "Night Shift.mkv").write_bytes(b"")
    service.run_one()
    job = service.store.get("m1")
    assert job.status == "failed" and "path_map" in job.last_error


def test_missing_api_key_pauses_instead_of_burning_queue(env, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    fake, media, tmp = env
    _add_movie(fake, media, "m1", "One")
    _add_movie(fake, media, "m2", "Two")
    service = _service(fake, media, tmp, backend="anthropic")
    service.scan()
    assert service.run_one()
    assert service.status()["paused"]
    assert "ANTHROPIC_API_KEY" in service.status()["pause_reason"]
    assert not service.run_one()  # пауза — друге завдання не чіпаємо
    assert {job.status for job in service.store.list()} == {"pending"}


def test_daily_budget_stops_new_jobs(env):
    fake, media, tmp = env
    _add_movie(fake, media, "m1", "One")
    service = _service(fake, media, tmp, daily_budget_usd=1.0)
    service.store._spend("earlier", 1.0)
    service.scan()
    assert not service.run_one()
    assert "бюджет" in service.status()["pause_reason"]


def test_series_dossier_reused_across_episodes(env):
    fake, media, tmp = env
    for number in (1, 2):
        folder = media / "Shows" / "Night Shift" / "Season 01"
        folder.mkdir(parents=True, exist_ok=True)
        name = f"Night Shift S01E0{number}"
        (folder / f"{name}.mkv").write_bytes(b"")
        shutil.copyfile(FIXTURE, folder / f"{name}.en.srt")
        fake.add_item("lib-shows", {
            "Id": f"e{number}", "Type": "Episode", "Name": f"Ep {number}",
            "SeriesName": "Night Shift", "SeriesId": "s1",
            "ParentIndexNumber": 1, "IndexNumber": number,
            "Path": fake.jf_path(f"Shows/Night Shift/Season 01/{name}.mkv"),
            "MediaStreams": [sub("eng", external_path=fake.jf_path(f"Shows/Night Shift/Season 01/{name}.en.srt"))],
        })
    service = _service(fake, media, tmp)
    assert service.scan().queued == 2
    service.run_one()
    service.run_one()
    assert {job.status for job in service.store.list()} == {"done"}

    def passes(item_id: str) -> list[str]:
        (log,) = (tmp / "state" / "work" / item_id).glob("*/run.log")
        return [json.loads(line)["pass"] for line in log.read_text(encoding="utf-8").splitlines()]

    assert "research-search" in passes("e1")
    assert "research-search" not in passes("e2")  # досьє взяте з першої серії
    assert (tmp / "state" / "series" / "s1" / "dossier.json").is_file()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="потрібен ffmpeg")
def test_external_ass_is_converted(env):
    fake, media, tmp = env
    folder = media / "Movies" / "Styled"
    folder.mkdir(parents=True)
    (folder / "Styled.mkv").write_bytes(b"")
    (folder / "Styled.en.ass").write_text(
        "[Script Info]\nScriptType: v4.00+\n\n[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Default,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,2,2,10,10,10,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,You're late again.\n"
        "Dialogue: 0,0:00:04.00,0:00:06.00,Default,,0,0,0,,I know.\n",
        encoding="utf-8",
    )
    fake.add_item("lib-movies", {
        "Id": "a1", "Type": "Movie", "Name": "Styled",
        "Path": fake.jf_path("Movies/Styled/Styled.mkv"),
        "MediaStreams": [sub("eng", codec="ass", external_path=fake.jf_path("Movies/Styled/Styled.en.ass"))],
    })
    service = _service(fake, media, tmp)
    service.scan()
    service.run_one()
    assert service.store.get("a1").status == "done", service.store.get("a1").last_error
    assert "00:00:01,000 --> 00:00:03,000" in (folder / "Styled.uk.srt").read_text(encoding="utf-8")


def test_http_endpoints(env):
    fake, media, tmp = env
    _add_movie(fake, media, "m1", "Night Shift")
    service = _service(fake, media, tmp, webhook_token="s3cret")
    service.webhook_delay_s = 0
    from http.server import ThreadingHTTPServer

    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(service))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def post(path: str, body: dict) -> int:
        request = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST",
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request) as response:
                return response.status
        except urllib.error.HTTPError as exc:
            return exc.code

    try:
        assert post("/webhook", {"ItemId": "m1"}) == 401
        assert post("/webhook?token=s3cret", {"NotificationType": "ItemAdded"}) == 400
        assert post("/webhook?token=s3cret", {"ItemId": "m1"}) == 202
        for _ in range(100):
            if service.store.get("m1"):
                break
            threading.Event().wait(0.02)
        assert service.store.get("m1").status == "pending"
        with urllib.request.urlopen(base + "/") as response:
            status = json.loads(response.read())
        assert status["counts"] == {"pending": 1} and status["backend"] == "stub"
    finally:
        server.shutdown()
        server.server_close()
