"""Рішення «перекладати чи ні», шляхи, конфіг, черга — без мережі."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from fake_jellyfin import sub
from ty3.jellyfin.config import ConfigError, SidecarConfig, load_sidecar_config
from ty3.jellyfin.jobs import JobStore, start_of_today_utc
from ty3.jellyfin.select import decide, map_path, target_path, unmap_path
from ty3.jellyfin.service import item_id_from_webhook
from ty3.jellyfin.worker import build_context


def _cfg(tmp_path: Path, **changes) -> SidecarConfig:
    base = SidecarConfig(
        jellyfin_url="http://jf:8096", jellyfin_api_key="k",
        path_map={"/media": str(tmp_path)}, state_dir=tmp_path / "state",
    )
    return SidecarConfig(**{**base.__dict__, **changes})


def _movie(streams: list[dict], path: str = "/media/Movies/Film (2024)/Film (2024).mkv") -> dict:
    return {"Id": "abc", "Type": "Movie", "Name": "Film", "Path": path, "MediaStreams": streams}


# ---------- шляхи ----------


def test_map_path_longest_prefix_wins():
    path_map = {"/media": "/data", "/media/tv": "/tv"}
    assert map_path("/media/tv/Show/e1.mkv", path_map) == Path("/tv/Show/e1.mkv")
    assert map_path("/media/movies/a.mkv", path_map) == Path("/data/movies/a.mkv")
    assert map_path("/mediastuff/a.mkv", path_map) == Path("/mediastuff/a.mkv")


def test_unmap_path_round_trips():
    path_map = {"/media": "/data"}
    local = map_path("/media/Movies/a.uk.srt", path_map)
    assert unmap_path(local, path_map) == "/media/Movies/a.uk.srt"


def test_target_keeps_dots_in_title():
    assert target_path(Path("/m/Mr. Nobody (2009).mkv"), "uk") == Path("/m/Mr. Nobody (2009).uk.srt")


# ---------- decide ----------


def test_translates_when_only_english(tmp_path):
    decision = decide(_movie([sub("eng")]), _cfg(tmp_path))
    assert decision.translate
    assert decision.source.kind == "embedded"
    assert decision.target == tmp_path / "Movies/Film (2024)/Film (2024).uk.srt"


def test_skips_when_ukrainian_exists(tmp_path):
    decision = decide(_movie([sub("eng"), sub("ukr")]), _cfg(tmp_path))
    assert not decision.translate and "українські" in decision.reason


def test_forced_ukrainian_does_not_count(tmp_path):
    assert decide(_movie([sub("eng"), sub("ukr", forced=True)]), _cfg(tmp_path)).translate


def test_skips_when_target_file_already_on_disk(tmp_path):
    target = tmp_path / "Movies/Film (2024)/Film (2024).uk.srt"
    target.parent.mkdir(parents=True)
    target.write_text("1\n", encoding="utf-8")
    assert not decide(_movie([sub("eng")]), _cfg(tmp_path)).translate


def test_external_srt_preferred_over_embedded(tmp_path):
    external = "/media/Movies/Film (2024)/Film (2024).en.srt"
    decision = decide(_movie([sub("eng"), sub("eng", external_path=external)]), _cfg(tmp_path))
    assert decision.source.kind == "external"
    assert decision.source.path == tmp_path / "Movies/Film (2024)/Film (2024).en.srt"


def test_forced_english_alone_is_not_enough(tmp_path):
    decision = decide(_movie([sub("eng", forced=True)]), _cfg(tmp_path))
    assert not decision.translate


def test_bitmap_only_explains_ocr(tmp_path):
    decision = decide(_movie([sub("eng", codec="PGSSUB", text=False)]), _cfg(tmp_path))
    assert not decision.translate and "OCR" in decision.reason


def test_no_subtitles_at_all(tmp_path):
    assert not decide(_movie([]), _cfg(tmp_path)).translate


def test_non_video_items_ignored(tmp_path):
    item = _movie([sub("eng")]) | {"Type": "Audio"}
    assert not decide(item, _cfg(tmp_path)).translate


# ---------- конфіг ----------


def test_toml_then_env_override(tmp_path):
    config = tmp_path / "sidecar.toml"
    config.write_text(
        '[jellyfin]\nurl = "http://jf:8096/"\napi_key = "from-file"\nlibraries = ["Movies"]\n'
        '[jellyfin.path_map]\n"/media" = "/data"\n'
        '[translate]\nbackend = "gemini"\nmodel = "gemini-2.5-pro"\n'
        '[service]\ndaily_budget_usd = 5\nscan_interval_min = 0\n',
        encoding="utf-8",
    )
    cfg = load_sidecar_config(config, env={"TY3_JELLYFIN_API_KEY": "from-env", "TY3_LIBRARIES": "Movies, Shows"})
    assert cfg.jellyfin_url == "http://jf:8096"
    assert cfg.jellyfin_api_key == "from-env"
    assert cfg.libraries == ("Movies", "Shows")
    assert cfg.path_map == {"/media": "/data"}
    assert (cfg.backend, cfg.model, cfg.daily_budget_usd, cfg.scan_interval_min) == ("gemini", "gemini-2.5-pro", 5.0, 0)
    cfg.validate()


def test_validate_names_missing_settings():
    with pytest.raises(ConfigError, match="jellyfin.api_key"):
        load_sidecar_config(None, env={"TY3_JELLYFIN_URL": "http://jf"}).validate()


def test_validate_rejects_unknown_backend():
    env = {"TY3_JELLYFIN_URL": "http://jf", "TY3_JELLYFIN_API_KEY": "k", "TY3_BACKEND": "gpt"}
    with pytest.raises(ConfigError, match="бекенд"):
        load_sidecar_config(None, env=env).validate()


# ---------- черга ----------


def test_queue_dedupes_and_orders(tmp_path):
    store = JobStore(tmp_path / "jobs.sqlite3")
    assert store.enqueue("a", "A")
    assert store.enqueue("b", "B")
    assert not store.enqueue("a", "A again")
    assert store.claim_next().item_id == "a"
    assert store.claim_next().item_id == "b"
    assert store.claim_next() is None


def test_failures_retry_then_stop(tmp_path):
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.enqueue("a", "A")
    store.claim_next()
    assert store.fail("a", "boom", cost_usd=0.5, max_attempts=2) == "pending"
    store.claim_next()
    assert store.fail("a", "boom", cost_usd=0.25, max_attempts=2) == "failed"
    job = store.get("a")
    assert job.cost_usd == pytest.approx(0.75) and job.last_error == "boom"
    assert store.retry("a") and store.get("a").status == "pending"


def test_running_jobs_requeued_after_restart(tmp_path):
    path = tmp_path / "jobs.sqlite3"
    store = JobStore(path)
    store.enqueue("a", "A")
    store.claim_next()
    assert JobStore(path).get("a").status == "pending"


def test_skipped_items_can_be_requeued_by_scan(tmp_path):
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.enqueue("a", "A")
    store.claim_next()
    store.skip("a", "not now")
    assert store.enqueue("a", "A")


def test_spend_ledger_counts_today_only(tmp_path):
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.enqueue("a", "A")
    store.claim_next()
    store.finish("a", cost_usd=1.5, output_path="/x")
    assert store.spent_since(start_of_today_utc()) == pytest.approx(1.5)
    assert store.spent_since(time.time() + 10) == 0


# ---------- вебхук і контекст ----------


@pytest.mark.parametrize(
    "payload,expected",
    [
        ({"ItemId": "a1b2"}, "a1b2"),
        ({"itemId": "a1-b2"}, "a1b2"),
        ({"Item": {"Id": "zz"}}, "zz"),
        ({"NotificationType": "ItemAdded"}, None),
        ([], None),
    ],
)
def test_item_id_from_webhook(payload, expected):
    assert item_id_from_webhook(payload) == expected


def test_context_from_episode_metadata():
    item = {
        "Type": "Episode", "SeriesName": "Night Shift", "Name": "Rain",
        "ParentIndexNumber": 1, "IndexNumber": 3, "Overview": "Elena is late.",
        "People": [
            {"Name": "Ann Actor", "Role": "Elena", "Type": "Actor"},
            {"Name": "Dir Ector", "Type": "Director"},
        ],
    }
    text = build_context(item)
    assert "S01E03" in text and "Night Shift" in text
    assert "Ann Actor → Elena" in text
    assert "Dir Ector" not in text
