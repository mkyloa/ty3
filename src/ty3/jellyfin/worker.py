"""Одне завдання: елемент Jellyfin → `.uk.srt` поряд із відео → refresh.

Рішення перевіряється ще раз безпосередньо перед запуском: між постановкою в
чергу й обробкою могли зʼявитися українські субтитри (руками, з OpenSubtitles),
і платити за переклад тоді не треба.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from ..config import Config, load_config
from ..model.backends.base import PermanentBackendError
from ..pipeline import Pipeline
from .client import JellyfinClient
from .config import SidecarConfig
from .select import Decision, Source, decide, unmap_path

__all__ = ["Worker", "JobOutcome", "build_context", "SkipJob", "PauseWorker", "FailedRun"]

log = logging.getLogger("ty3.jellyfin")

_UK = {"uk", "ukr"}


class SkipJob(Exception):
    """Перекладати не треба (рішення змінилося). Не помилка."""


class PauseWorker(Exception):
    """Бекенд непридатний взагалі (ключ, ліміт) — інші завдання впадуть так само."""


@dataclass(frozen=True)
class JobOutcome:
    output: Path
    cost_usd: float
    note: str


def build_context(item: dict) -> str:
    """Метадані Jellyfin як контекст для research: синопсис і каст із ролями.

    Каст «актор — персонаж» — саме те, що найважче знайти пошуком і що дає
    стать персонажів; у Jellyfin воно вже є з TMDB.
    """
    lines = ["# Метадані з Jellyfin (TMDB/TVDB)", ""]
    if item.get("Type") == "Episode":
        season = item.get("ParentIndexNumber")
        episode = item.get("IndexNumber")
        code = (
            f"S{int(season):02d}E{int(episode):02d}"
            if season is not None and episode is not None
            else ""
        )
        lines.append(f"Серіал: {item.get('SeriesName') or '?'}")
        lines.append(f"Серія: {code} «{item.get('Name') or ''}»".strip())
    else:
        lines.append(f"Фільм: {item.get('Name') or '?'}")
    if item.get("ProductionYear"):
        lines.append(f"Рік: {item['ProductionYear']}")
    if item.get("Genres"):
        lines.append("Жанри: " + ", ".join(item["Genres"]))
    if item.get("Overview"):
        lines += ["", "## Синопсис", str(item["Overview"]).strip()]
    cast = [
        person for person in item.get("People") or []
        if person.get("Type") in ("Actor", "GuestStar") and person.get("Name")
    ]
    if cast:
        lines += ["", "## Каст (актор → персонаж)"]
        for person in cast[:40]:
            role = person.get("Role") or "?"
            lines.append(f"- {person['Name']} → {role}")
    return "\n".join(lines) + "\n"


def _has_uk(item: dict | None) -> bool:
    for stream in (item or {}).get("MediaStreams") or []:
        if stream.get("Type") == "Subtitle" and str(stream.get("Language") or "").casefold() in _UK:
            return True
    return False


class Worker:
    def __init__(
        self,
        cfg: SidecarConfig,
        client: JellyfinClient,
        *,
        verify_timeout_s: float = 90.0,
        poll_s: float = 5.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cfg = cfg
        self.client = client
        self.verify_timeout_s = verify_timeout_s
        self.poll_s = poll_s
        self.sleep = sleep
        self.work_root = cfg.state_dir / "work"
        self.series_root = cfg.state_dir / "series"
        self._ty3_cfg = self._load_ty3_config()

    def _load_ty3_config(self) -> Config:
        base = load_config(self.cfg.ty3_config) if self.cfg.ty3_config else Config()
        if self.cfg.effort:
            base = replace(base, model=replace(base.model, effort=self.cfg.effort))
        return base

    # ---------- головне ----------

    def process(self, item_id: str) -> JobOutcome:
        item = self.client.get_item(item_id)
        if item is None:
            raise SkipJob("елемент зник із Jellyfin")
        decision = decide(item, self.cfg)
        if not decision.translate:
            raise SkipJob(decision.reason)

        work = self.work_root / item_id
        work.mkdir(parents=True, exist_ok=True)
        source = self._prepare_source(decision.source, work)
        context = work / "jellyfin-context.md"
        context.write_text(build_context(item), encoding="utf-8")

        dossier = self._series_dossier(item)
        log_path_before = self._log_lines(work)
        try:
            result = Pipeline(
                self._ty3_cfg,
                backend_name=self.cfg.backend,
                model=self.cfg.model,
                out_root=work,
                report_progress=lambda message: log.info("[%s] %s", item_id, message),
            ).run(
                source,
                title=self._title(item),
                year=item.get("ProductionYear") if item.get("Type") == "Movie" else None,
                extra_context_path=context,
                dossier_path=dossier,
                sub_language=self.cfg.source_languages[0],
            )
        except PermanentBackendError as exc:
            raise PauseWorker(str(exc)) from exc
        except Exception as exc:
            # Частину викликів уже оплачено — вартість має потрапити в облік
            raise FailedRun(exc, self._spent_since(work, log_path_before)) from exc

        cost = float((result.stats or {}).get("cost_usd") or 0.0)
        output = self._install(result.final_srt, decision)
        self._remember_series_dossier(item, result.out_dir / "dossier.json")
        verified = self._notify_and_verify(item_id, output)

        note_parts = []
        if result.error_count:
            note_parts.append(f"помилок лінтера: {result.error_count} (див. qa-report.md)")
        if not verified:
            note_parts.append("Jellyfin ще не показує UK-дорожку — перевір шлях/path_map або оновлення бібліотеки")
        if self.cfg.backend == "stub":
            note_parts.append("бекенд stub: файл містить заглушки, не переклад")
        return JobOutcome(output=output, cost_usd=cost, note="; ".join(note_parts))

    # ---------- кроки ----------

    @staticmethod
    def _title(item: dict) -> str | None:
        if item.get("Type") == "Episode":
            return item.get("SeriesName") or item.get("Name")
        return item.get("Name")

    def _prepare_source(self, source: Source | None, work: Path) -> Path:
        assert source is not None
        if not source.path.exists():
            raise FileNotFoundError(
                f"немає доступу до {source.path} — змонтуй медіа в сайдкар або налаштуй jellyfin.path_map"
            )
        if source.kind == "embedded" or source.codec in ("subrip", "srt"):
            return source.path  # .srt як є; контейнер ty3 розпакує сам через ffmpeg
        # Зовнішній ASS/SSA/VTT → SRT. Стилізація спрощується, для перекладу це ок.
        converted = work / "source.en.srt"
        if not converted.exists():
            ffmpeg = shutil.which("ffmpeg")
            if not ffmpeg:
                raise RuntimeError("для зовнішніх ASS/VTT субтитрів потрібен ffmpeg")
            subprocess.run(
                [ffmpeg, "-nostdin", "-y", "-loglevel", "error", "-i", str(source.path), str(converted)],
                check=True,
                timeout=300,
            )
        return converted

    def _series_dossier(self, item: dict) -> Path | None:
        if not (self.cfg.reuse_series_dossier and item.get("Type") == "Episode" and item.get("SeriesId")):
            return None
        path = self.series_root / item["SeriesId"] / "dossier.json"
        return path if path.exists() else None

    def _remember_series_dossier(self, item: dict, dossier: Path) -> None:
        if not (self.cfg.reuse_series_dossier and item.get("Type") == "Episode" and item.get("SeriesId")):
            return
        target = self.series_root / item["SeriesId"] / "dossier.json"
        if dossier.exists() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dossier, target)

    @staticmethod
    def _install(final_srt: Path, decision: Decision) -> Path:
        target = decision.target
        assert target is not None
        if target.exists():
            raise SkipJob(f"файл зʼявився під час перекладу: {target.name} — не перезаписую")
        temporary = target.with_name(f".{target.name}.ty3-tmp")
        shutil.copyfile(final_srt, temporary)
        os.replace(temporary, target)  # атомарно: Jellyfin не побачить напівзаписаний файл
        return target

    def _notify_and_verify(self, item_id: str, output: Path) -> bool:
        """Підштовхує Jellyfin і чекає, поки UK-дорожка зʼявиться в елементі.

        Звичайний refresh не завжди перечитує зовнішні субтитри, тому якщо за
        відведений час дорожки немає — повний refresh (ffprobe) ще раз.
        """
        try:
            self.client.notify_created(unmap_path(output, self.cfg.path_map))
        except Exception as exc:  # не критично: refresh нижче робить те саме
            log.warning("[%s] /Library/Media/Updated: %s", item_id, exc)
        for full in (False, True):
            self.client.refresh_item(item_id, full=full)
            deadline = time.monotonic() + self.verify_timeout_s
            while True:
                if _has_uk(self.client.get_item(item_id)):
                    return True
                if time.monotonic() >= deadline:
                    break
                self.sleep(self.poll_s)
        return False

    # ---------- облік витрат при падінні ----------

    @staticmethod
    def _log_lines(work: Path) -> dict[Path, int]:
        return {path: len(path.read_text(encoding="utf-8").splitlines()) for path in work.glob("*/run.log")}

    @staticmethod
    def _spent_since(work: Path, before: dict[Path, int]) -> float:
        total = 0.0
        for path in work.glob("*/run.log"):
            for line in path.read_text(encoding="utf-8").splitlines()[before.get(path, 0):]:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not record.get("from_cache"):
                    total += float((record.get("usage") or {}).get("cost_usd") or 0.0)
        return total


class FailedRun(Exception):
    """Прогін ty3 упав; несе вартість уже оплачених викликів."""

    def __init__(self, error: BaseException, spent_usd: float) -> None:
        super().__init__(f"{type(error).__name__}: {error}")
        self.spent_usd = spent_usd
