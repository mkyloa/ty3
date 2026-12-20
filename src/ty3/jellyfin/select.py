"""Чисте рішення «перекладати чи ні» за JSON елемента Jellyfin. Без мережі."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .config import SidecarConfig

__all__ = ["Source", "Decision", "decide", "map_path", "unmap_path", "target_path"]

_UK = {"uk", "ukr", "ukrainian"}
# Текстові кодеки, які можна перекласти без OCR
_TEXT_CODECS = {"subrip", "srt", "ass", "ssa", "webvtt", "vtt", "mov_text", "text"}


@dataclass(frozen=True)
class Source:
    kind: str  # "external" — окремий файл; "embedded" — дорожка в контейнері
    path: Path  # локальний шлях (після path_map)
    codec: str


@dataclass(frozen=True)
class Decision:
    translate: bool
    reason: str
    source: Source | None = None
    target: Path | None = None


def map_path(jellyfin_path: str, path_map: dict[str, str]) -> Path:
    """Шлях Jellyfin → локальний шлях сайдкара (найдовший префікс перемагає)."""
    for prefix in sorted(path_map, key=len, reverse=True):
        if _has_prefix(jellyfin_path, prefix):
            rest = jellyfin_path[len(prefix.rstrip("/")):].lstrip("/")
            return Path(path_map[prefix]) / rest
    return Path(jellyfin_path)


def unmap_path(local_path: Path, path_map: dict[str, str]) -> str:
    """Локальний шлях → шлях, як його бачить Jellyfin (для /Library/Media/Updated)."""
    text = str(local_path)
    for prefix, local in sorted(path_map.items(), key=lambda kv: len(kv[1]), reverse=True):
        if _has_prefix(text, local):
            rest = text[len(local.rstrip("/")):].lstrip("/")
            return str(PurePosixPath(prefix) / rest) if rest else prefix
    return text


def _has_prefix(path: str, prefix: str) -> bool:
    prefix = prefix.rstrip("/")
    return path == prefix or path.startswith(prefix + "/")


def target_path(media_path: Path, suffix: str) -> Path:
    """`/m/Movie (2024).mkv` → `/m/Movie (2024).uk.srt` — так Jellyfin бачить мову."""
    return media_path.parent / f"{media_path.stem}.{suffix}.srt"


def _lang(stream: dict) -> str:
    return str(stream.get("Language") or "").strip().casefold()


def _is_text(stream: dict) -> bool:
    if stream.get("IsTextSubtitleStream") is False:
        return False
    return str(stream.get("Codec") or "").casefold() in _TEXT_CODECS


def decide(item: dict, cfg: SidecarConfig) -> Decision:
    if item.get("Type") not in ("Movie", "Episode"):
        return Decision(False, f"тип {item.get('Type')!r} не перекладається")
    if not item.get("Path"):
        return Decision(False, "немає шляху до файлу")

    media = map_path(item["Path"], cfg.path_map)
    target = target_path(media, cfg.target_suffix)
    subs = [s for s in item.get("MediaStreams") or [] if s.get("Type") == "Subtitle"]

    # Forced-українська (лише написи) не замінює повного перекладу
    if any(_lang(s) in _UK and not s.get("IsForced") for s in subs):
        return Decision(False, "українські субтитри вже є")
    if target.exists():
        return Decision(False, f"файл уже існує: {target.name}")

    english = {lang.casefold() for lang in cfg.source_languages}
    candidates = [
        s for s in subs
        if _lang(s) in english and not s.get("IsForced") and _is_text(s)
    ]
    if not candidates:
        bitmap = [s for s in subs if _lang(s) in english and not _is_text(s)]
        why = (
            "англійські субтитри лише растрові (PGS/VobSub) — потрібен OCR"
            if bitmap
            else "немає англійських текстових субтитрів"
        )
        return Decision(False, why)

    def rank(stream: dict) -> tuple:
        return (
            not stream.get("IsExternal"),  # окремий файл — без витягання з контейнера
            str(stream.get("Codec") or "").casefold() not in ("subrip", "srt"),
            bool(stream.get("IsHearingImpaired")),  # SDH — з описами звуків
        )

    best = sorted(candidates, key=rank)[0]
    codec = str(best.get("Codec") or "").casefold()
    if best.get("IsExternal") and best.get("Path"):
        source = Source("external", map_path(best["Path"], cfg.path_map), codec)
    else:
        source = Source("embedded", media, codec)
    return Decision(True, "у черзі", source=source, target=target)
