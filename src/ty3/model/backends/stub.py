"""Офлайн-бекенд без моделі: детерміновані відповіді за схемою.

Не перекладає. Потрібен, щоб прогнати пайплайн наскрізь без ключа й без мережі:
у тестах, у CI, і в сайдкарі Jellyfin для перевірки встановлення
(`TY3_BACKEND=stub`) — файл `.uk.srt` з'явиться в бібліотеці, але з текстом-
заглушкою, а не перекладом.

Відповідь будується з самого промпта: індекси реплик пайплайн і так подає
моделі у фіксованому форматі (`#12 [dialogue] …`), тож заглушка повертає
запис на кожен із них — так само, як мусила б справжня модель.
"""

from __future__ import annotations

import re

from pydantic import BaseModel

from .base import Completion, Prompt, Tools, Usage

__all__ = ["StubBackend"]

# Робочі репліки в тілі запиту (контекстні мають позначку КОНТЕКСТ, а не [kind])
_WORK_CUE = re.compile(r"^#(\d+) \[", re.MULTILINE)
_REQUIRED = re.compile(r"Індекси, які мусять бути у відповіді: \[([\d,\s]*)\]")
_FILE_TITLE = re.compile(r"Назва з імені файлу[^:]*: (.+)")
_MAX_CHARS = re.compile(r"^#(\d+) .*?budget=(\d+)", re.MULTILINE)


class StubBackend:
    name = "stub"
    revision = "1"

    def __init__(self, model: str = "stub", **_ignored) -> None:
        self.model = model

    def complete(
        self,
        prompt: Prompt,
        *,
        effort: str = "high",
        max_tokens: int = 32000,
        tools: Tools = Tools.NONE,
    ) -> Completion:
        return Completion(
            text="(stub) Пошук не виконувався: офлайн-бекенд.",
            usage=Usage(cost_usd=0.0),
            backend=self.name,
            model=self.model,
        )

    def complete_structured(
        self,
        prompt: Prompt,
        schema: type[BaseModel],
        *,
        effort: str = "high",
        max_tokens: int = 32000,
    ) -> Completion:
        data = self._answer(prompt.user, schema.__name__)
        validated = schema.model_validate(data)
        return Completion(
            text="",
            data=validated.model_dump(),
            usage=Usage(cost_usd=0.0),
            backend=self.name,
            model=self.model,
        )

    def count_tokens(self, prompt: Prompt) -> int:
        return int(prompt.approx_chars() / 3.3)

    # ---------- внутрішнє ----------

    def _answer(self, user: str, schema_name: str) -> dict:
        if schema_name == "Dossier":
            match = _FILE_TITLE.search(user)
            return {"title_en": match.group(1).strip() if match else "Unknown"}
        if schema_name == "SpeakerMap":
            match = _REQUIRED.search(user)
            indices = [int(x) for x in re.findall(r"\d+", match.group(1))] if match else []
            return {
                "cues": [
                    {"cue": index, "speaker": "UNKNOWN", "confidence": 0.1}
                    for index in indices
                ]
            }
        if schema_name == "Bible":
            return {"register_overall": "нейтральний (stub)"}
        if schema_name in ("ChunkTranslation", "ChunkFit"):
            budgets = {int(i): int(b) for i, b in _MAX_CHARS.findall(user)}
            cues = []
            for index in (int(x) for x in _WORK_CUE.findall(user)):
                text = _placeholder(index, budgets.get(index))
                item = {"cue": index, "uk": text}
                if schema_name == "ChunkTranslation":
                    item["confidence"] = 0.0
                cues.append(item)
            return {"cues": cues}
        return {}


def _placeholder(index: int, budget: int | None) -> str:
    text = f"Репліка {index}."
    if budget is not None and len(text) > budget:
        text = text[: max(1, budget)]
    return text
