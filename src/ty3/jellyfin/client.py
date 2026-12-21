"""Мінімальний клієнт Jellyfin REST API на stdlib (без нових залежностей).

Потрібні лише права ключа API (Dashboard → API Keys). Перевірено на формі API
Jellyfin 10.9+: `GET /Items` без userId доступний ключу адміністратора.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Iterator

__all__ = ["JellyfinClient", "JellyfinError", "ITEM_FIELDS"]

# Що потрібно сайдкару про елемент: де файл, які дорожки, і метадані для контексту
ITEM_FIELDS = "Path,MediaStreams,ProductionYear,Overview,People,Genres,ParentId"
# Для сканування всієї бібліотеки — без касту й синопсису: на тисячах елементів
# People роздуває відповідь у рази, а для рішення «перекладати чи ні» не потрібен.
SCAN_FIELDS = "Path,MediaStreams,ProductionYear"
_PAGE = 200


class JellyfinError(RuntimeError):
    pass


class JellyfinClient:
    def __init__(self, base_url: str, api_key: str, *, timeout_s: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._auth = (
            'MediaBrowser Client="ty3", Device="ty3-sidecar", '
            f'DeviceId="ty3-sidecar", Version="1", Token="{api_key}"'
        )

    # ---------- низький рівень ----------

    def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        body: Any = None,
    ) -> Any:
        url = self.base_url + path
        if params:
            query = {k: v for k, v in params.items() if v is not None}
            url += "?" + urllib.parse.urlencode(query)
        data = None
        headers = {"Authorization": self._auth, "Accept": "application/json"}
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            hint = " (перевір API-ключ)" if exc.code in (401, 403) else ""
            raise JellyfinError(f"{method} {path}: HTTP {exc.code}{hint}") from exc
        except urllib.error.URLError as exc:
            raise JellyfinError(f"{method} {path}: немає з'єднання з {self.base_url}: {exc.reason}") from exc
        if not raw:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    # ---------- API ----------

    def system_info(self) -> dict:
        return self.request("GET", "/System/Info") or {}

    def libraries(self) -> list[dict]:
        """[{Name, ItemId, CollectionType, Locations}, …]"""
        return self.request("GET", "/Library/VirtualFolders") or []

    def iter_items(self, parent_id: str) -> Iterator[dict]:
        """Усі фільми й серії бібліотеки, посторінково."""
        start = 0
        while True:
            page = self.request(
                "GET",
                "/Items",
                params={
                    "ParentId": parent_id,
                    "Recursive": "true",
                    "IncludeItemTypes": "Movie,Episode",
                    "IsMissing": "false",
                    "Fields": SCAN_FIELDS,
                    "StartIndex": start,
                    "Limit": _PAGE,
                },
            ) or {}
            items = page.get("Items") or []
            yield from items
            start += len(items)
            if not items or start >= int(page.get("TotalRecordCount") or 0):
                return

    def get_item(self, item_id: str) -> dict | None:
        page = self.request(
            "GET", "/Items", params={"Ids": item_id, "Fields": ITEM_FIELDS}
        ) or {}
        items = page.get("Items") or []
        return items[0] if items else None

    def ancestor_ids(self, item_id: str) -> set[str]:
        ancestors = self.request("GET", f"/Items/{item_id}/Ancestors") or []
        return {item.get("Id", "") for item in ancestors}

    def notify_created(self, jellyfin_path: str) -> None:
        """Каже Jellyfin, що на диску зʼявився файл (як роблять Sonarr/Radarr)."""
        self.request(
            "POST",
            "/Library/Media/Updated",
            body={"Updates": [{"Path": jellyfin_path, "UpdateType": "Created"}]},
        )

    def refresh_item(self, item_id: str, *, full: bool = False) -> None:
        """Перечитати елемент. `full` запускає ffprobe заново — надійно підхоплює
        нові зовнішні субтитри, але дорожче; метадані й зображення не замінює."""
        self.request(
            "POST",
            f"/Items/{item_id}/Refresh",
            params={
                "MetadataRefreshMode": "FullRefresh" if full else "Default",
                "ImageRefreshMode": "None",
                "ReplaceAllMetadata": "false",
                "ReplaceAllImages": "false",
            },
        )
