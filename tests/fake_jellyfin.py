"""Фальшивий сервер Jellyfin для тестів сайдкара — лише потрібні ендпойнти.

Поводиться як справжній у важливому: refresh елемента перечитує теку і додає
зовнішню українську дорожку, якщо поряд із відео зʼявився `<назва>.uk.srt`.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

API_KEY = "test-key"


def sub(language: str, *, external_path: str | None = None, codec: str = "subrip",
        forced: bool = False, text: bool = True) -> dict:
    stream = {
        "Type": "Subtitle",
        "Language": language,
        "Codec": codec,
        "IsForced": forced,
        "IsExternal": external_path is not None,
        "IsTextSubtitleStream": text,
    }
    if external_path:
        stream["Path"] = external_path
    return stream


class FakeJellyfin:
    def __init__(self, media_root: Path, jellyfin_root: str = "/media") -> None:
        self.media_root = media_root  # що бачить сайдкар
        self.jellyfin_root = jellyfin_root  # що бачить «Jellyfin»
        self.libraries: list[dict] = []
        self.items: dict[str, dict] = {}
        self.parents: dict[str, str] = {}
        self.calls: list[tuple[str, str]] = []
        self.refresh_picks_up_on: str = "Default"  # або "FullRefresh"
        self.auth_headers: list[str] = []
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    # ---------- наповнення ----------

    def add_library(self, name: str, lib_id: str, collection: str = "movies") -> None:
        self.libraries.append({
            "Name": name, "ItemId": lib_id, "CollectionType": collection,
            "Locations": [f"{self.jellyfin_root}/{name}"],
        })

    def add_item(self, lib_id: str, item: dict) -> dict:
        self.items[item["Id"]] = item
        self.parents[item["Id"]] = lib_id
        return item

    def jf_path(self, relative: str) -> str:
        return f"{self.jellyfin_root}/{relative}"

    def local(self, jellyfin_path: str) -> Path:
        return self.media_root / jellyfin_path[len(self.jellyfin_root):].lstrip("/")

    def _rescan(self, item: dict) -> None:
        media = self.local(item["Path"])
        uk = media.parent / f"{media.stem}.uk.srt"
        streams = item.setdefault("MediaStreams", [])
        if uk.exists() and not any(s.get("Language") == "ukr" for s in streams):
            jf = item["Path"].rsplit("/", 1)[0] + "/" + uk.name
            streams.append(sub("ukr", external_path=jf))

    # ---------- HTTP ----------

    def _handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def _json(self, payload, code=200):
                body = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _empty(self, code=204):
                self.send_response(code)
                self.end_headers()

            def _authorized(self) -> bool:
                header = self.headers.get("Authorization", "")
                fake.auth_headers.append(header)
                return f'Token="{API_KEY}"' in header

            def do_GET(self):
                url = urlparse(self.path)
                fake.calls.append(("GET", url.path))
                if not self._authorized():
                    return self._empty(401)
                query = {k: v[0] for k, v in parse_qs(url.query).items()}
                if url.path == "/System/Info":
                    return self._json({"ServerName": "fake", "Version": "10.11.0"})
                if url.path == "/Library/VirtualFolders":
                    return self._json(fake.libraries)
                if url.path == "/Items" and "Ids" in query:
                    items = [fake.items[i] for i in query["Ids"].split(",") if i in fake.items]
                    return self._json({"Items": items, "TotalRecordCount": len(items)})
                if url.path == "/Items":
                    matching = [i for k, i in fake.items.items() if fake.parents[k] == query.get("ParentId")]
                    start, limit = int(query.get("StartIndex", 0)), int(query.get("Limit", 100))
                    return self._json({"Items": matching[start:start + limit],
                                       "TotalRecordCount": len(matching)})
                if url.path.endswith("/Ancestors"):
                    item_id = url.path.split("/")[2]
                    return self._json([{"Id": fake.parents.get(item_id, "")}, {"Id": "root"}])
                self._empty(404)

            def do_POST(self):
                url = urlparse(self.path)
                query = {k: v[0] for k, v in parse_qs(url.query).items()}
                fake.calls.append(("POST", url.path + (f"?{query.get('MetadataRefreshMode')}" if query else "")))
                if not self._authorized():
                    return self._empty(401)
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                if url.path == "/Library/Media/Updated":
                    return self._empty()
                if url.path.endswith("/Refresh"):
                    item = fake.items.get(url.path.split("/")[2])
                    if item and query.get("MetadataRefreshMode") in (fake.refresh_picks_up_on, "FullRefresh"):
                        fake._rescan(item)
                    return self._empty()
                self._empty(404)

        return Handler
