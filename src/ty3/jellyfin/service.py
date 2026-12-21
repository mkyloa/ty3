"""Сервіс: вебхук + періодичне сканування → черга → один воркер.

Воркер один свідомо: прогін фільму — десятки викликів моделі, паралель лише
множить витрати й упирається в ліміти провайдера. Черга переживає перезапуск.

HTTP (без автентифікації, окрім необовʼязкового ?token= — не виставляй назовні):
  GET  /                    стан: лічильники, витрати за сьогодні, пауза
  GET  /jobs[?status=…]     завдання
  POST /webhook             від плагіна Webhook (поле ItemId у JSON)
  POST /scan                просканувати бібліотеки зараз
  POST /jobs/<id>/retry     повторити failed/skipped/done
"""

from __future__ import annotations

import hmac
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .client import JellyfinClient, JellyfinError
from .config import SidecarConfig
from .jobs import JobStore, start_of_today_utc
from .select import decide
from .worker import FailedRun, PauseWorker, SkipJob, Worker

__all__ = ["Service", "ScanReport", "item_id_from_webhook"]

log = logging.getLogger("ty3.jellyfin")

_DEFAULT_COLLECTIONS = {"movies", "tvshows", "mixed", "", None}
_PAUSE_ON_BACKEND_ERROR_S = 3600


@dataclass
class ScanReport:
    seen: int = 0
    queued: int = 0
    skipped: dict[str, int] = field(default_factory=dict)
    candidates: list[tuple[str, str]] = field(default_factory=list)  # (id, назва)

    def as_dict(self) -> dict:
        return {"seen": self.seen, "queued": self.queued, "skipped": self.skipped}


def item_id_from_webhook(payload: object) -> str | None:
    """ItemId з тіла вебхука. Шаблони плагіна Webhook бувають різні — приймаємо
    `ItemId`, `itemId`, `Id` і `Item.Id`."""
    if not isinstance(payload, dict):
        return None
    for key in ("ItemId", "itemId", "Id", "id"):
        if payload.get(key):
            return str(payload[key]).replace("-", "")
    item = payload.get("Item")
    if isinstance(item, dict) and item.get("Id"):
        return str(item["Id"]).replace("-", "")
    return None


def _label(item: dict) -> str:
    if item.get("Type") == "Episode":
        season, episode = item.get("ParentIndexNumber"), item.get("IndexNumber")
        code = f" S{int(season):02d}E{int(episode):02d}" if season is not None and episode is not None else ""
        return f"{item.get('SeriesName') or '?'}{code} — {item.get('Name') or ''}".strip(" —")
    year = f" ({item['ProductionYear']})" if item.get("ProductionYear") else ""
    return f"{item.get('Name') or item.get('Id')}{year}"


class Service:
    def __init__(
        self,
        cfg: SidecarConfig,
        *,
        client: JellyfinClient | None = None,
        store: JobStore | None = None,
        worker: Worker | None = None,
        webhook_delay_s: float = 60.0,
    ) -> None:
        self.cfg = cfg
        self.client = client or JellyfinClient(cfg.jellyfin_url, cfg.jellyfin_api_key)
        self.store = store or JobStore(cfg.state_dir / "jobs.sqlite3")
        self.worker = worker or Worker(cfg, self.client)
        self.webhook_delay_s = webhook_delay_s
        self.paused_until = 0.0
        self.pause_reason = ""
        self.last_scan: dict | None = None
        self._stop = threading.Event()
        self._scan_lock = threading.Lock()

    # ---------- бібліотеки ----------

    def selected_libraries(self) -> list[dict]:
        libraries = self.client.libraries()
        if not self.cfg.libraries:
            return [lib for lib in libraries if lib.get("CollectionType") in _DEFAULT_COLLECTIONS]
        wanted = {name.casefold() for name in self.cfg.libraries}
        chosen = [
            lib for lib in libraries
            if str(lib.get("Name", "")).casefold() in wanted
            or str(lib.get("ItemId", "")).replace("-", "").casefold() in {w.replace("-", "") for w in wanted}
        ]
        found = {str(lib.get("Name", "")).casefold() for lib in chosen} | {
            str(lib.get("ItemId", "")).replace("-", "").casefold() for lib in chosen
        }
        for name in self.cfg.libraries:
            if name.casefold() not in found and name.replace("-", "").casefold() not in found:
                log.warning("бібліотеку %r не знайдено в Jellyfin; доступні: %s",
                            name, ", ".join(str(lib.get("Name")) for lib in libraries))
        return chosen

    # ---------- сканування ----------

    def scan(self, *, enqueue: bool = True) -> ScanReport:
        report = ScanReport()
        with self._scan_lock:
            for library in self.selected_libraries():
                for item in self.client.iter_items(library["ItemId"]):
                    report.seen += 1
                    decision = decide(item, self.cfg)
                    if not decision.translate:
                        report.skipped[decision.reason] = report.skipped.get(decision.reason, 0) + 1
                        continue
                    report.candidates.append((item["Id"], _label(item)))
                    if enqueue and self.store.enqueue(item["Id"], _label(item)):
                        report.queued += 1
                        log.info("у черзі: %s", _label(item))
        if enqueue:
            self.last_scan = {"at": time.time(), **report.as_dict()}
        return report

    def consider(self, item_id: str) -> str:
        """Один елемент (з вебхука): чи в обраній бібліотеці і чи треба перекладати."""
        item = self.client.get_item(item_id)
        if item is None:
            return "не знайдено"
        library_ids = {str(lib["ItemId"]).replace("-", "") for lib in self.selected_libraries()}
        ancestors = {i.replace("-", "") for i in self.client.ancestor_ids(item_id)}
        if not library_ids & ancestors:
            return "не в обраних бібліотеках"
        decision = decide(item, self.cfg)
        if not decision.translate:
            return decision.reason
        return "у черзі" if self.store.enqueue(item["Id"], _label(item)) else "уже в черзі/оброблено"

    # ---------- воркер ----------

    def run_one(self, item_id: str | None = None) -> bool:
        """Обробляє одне завдання. False — нічого робити (порожньо/пауза/бюджет)."""
        if time.time() < self.paused_until:
            return False
        if self.cfg.daily_budget_usd is not None:
            spent = self.store.spent_since(start_of_today_utc())
            if spent >= self.cfg.daily_budget_usd:
                self.pause_reason = f"денний бюджет вичерпано (${spent:.2f})"
                return False
        self.pause_reason = ""
        job = self.store.claim_next(item_id)
        if job is None:
            return False
        log.info("переклад: %s (спроба %d)", job.name, job.attempts)
        try:
            outcome = self.worker.process(job.item_id)
        except SkipJob as exc:
            self.store.skip(job.item_id, str(exc))
            log.info("пропущено %s: %s", job.name, exc)
        except PauseWorker as exc:
            # Ключ/ліміт: інші завдання впадуть так само — не палимо чергу
            self.store.fail(job.item_id, str(exc), cost_usd=0.0, max_attempts=10**6)
            self.paused_until = time.time() + _PAUSE_ON_BACKEND_ERROR_S
            self.pause_reason = f"бекенд недоступний: {exc}"
            log.error("пауза на годину: %s", exc)
        except FailedRun as exc:
            status = self.store.fail(job.item_id, str(exc), cost_usd=exc.spent_usd,
                                     max_attempts=self.cfg.max_attempts)
            log.error("помилка %s (%s): %s", job.name, status, exc)
        except Exception as exc:  # мережа до Jellyfin, файлова система тощо
            status = self.store.fail(job.item_id, f"{type(exc).__name__}: {exc}", cost_usd=0.0,
                                     max_attempts=self.cfg.max_attempts)
            log.error("помилка %s (%s): %s", job.name, status, exc)
        else:
            self.store.finish(job.item_id, cost_usd=outcome.cost_usd,
                              output_path=str(outcome.output), note=outcome.note)
            self.pause_reason = ""
            log.info("готово: %s → %s ($%.2f)%s", job.name, outcome.output.name,
                     outcome.cost_usd, f" — {outcome.note}" if outcome.note else "")
        return True

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            try:
                busy = self.run_one()
            except Exception:  # не даємо потоку померти мовчки
                log.exception("воркер")
                busy = False
            if not busy:
                self.store.wait_for_work(60)

    def _scan_loop(self) -> None:
        if self.cfg.scan_on_start:
            self._safe_scan()
        if self.cfg.scan_interval_min <= 0:
            return
        while not self._stop.wait(self.cfg.scan_interval_min * 60):
            self._safe_scan()

    def _safe_scan(self) -> None:
        try:
            report = self.scan()
            log.info("сканування: переглянуто %d, у чергу %d", report.seen, report.queued)
        except JellyfinError as exc:
            log.error("сканування: %s", exc)
        except Exception:
            log.exception("сканування")

    def _consider_later(self, item_id: str) -> None:
        # Jellyfin шле ItemAdded раніше, ніж допробить дорожки — трохи чекаємо
        def run() -> None:
            try:
                log.info("вебхук %s: %s", item_id, self.consider(item_id))
            except Exception as exc:
                log.error("вебхук %s: %s", item_id, exc)

        timer = threading.Timer(self.webhook_delay_s, run)
        timer.daemon = True
        timer.start()

    # ---------- стан ----------

    def status(self) -> dict:
        return {
            "counts": self.store.counts(),
            "spent_today_usd": round(self.store.spent_since(start_of_today_utc()), 4),
            "daily_budget_usd": self.cfg.daily_budget_usd,
            "paused": bool(self.pause_reason),
            "pause_reason": self.pause_reason,
            "backend": self.cfg.backend,
            "last_scan": self.last_scan,
        }

    # ---------- запуск ----------

    def serve(self) -> None:
        threading.Thread(target=self._worker_loop, name="worker", daemon=True).start()
        threading.Thread(target=self._scan_loop, name="scanner", daemon=True).start()
        server = ThreadingHTTPServer((self.cfg.listen_host, self.cfg.listen_port), _handler(self))
        log.info("ty3-jellyfin слухає %s:%d, бекенд %s", self.cfg.listen_host,
                 self.cfg.listen_port, self.cfg.backend)
        try:
            server.serve_forever()
        finally:
            self._stop.set()
            server.server_close()


def _handler(service: Service) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "ty3-jellyfin"

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            log.debug("http: " + format, *args)

        def _send(self, code: int, payload: object) -> None:
            body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self, query: dict) -> bool:
            token = service.cfg.webhook_token
            if not token:
                return True
            given = (query.get("token") or [""])[0] or self.headers.get("X-Ty3-Token", "")
            return hmac.compare_digest(given, token)

        def do_GET(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            if url.path in ("/", "/status"):
                return self._send(200, service.status())
            if url.path == "/healthz":
                return self._send(200, {"ok": True})
            if url.path == "/jobs":
                status = (parse_qs(url.query).get("status") or [None])[0]
                return self._send(200, [job.as_dict() for job in service.store.list(status)])
            self._send(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            query = parse_qs(url.query)
            if not self._authorized(query):
                return self._send(401, {"error": "bad token"})
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""

            if url.path == "/webhook":
                try:
                    payload = json.loads(raw or b"{}")
                except json.JSONDecodeError:
                    return self._send(400, {"error": "очікується JSON"})
                item_id = item_id_from_webhook(payload)
                if not item_id:
                    return self._send(400, {"error": "немає ItemId у тілі"})
                service._consider_later(item_id)
                return self._send(202, {"accepted": item_id})
            if url.path == "/scan":
                threading.Thread(target=service._safe_scan, daemon=True).start()
                return self._send(202, {"scan": "started"})
            parts = url.path.strip("/").split("/")
            if len(parts) == 3 and parts[0] == "jobs" and parts[2] == "retry":
                ok = service.store.retry(parts[1])
                return self._send(200 if ok else 404, {"retried": ok})
            self._send(404, {"error": "not found"})

    return Handler
