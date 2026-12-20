"""`ty3-jellyfin serve | check | scan | translate ITEM_ID | jobs`."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .client import JellyfinClient, JellyfinError
from .config import ConfigError, load_sidecar_config
from .select import decide, map_path
from .service import Service

__all__ = ["main"]


def _service(args) -> Service:
    cfg = load_sidecar_config(args.config).validate()
    return Service(cfg)


def cmd_check(args) -> int:
    """Перевірка встановлення: конфіг, зʼєднання, бібліотеки, доступ до файлів."""
    cfg = load_sidecar_config(args.config).validate()
    client = JellyfinClient(cfg.jellyfin_url, cfg.jellyfin_api_key)
    info = client.system_info()
    print(f"Jellyfin:  {info.get('ServerName', '?')} {info.get('Version', '?')} ({cfg.jellyfin_url})")
    service = Service(cfg, client=client)
    libraries = service.selected_libraries()
    if not libraries:
        print("Бібліотек не вибрано — перевір jellyfin.libraries", file=sys.stderr)
        return 1
    problems = 0
    for library in libraries:
        print(f"Бібліотека: {library.get('Name')} [{library.get('CollectionType') or 'mixed'}]")
        for location in library.get("Locations") or []:
            local = map_path(location, cfg.path_map)
            ok = local.is_dir()
            writable = ok and _writable(local)
            mark = "ok" if writable else ("лише читання!" if ok else "НЕ ЗМОНТОВАНО")
            problems += 0 if writable else 1
            print(f"  {location} → {local}: {mark}")
    print(f"Бекенд:    {cfg.backend}" + (f" / {cfg.model}" if cfg.model else ""))
    print(f"Стан:      {cfg.state_dir}")
    if problems:
        print("\nСайдкар мусить бачити медіа за тими самими (або перекладеними через "
              "jellyfin.path_map) шляхами і мати право запису — туди лягає .uk.srt.",
              file=sys.stderr)
        return 1
    print("\nУсе гаразд.")
    return 0


def _writable(directory: Path) -> bool:
    probe = directory / ".ty3-write-test"
    try:
        probe.write_text("", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


def cmd_scan(args) -> int:
    service = _service(args)
    report = service.scan(enqueue=not args.dry_run)
    for item_id, label in report.candidates:
        print(f"  {'+' if not args.dry_run else '?'} {label}  [{item_id}]")
    print(f"\nПереглянуто: {report.seen}, кандидатів: {len(report.candidates)}, "
          f"додано в чергу: {report.queued}")
    for reason, count in sorted(report.skipped.items(), key=lambda kv: -kv[1]):
        print(f"  пропущено ({count}): {reason}")
    return 0


def cmd_translate(args) -> int:
    """Один елемент синхронно — для першої перевірки на справжньому фільмі."""
    service = _service(args)
    item = service.client.get_item(args.item_id)
    if item is None:
        print("елемент не знайдено", file=sys.stderr)
        return 1
    decision = decide(item, service.cfg)
    print(f"Рішення: {decision.reason}")
    if not decision.translate:
        return 0
    if not service.store.enqueue(item["Id"], item.get("Name") or item["Id"]):
        service.store.retry(item["Id"])
    if not service.run_one(item["Id"]):
        print(f"Не запущено: {service.pause_reason or 'завдання вже виконується'}", file=sys.stderr)
        return 1
    job = service.store.get(item["Id"])
    print(json.dumps(job.as_dict() if job else {}, ensure_ascii=False, indent=2))
    return 0 if job and job.status == "done" else 1


def cmd_jobs(args) -> int:
    service = _service(args)
    for job in service.store.list(args.status):
        cost = f"${job.cost_usd:.2f}" if job.cost_usd else ""
        extra = job.last_error or job.note or ""
        print(f"{job.status:8} {cost:>7}  {job.name}  {extra}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ty3-jellyfin", description="Сайдкар ty3 для Jellyfin")
    parser.add_argument("-c", "--config", type=Path, default=None,
                        help="sidecar.toml (або TY3_SIDECAR_CONFIG)")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("serve", help="вебхук + сканування + воркер")
    sub.add_parser("check", help="перевірити конфіг, зʼєднання й доступ до медіа")
    scan = sub.add_parser("scan", help="знайти елементи без українських субтитрів")
    scan.add_argument("--dry-run", action="store_true", help="лише показати, не ставити в чергу")
    one = sub.add_parser("translate", help="перекласти один елемент зараз")
    one.add_argument("item_id")
    jobs = sub.add_parser("jobs", help="перелік завдань")
    jobs.add_argument("--status", default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stdout,
    )
    try:
        if args.command == "serve":
            _service(args).serve()
            return 0
        return {"check": cmd_check, "scan": cmd_scan, "translate": cmd_translate,
                "jobs": cmd_jobs}[args.command](args)
    except ConfigError as exc:
        print(f"Конфігурація: {exc}", file=sys.stderr)
        return 2
    except JellyfinError as exc:
        print(f"Jellyfin: {exc}", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
