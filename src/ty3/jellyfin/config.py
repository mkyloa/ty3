"""Налаштування сайдкара: TOML-файл + змінні середовища поверх нього.

Секрети (ключ Jellyfin, ключі моделей) краще передавати через середовище, а не
файл: так їх не видно в бекапі конфігу і їх легко підставити з Docker secrets.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

__all__ = ["SidecarConfig", "ConfigError", "load_sidecar_config"]


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class SidecarConfig:
    # --- Jellyfin ---
    jellyfin_url: str = ""
    jellyfin_api_key: str = ""
    # Назви або Id бібліотек. Порожньо = усі бібліотеки фільмів і серіалів.
    libraries: tuple[str, ...] = ()
    # Шлях у Jellyfin → шлях у сайдкарі, якщо медіа змонтовані по-різному.
    path_map: dict[str, str] = field(default_factory=dict)

    # --- переклад ---
    backend: str = "claude-cli"
    model: str | None = None
    effort: str | None = None
    ty3_config: Path | None = None  # config.toml ty3 (норми субтитрів тощо)
    source_languages: tuple[str, ...] = ("eng", "en")
    target_suffix: str = "uk"  # → Movie.uk.srt
    # Досьє першої серії перевикористовується для решти серій сезону/серіалу:
    # пошук контексту — найдорожчий одиничний виклик, а каст той самий.
    reuse_series_dossier: bool = True

    # --- сервіс ---
    state_dir: Path = Path("/data")
    listen_host: str = "0.0.0.0"
    listen_port: int = 8099
    webhook_token: str = ""  # якщо задано — вимагати ?token=… у вебхуку
    scan_interval_min: int = 360  # 0 = лише вебхуки й ручний /scan
    scan_on_start: bool = True
    daily_budget_usd: float | None = None  # None = без ліміту
    max_attempts: int = 3

    def validate(self) -> "SidecarConfig":
        missing = [
            name
            for name, value in (
                ("jellyfin.url", self.jellyfin_url),
                ("jellyfin.api_key", self.jellyfin_api_key),
            )
            if not value
        ]
        if missing:
            raise ConfigError(
                "не задано: " + ", ".join(missing)
                + " (у sidecar.toml або TY3_JELLYFIN_URL / TY3_JELLYFIN_API_KEY)"
            )
        if not self.jellyfin_url.startswith(("http://", "https://")):
            raise ConfigError(f"jellyfin.url має починатися з http(s)://: {self.jellyfin_url!r}")
        from ..model.backends import available_backends

        if self.backend not in available_backends:
            raise ConfigError(
                f"невідомий бекенд {self.backend!r}; доступні: {', '.join(available_backends)}"
            )
        return self


# TOML-секція.ключ → поле
_TOML_KEYS = {
    ("jellyfin", "url"): "jellyfin_url",
    ("jellyfin", "api_key"): "jellyfin_api_key",
    ("jellyfin", "libraries"): "libraries",
    ("jellyfin", "path_map"): "path_map",
    ("translate", "backend"): "backend",
    ("translate", "model"): "model",
    ("translate", "effort"): "effort",
    ("translate", "ty3_config"): "ty3_config",
    ("translate", "source_languages"): "source_languages",
    ("translate", "target_suffix"): "target_suffix",
    ("translate", "reuse_series_dossier"): "reuse_series_dossier",
    ("service", "state_dir"): "state_dir",
    ("service", "listen_host"): "listen_host",
    ("service", "listen_port"): "listen_port",
    ("service", "webhook_token"): "webhook_token",
    ("service", "scan_interval_min"): "scan_interval_min",
    ("service", "scan_on_start"): "scan_on_start",
    ("service", "daily_budget_usd"): "daily_budget_usd",
    ("service", "max_attempts"): "max_attempts",
}

# Змінна середовища → поле
_ENV_KEYS = {
    "TY3_JELLYFIN_URL": "jellyfin_url",
    "TY3_JELLYFIN_API_KEY": "jellyfin_api_key",
    "TY3_LIBRARIES": "libraries",
    "TY3_BACKEND": "backend",
    "TY3_MODEL": "model",
    "TY3_EFFORT": "effort",
    "TY3_STATE_DIR": "state_dir",
    "TY3_LISTEN_PORT": "listen_port",
    "TY3_WEBHOOK_TOKEN": "webhook_token",
    "TY3_SCAN_INTERVAL_MIN": "scan_interval_min",
    "TY3_DAILY_BUDGET_USD": "daily_budget_usd",
}


def _coerce(name: str, value: Any) -> Any:
    """Приводить значення з TOML/середовища до типу поля."""
    if name in ("libraries", "source_languages"):
        if isinstance(value, str):
            value = [part.strip() for part in value.split(",")]
        return tuple(str(item) for item in value if str(item).strip())
    if name in ("state_dir", "ty3_config"):
        return Path(value) if value not in (None, "") else None
    if name in ("listen_port", "scan_interval_min", "max_attempts"):
        return int(value)
    if name == "daily_budget_usd":
        return float(value) if value not in (None, "", 0, "0") else None
    if name in ("scan_on_start", "reuse_series_dossier"):
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    if name == "path_map":
        if not isinstance(value, dict):
            raise ConfigError("jellyfin.path_map має бути таблицею {\"/шлях/у/jellyfin\" = \"/шлях/тут\"}")
        return {str(k): str(v) for k, v in value.items()}
    if name in ("model", "effort"):
        return str(value) if value else None
    return str(value)


def load_sidecar_config(
    path: Path | None = None, env: dict[str, str] | None = None
) -> SidecarConfig:
    env = os.environ if env is None else env
    if path is None and env.get("TY3_SIDECAR_CONFIG"):
        path = Path(env["TY3_SIDECAR_CONFIG"])

    values: dict[str, Any] = {}
    if path is not None:
        if not path.exists():
            raise ConfigError(f"немає файлу конфігурації: {path}")
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        for (section, key), name in _TOML_KEYS.items():
            if isinstance(data.get(section), dict) and key in data[section]:
                values[name] = _coerce(name, data[section][key])

    for variable, name in _ENV_KEYS.items():
        if env.get(variable, "") != "":
            values[name] = _coerce(name, env[variable])

    known = {f.name for f in fields(SidecarConfig)}
    cfg = replace(SidecarConfig(), **{k: v for k, v in values.items() if k in known})
    return replace(cfg, jellyfin_url=cfg.jellyfin_url.rstrip("/"))
