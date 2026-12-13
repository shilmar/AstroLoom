"""
core/update_checker.py - Comprobador ligero de nuevas versiones en GitHub Releases.
"""
from __future__ import annotations

import json
import logging
import re
import time
import urllib.request
from typing import Optional, Tuple

from core import APP_VERSION
from core.config_manager import load_config, open_url, set_config_val

RELEASES_LATEST_API = "https://api.github.com/repos/shilmar/AstroLoom/releases/latest"
RELEASES_FALLBACK_URL = "https://github.com/shilmar/AstroLoom/releases/latest"
DEFAULT_CHECK_INTERVAL_SEC = 24 * 3600

logger = logging.getLogger("AstroLoom.UpdateChecker")


def parse_version_tuple(version_str: str) -> Tuple[int, ...]:
    """Convierte 'v0.22.1' o '0.22.1-beta' en tupla numérica comparable."""
    raw = (version_str or "").strip().lstrip("vV")
    core_part = re.split(r"[-+]", raw, maxsplit=1)[0]
    if not core_part:
        return ()
    parts = core_part.split(".")
    nums = []
    for part in parts:
        if not part.isdigit():
            return ()
        nums.append(int(part))
    return tuple(nums)


def is_newer_version(latest: str, current: str = APP_VERSION) -> bool:
    """Devuelve True si `latest` es estrictamente mayor que `current`."""
    latest_t = parse_version_tuple(latest)
    current_t = parse_version_tuple(current)
    if not latest_t or not current_t:
        return False
    return latest_t > current_t


def should_check_for_updates(
    now_ts: Optional[float] = None,
    interval_sec: int = DEFAULT_CHECK_INTERVAL_SEC,
) -> bool:
    """Comprueba si procede consultar GitHub según la configuración y caché temporal."""
    cfg = load_config()
    if not bool(cfg.get("check_updates_on_startup", True)):
        return False
    now = time.time() if now_ts is None else float(now_ts)
    try:
        last_ts = float(cfg.get("last_update_check_ts", 0.0) or 0.0)
    except (TypeError, ValueError):
        last_ts = 0.0
    return (now - last_ts) >= interval_sec


def check_latest_release(
    current_version: str = APP_VERSION,
    timeout: int = 6,
) -> Optional[Tuple[str, str]]:
    """
    Consulta la última release publicada en GitHub (respetando `download_proxy`).
    Devuelve `(version_sin_v, html_url)` si hay una versión más nueva, o `None`.
    """
    req = urllib.request.Request(
        RELEASES_LATEST_API,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"AstroLoom/{current_version}",
        },
    )
    try:
        with open_url(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        logger.debug("Comprobación de actualización omitida: %s", exc)
        return None

    if not isinstance(payload, dict) or payload.get("draft") or payload.get("prerelease"):
        return None

    tag = str(payload.get("tag_name") or "").strip()
    if not is_newer_version(tag, current_version):
        try:
            set_config_val("last_update_check_ts", int(time.time()))
        except Exception:
            pass
        return None

    html_url = str(payload.get("html_url") or RELEASES_FALLBACK_URL).strip()
    if not html_url.startswith("https://"):
        html_url = RELEASES_FALLBACK_URL

    try:
        set_config_val("last_update_check_ts", int(time.time()))
    except Exception:
        pass

    return (tag.lstrip("vV"), html_url)
