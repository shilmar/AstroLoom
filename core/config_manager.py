import os
import sys
import json
import shutil
import logging
import tempfile
import threading

logger = logging.getLogger("AstroLoom.ConfigManager")

_CONFIG_LOCK = threading.RLock()
_CACHED_CONFIG: dict | None = None

APP_ROOT = (
    os.path.dirname(sys.executable)
    if getattr(sys, "frozen", False)
    else os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)


def get_app_root() -> str:
    """Devuelve la raíz efectiva de la aplicación (junto al ejecutable en builds congelados)."""
    return APP_ROOT


def is_portable_mode() -> bool:
    """Indica si AstroLoom se ejecuta en modo portable autocontenido."""
    env_flag = os.environ.get("ASTROLOOM_PORTABLE", "").strip().lower()
    if env_flag in ("1", "true", "yes", "on"):
        return True
    if env_flag in ("0", "false", "no", "off"):
        return False
    return os.path.isfile(os.path.join(APP_ROOT, "portable.flag"))


def get_models_dir() -> str:
    """Devuelve la ruta estándar de la carpeta `models/` junto al ejecutable/proyecto."""
    return os.path.join(APP_ROOT, "models")

cpu_tot = os.cpu_count() or 4
def_workers = max(2, cpu_tot - 2) if cpu_tot > 2 else cpu_tot

DEFAULT_SUBDIRS = {
    "sessions_dir": "sesiones",
    "masks_dir": os.path.join("sesiones", "mascaras"),
    "stacked_dir": "imagenes",
    "export_dir": "exportaciones",
    "presets_dir": "presets",
}

DEFAULT_CONFIG = {
    # Rutas por defecto del espacio de trabajo
    "sessions_dir": os.path.join(APP_ROOT, DEFAULT_SUBDIRS["sessions_dir"]),
    "masks_dir": os.path.join(APP_ROOT, DEFAULT_SUBDIRS["masks_dir"]),
    "stacked_dir": os.path.join(APP_ROOT, DEFAULT_SUBDIRS["stacked_dir"]),
    "export_dir": os.path.join(APP_ROOT, DEFAULT_SUBDIRS["export_dir"]),
    "presets_dir": os.path.join(APP_ROOT, DEFAULT_SUBDIRS["presets_dir"]),

    # Parámetros del motor de apilado y hardware
    "kappa": 2.2,
    "storage_strategy": "auto",
    "use_gpu": True,
    "use_gpu_viewport": True,
    "cpu_workers": def_workers,
    "lp_method": "standard",
    "lp_strength": 0.5,
    "icc_profile": "srgb",
    "preview_max_dim": 1500,
    "export_format_default": "TIFF 16-bit (*.tif *.tiff)",
    "language": "es",
    "debug_mode": False,
    "download_proxy": "",
    "check_updates_on_startup": True,
}

def _user_config_dir() -> str:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(base, "AstroLoom")
    if sys.platform == "darwin":
        return os.path.join(os.path.expanduser("~"), "Library", "Application Support", "AstroLoom")
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "AstroLoom")


def _resolve_config_file(app_root: str | None = None) -> str:
    """Devuelve `APP_ROOT/config.json` si es escribible, o respaldo en carpeta de usuario (p. ej. AppImage)."""
    override = os.environ.get("ASTROLOOM_CONFIG_FILE", "").strip()
    if override:
        return os.path.abspath(override)
    root = app_root if app_root is not None else APP_ROOT
    try:
        if os.path.isdir(root):
            with tempfile.TemporaryFile(dir=root):
                pass
            return os.path.join(root, "config.json")
    except OSError:
        pass
    user_dir = _user_config_dir()
    try:
        os.makedirs(user_dir, exist_ok=True)
    except OSError:
        pass
    return os.path.join(user_dir, "config.json")


CONFIG_FILE = _resolve_config_file()
DEFAULT_TEMPLATE_FILE = os.path.join(APP_ROOT, "config.default.json")


def _validate_and_resolve_dir(path: str | None, key: str) -> str:
    """
    Valida y resuelve una ruta de directorio del espacio de trabajo de forma tolerante a fallos.
    Si la ruta es relativa, la resuelve respecto a APP_ROOT.
    Si es absoluta pero inaccesible (ej. unidad de disco inexistente, error de permisos),
    aplica fallback automático a APP_ROOT/<subdirectorio> o al directorio de usuario.
    Garantiza que la carpeta exista físicamente en disco y nunca arroja excepciones fatales.
    """
    default_sub = DEFAULT_SUBDIRS.get(key, "sesiones")
    fallback_app_root = os.path.abspath(os.path.join(APP_ROOT, default_sub))
    fallback_home = os.path.abspath(os.path.join(os.path.expanduser("~"), "AstroLoom", default_sub))

    # 1. Si está vacía o no es cadena
    if not path or not isinstance(path, str) or not path.strip():
        resolved = fallback_app_root
    else:
        norm = os.path.normpath(path.strip())
        if not os.path.isabs(norm):
            resolved = os.path.abspath(os.path.join(APP_ROOT, norm))
        else:
            resolved = norm

    # 2. Comprobar existencia de unidad en Windows (ej. D:\ en equipo que solo tiene C:\)
    drive, _ = os.path.splitdrive(resolved)
    drive_accessible = True
    if drive:
        drive_root = drive + ("\\" if not drive.endswith("\\") else "")
        if not os.path.exists(drive_root):
            drive_accessible = False

    # 3. Intentar crear/verificar la ruta seleccionada si la unidad es accesible
    if drive_accessible:
        try:
            os.makedirs(resolved, exist_ok=True)
            if os.path.isdir(resolved):
                return resolved
        except (OSError, PermissionError, ValueError) as e:
            print(f"[ConfigManager] Aviso: No se pudo acceder a '{resolved}': {e}. Aplicando recuperación.")

    # 4. Primer Fallback: Carpeta dentro de APP_ROOT
    try:
        os.makedirs(fallback_app_root, exist_ok=True)
        if os.path.isdir(fallback_app_root):
            return fallback_app_root
    except (OSError, PermissionError, ValueError) as e:
        print(f"[ConfigManager] Aviso: Fallback APP_ROOT '{fallback_app_root}' no disponible: {e}")

    # 5. Segundo Fallback: Carpeta en el directorio del usuario (~/AstroLoom/...)
    try:
        os.makedirs(fallback_home, exist_ok=True)
        return fallback_home
    except Exception:
        pass

    # 6. Fallback final infalible: APP_ROOT raíz
    return os.path.abspath(APP_ROOT)


def ensure_workspace_directories(config: dict) -> bool:
    """
    Crea y valida todos los directorios de trabajo necesarios.
    Devuelve True si alguna ruta tuvo que ser corregida/sanitizada.
    """
    modified = False
    for key in ["sessions_dir", "masks_dir", "stacked_dir", "export_dir", "presets_dir"]:
        raw_val = config.get(key)
        resolved = _validate_and_resolve_dir(raw_val, key)
        if raw_val != resolved:
            config[key] = resolved
            modified = True
    return modified


def load_config(force_reload: bool = False) -> dict:
    """
    Carga la configuración de la aplicación con caché en memoria thread-safe:
    1. Si config.json no existe, intenta leer config.default.json o usa DEFAULT_CONFIG.
    2. Si config.json existe pero contiene rutas inválidas o de otra máquina,
       las repara automáticamente con fallback seguro y persiste la corrección.
    """
    global _CACHED_CONFIG
    with _CONFIG_LOCK:
        if not force_reload and _CACHED_CONFIG is not None:
            return _CACHED_CONFIG.copy()

        config = DEFAULT_CONFIG.copy()
        config_loaded_from_disk = False

        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                    if isinstance(saved, dict):
                        if "default_kappa" in saved and "kappa" not in saved:
                            saved["kappa"] = saved["default_kappa"]
                        config.update(saved)
                        config_loaded_from_disk = True
            except Exception as e:
                print(f"[ConfigManager] Error leyendo config.json: {e}. Se usarán valores por defecto.")
        elif os.path.exists(DEFAULT_TEMPLATE_FILE):
            try:
                with open(DEFAULT_TEMPLATE_FILE, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                    if isinstance(saved, dict):
                        config.update(saved)
            except Exception as e:
                print(f"[ConfigManager] Error leyendo config.default.json: {e}")
        elif getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
            bundled_default = os.path.join(sys._MEIPASS, "config.default.json")
            if os.path.exists(bundled_default):
                try:
                    with open(bundled_default, "r", encoding="utf-8") as f:
                        saved = json.load(f)
                        if isinstance(saved, dict):
                            config.update(saved)
                except Exception as e:
                    print(f"[ConfigManager] Error leyendo config.default.json empaquetado: {e}")

        # Validar y crear directorios de forma segura (sin excepciones no controladas)
        ensure_workspace_directories(config)

        # Solo persistir automáticamente si no existía config.json en disco
        if not config_loaded_from_disk:
            save_config(config)
        else:
            _CACHED_CONFIG = config.copy()

        return config


def _serialize_config_for_disk(config: dict) -> dict:
    """Convierte rutas de trabajo dentro de APP_ROOT en relativas para facilitar copias portables."""
    out = config.copy()
    app_root_abs = os.path.abspath(APP_ROOT)
    for key in DEFAULT_SUBDIRS:
        val = out.get(key)
        if isinstance(val, str) and val.strip() and os.path.isabs(val):
            try:
                val_abs = os.path.abspath(val)
                if os.path.commonpath([app_root_abs, val_abs]) == app_root_abs:
                    rel = os.path.relpath(val_abs, app_root_abs)
                    out[key] = "." if rel == "." else rel.replace("\\", "/")
            except ValueError:
                pass
    return out


def save_config(config: dict) -> None:
    global _CACHED_CONFIG
    with _CONFIG_LOCK:
        ensure_workspace_directories(config)
        prev = _CACHED_CONFIG
        if "default_kappa" in config:
            if prev is None or config.get("default_kappa") != prev.get("default_kappa"):
                config["kappa"] = config["default_kappa"]
            elif "kappa" in config and config.get("kappa") != prev.get("kappa"):
                config["default_kappa"] = config["kappa"]
        disk_payload = _serialize_config_for_disk(config)
        tmp_path = None
        try:
            cfg_dir = os.path.dirname(os.path.abspath(CONFIG_FILE)) or "."
            tmp_path = os.path.join(cfg_dir, f".config.{os.getpid()}.{threading.get_ident()}.tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(disk_payload, f, indent=4, ensure_ascii=False)
                f.flush()
            os.replace(tmp_path, CONFIG_FILE)
            _CACHED_CONFIG = config.copy()
        except Exception as e:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            logger.error(f"Error guardando '{CONFIG_FILE}': {e}")
            print(f"[ConfigManager] Error guardando config.json: {e}")
            return

        if prev is not None:
            changed = [
                k for k in sorted(set(config) | set(prev))
                if prev.get(k) != config.get(k)
            ]
            if changed:
                detail = ", ".join(f"{k}={config.get(k)!r}" for k in changed)
                logger.info(f"Configuración guardada en '{CONFIG_FILE}' (cambios: {detail})")
                return
        logger.info(f"Configuración guardada en '{CONFIG_FILE}'")


def get_config_val(key: str, default=None):
    """Retorna un valor de la configuración cargada o el valor por defecto si no existe."""
    cfg = load_config()
    return cfg.get(key, default)


def set_config_val(key: str, value) -> None:
    """Actualiza y persiste un valor individual en config.json."""
    with _CONFIG_LOCK:
        cfg = load_config()
        cfg[key] = value
        save_config(cfg)


def _copy_missing_tree(src_dir: str, dst_dir: str) -> int:
    """Copia recursivamente archivos de `src_dir` a `dst_dir` sin sobrescribir archivos existentes."""
    if not os.path.isdir(src_dir):
        return 0
    copied = 0
    for root, _, files in os.walk(src_dir):
        rel = os.path.relpath(root, src_dir)
        target_root = dst_dir if rel == "." else os.path.join(dst_dir, rel)
        os.makedirs(target_root, exist_ok=True)
        for fname in files:
            src_file = os.path.join(root, fname)
            dst_file = os.path.join(target_root, fname)
            if not os.path.exists(dst_file):
                shutil.copy2(src_file, dst_file)
                copied += 1
    return copied


def import_portable_data(source_dir: str) -> dict:
    """
    Importa `config.json`, `models/`, `lens_profiles/` y `presets/` desde una carpeta
    anterior de AstroLoom hacia la instalación actual, remapeando rutas internas.
    """
    src_root = os.path.abspath(source_dir)
    if not os.path.isdir(src_root):
        raise FileNotFoundError(f"La carpeta origen no existe: {source_dir}")
    if os.path.normcase(src_root) == os.path.normcase(os.path.abspath(APP_ROOT)):
        raise ValueError("La carpeta origen coincide con la carpeta actual de AstroLoom.")

    summary = {"config_imported": False, "models_copied": 0, "lens_profiles_copied": 0, "presets_copied": 0}

    src_cfg_path = os.path.join(src_root, "config.json")
    if os.path.isfile(src_cfg_path):
        with open(src_cfg_path, "r", encoding="utf-8") as f:
            old_cfg = json.load(f)
        if isinstance(old_cfg, dict):
            merged = load_config(force_reload=True)
            for k, v in old_cfg.items():
                if k in DEFAULT_SUBDIRS and isinstance(v, str) and v.strip():
                    if os.path.isabs(v):
                        try:
                            if os.path.commonpath([src_root, os.path.abspath(v)]) == src_root:
                                rel = os.path.relpath(os.path.abspath(v), src_root)
                                v = os.path.join(APP_ROOT, rel)
                        except ValueError:
                            pass
                    else:
                        v = os.path.join(APP_ROOT, v)
                merged[k] = v
            save_config(merged)
            summary["config_imported"] = True

    summary["models_copied"] = _copy_missing_tree(os.path.join(src_root, "models"), get_models_dir())
    summary["lens_profiles_copied"] = _copy_missing_tree(
        os.path.join(src_root, "lens_profiles"), os.path.join(APP_ROOT, "lens_profiles")
    )
    summary["presets_copied"] = _copy_missing_tree(
        os.path.join(src_root, "presets"), load_config().get("presets_dir", os.path.join(APP_ROOT, "presets"))
    )
    return summary


def normalize_proxy_url(raw_proxy: str) -> str:
    """Normaliza una URL de proxy HTTP/HTTPS opcional para urllib."""
    proxy = (raw_proxy or "").strip()
    if not proxy:
        return ""
    if "://" not in proxy:
        proxy = f"http://{proxy}"
    return proxy


def open_url(req_or_url, timeout: int = 30):
    """Abre una petición HTTP/HTTPS aplicando el proxy configurado en config.json si existe."""
    import urllib.request

    proxy = normalize_proxy_url(str(get_config_val("download_proxy", "") or ""))
    if proxy:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy, "https": proxy})
        )
        return opener.open(req_or_url, timeout=timeout)
    return urllib.request.urlopen(req_or_url, timeout=timeout)


def download_file_atomic(
    url: str,
    target_path: str,
    *,
    max_bytes: int,
    headers: dict | None = None,
    chunk_size: int = 256 * 1024,
    default_total_mb: float = 0.0,
    timeout: int = 30,
    progress_callback=None,
    cancel_check=None,
) -> str:
    """Descarga un archivo remoto en streaming con límite estricto de bytes y reemplazo atómico."""
    import tempfile
    import urllib.request

    target_dir = os.path.dirname(os.path.abspath(target_path))
    os.makedirs(target_dir, exist_ok=True)
    tmp_fd, temp_path = tempfile.mkstemp(
        dir=target_dir, prefix=f".{os.path.basename(target_path)}.", suffix=".tmp"
    )
    os.close(tmp_fd)
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "AstroLoom/1.0"})
    try:
        with open_url(req, timeout=timeout) as response:
            try:
                total_size = int(response.headers.get("Content-Length", 0) or 0)
            except (TypeError, ValueError):
                total_size = 0
            if total_size > max_bytes:
                raise ValueError(
                    f"El archivo remoto excede el límite seguro ({total_size} > {max_bytes} bytes)."
                )
            total_mb = total_size / (1024 * 1024) if total_size > 0 else default_total_mb
            downloaded = 0
            with open(temp_path, "wb") as f:
                while True:
                    if cancel_check and cancel_check():
                        raise InterruptedError("Descarga cancelada por el usuario.")
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    downloaded += len(chunk)
                    if downloaded > max_bytes:
                        raise ValueError(
                            f"La descarga excedió el límite seguro ({max_bytes} bytes)."
                        )
                    f.write(chunk)
                    if progress_callback:
                        pct = int((downloaded / total_size) * 100) if total_size > 0 else 0
                        progress_callback(pct, downloaded / (1024 * 1024), total_mb)
        os.replace(temp_path, target_path)
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
    return target_path


def export_presets_to_portable(target_dir: str) -> dict:
    """
    Copia los presets del revelador (.json) actuales hacia la carpeta `presets/`
    de una instalación portable destino (ej. USB o carpeta `AstroLoom/`).
    """
    dst_root = os.path.abspath(target_dir)
    if not os.path.isdir(dst_root):
        raise FileNotFoundError(f"La carpeta destino no existe: {target_dir}")

    src_presets = os.path.abspath(
        load_config().get("presets_dir") or os.path.join(APP_ROOT, "presets")
    )
    dst_presets = os.path.join(dst_root, "presets")
    if os.path.normcase(src_presets) == os.path.normcase(dst_presets):
        raise ValueError("La carpeta de presets origen y destino son la misma.")
    if not os.path.isdir(src_presets):
        raise FileNotFoundError(f"No se encontró la carpeta de presets: {src_presets}")

    copied = 0
    for root, _, files in os.walk(src_presets):
        rel = os.path.relpath(root, src_presets)
        target_sub = dst_presets if rel == "." else os.path.join(dst_presets, rel)
        os.makedirs(target_sub, exist_ok=True)
        for fname in files:
            if fname.lower().endswith(".json"):
                shutil.copy2(os.path.join(root, fname), os.path.join(target_sub, fname))
                copied += 1

    return {"presets_copied": copied, "target_presets_dir": dst_presets}       
 