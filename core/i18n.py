# core/i18n.py
"""
core/i18n.py - Motor centralizado de internacionalización (i18n) para AstroLoom.

Gestiona la carga de diccionarios de idiomas en formato JSON desde la carpeta locales/,
soporta fallback automático al idioma base (español), interpolación de variables
y notifica cambios de idioma mediante callbacks en Python puro (sin depender de Qt).
"""

import os
import re
import sys
import json
import threading
from typing import Callable, Dict, Any, List, Tuple, Optional


from core.config_manager import get_app_root


def _resolve_locales_dir() -> str:
    if getattr(sys, "frozen", False):
        exe_locales = os.path.join(get_app_root(), "locales")
        if os.path.isdir(exe_locales):
            return exe_locales
        if hasattr(sys, "_MEIPASS"):
            meipass_locales = os.path.join(sys._MEIPASS, "locales")
            if os.path.isdir(meipass_locales):
                return meipass_locales
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "locales"))


APP_ROOT = get_app_root()
LOCALES_DIR = _resolve_locales_dir()
DEFAULT_LANGUAGE = "es"


class _CallbackSignal:
    """Señal ligera en Python puro (sin PySide6) compatible con .connect/.disconnect/.emit."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._listeners: List[Callable[..., Any]] = []

    def connect(self, callback: Callable[..., Any]) -> None:
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def disconnect(self, callback: Optional[Callable[..., Any]] = None) -> None:
        with self._lock:
            if callback is None:
                self._listeners.clear()
            else:
                try:
                    self._listeners.remove(callback)
                except ValueError:
                    pass

    def emit(self, *args: Any) -> None:
        with self._lock:
            listeners = list(self._listeners)
        dead: List[Callable[..., Any]] = []
        for cb in listeners:
            try:
                cb(*args)
            except RuntimeError as exc:
                msg = str(exc).lower()
                if "deleted" in msg:
                    dead.append(cb)
            except Exception:
                pass
        if dead:
            with self._lock:
                for cb in dead:
                    try:
                        self._listeners.remove(cb)
                    except ValueError:
                        pass


class I18nManager:
    """
    Gestor singleton de internacionalización.
    Carga y provee cadenas traducidas según el idioma activo.
    """

    def __init__(self, default_lang: str = DEFAULT_LANGUAGE, parent: Optional[Any] = None):
        self._parent = parent
        self.language_changed = _CallbackSignal()  # Emite el nuevo código de idioma ('es', 'en', etc.)
        self._locales_dir = LOCALES_DIR
        self._current_lang = default_lang
        self._translations: Dict[str, Any] = {}
        self._fallback_translations: Dict[str, Any] = {}
        self._text_map: Dict[str, str] = {}
        self._pattern_rules: List[Tuple[re.Pattern, str]] = []
        self._pattern_index: List[Tuple[str, str, re.Pattern, str]] = []

        # 1. Cargar siempre el idioma base para fallback
        self._load_fallback()

        # 2. Cargar idioma inicial desde config.json si existe
        initial_lang = self._get_initial_language(default_lang)
        self.load_language(initial_lang)

    def _get_initial_language(self, fallback: str) -> str:
        """Determina el idioma de inicio a partir de config.json o usa el valor por defecto."""
        try:
            from core.config_manager import get_config_val
            lang = get_config_val("language", fallback)
            return lang if isinstance(lang, str) and lang else fallback
        except Exception:
            return fallback

    def _load_fallback(self) -> None:
        """Carga el diccionario en español como red de seguridad permanente."""
        path = os.path.join(self._locales_dir, f"{DEFAULT_LANGUAGE}.json")
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    self._fallback_translations = json.load(f)
            except Exception as e:
                print(f"[i18n] Error cargando fallback '{DEFAULT_LANGUAGE}': {e}")
                self._fallback_translations = {}

    def get_available_languages(self) -> List[Tuple[str, str]]:
        """
        Retorna la lista de idiomas disponibles escaneando la carpeta locales/.
        Devuelve tuplas de (código, nombre_para_mostrar), ej: [('es', 'Español'), ('en', 'English')].
        """
        available: List[Tuple[str, str]] = []
        if not os.path.isdir(self._locales_dir):
            return [("es", "Español"), ("en", "English")]

        for fname in os.listdir(self._locales_dir):
            if fname.endswith(".json"):
                lang_code = os.path.splitext(fname)[0]
                full_path = os.path.join(self._locales_dir, fname)
                try:
                    with open(full_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        meta = data.get("_meta", {})
                        lang_name = meta.get("language_name", lang_code.upper())
                        available.append((lang_code, lang_name))
                except Exception:
                    available.append((lang_code, lang_code.upper()))

        # Ordenar asegurando que español e inglés queden primero
        def sort_key(item):
            code = item[0]
            if code == "es":
                return (0, code)
            elif code == "en":
                return (1, code)
            return (2, code)

        available.sort(key=sort_key)
        return available

    def get_current_language(self) -> str:
        """Retorna el código del idioma activo (ej: 'es', 'en')."""
        return self._current_lang

    def load_language(self, lang_code: str) -> bool:
        """
        Carga el diccionario de un idioma determinado.
        Devuelve True si se cargó correctamente, False si falló y recurrió al fallback.
        """
        if not isinstance(lang_code, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", lang_code):
            self._translations = self._fallback_translations.copy()
            self._current_lang = DEFAULT_LANGUAGE
            return False

        locales_real = os.path.realpath(self._locales_dir)
        path = os.path.realpath(os.path.join(locales_real, f"{lang_code}.json"))
        try:
            in_root = os.path.commonpath([locales_real, path]) == locales_real
        except ValueError:
            in_root = False
        if in_root and os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    self._translations = json.load(f)
                    self._current_lang = lang_code
                    self._rebuild_text_index()
                    return True
            except Exception as e:
                print(f"[i18n] Error leyendo '{path}': {e}")

        # Si falló, usar fallback
        self._translations = self._fallback_translations.copy()
        self._current_lang = DEFAULT_LANGUAGE
        self._rebuild_text_index()
        return False

    @staticmethod
    def _flatten_strings(obj: Any, prefix: str = "") -> Dict[str, str]:
        flat: Dict[str, str] = {}
        if not isinstance(obj, dict):
            return flat
        for k, v in obj.items():
            if k == "_meta":
                continue
            key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                flat.update(I18nManager._flatten_strings(v, key))
            elif isinstance(v, str):
                flat[key] = v
        return flat

    @staticmethod
    def _compile_pattern(template: str) -> Optional[re.Pattern]:
        parts = re.split(r"(\{\d+\})", template)
        regex_parts = ["^"]
        has_ph = False
        for part in parts:
            m = re.fullmatch(r"\{(\d+)\}", part)
            if m:
                has_ph = True
                regex_parts.append(f"(?P<g{m.group(1)}>.*?)")
            elif part:
                regex_parts.append(re.escape(part))
        if not has_ph:
            return None
        regex_parts.append("$")
        try:
            return re.compile("".join(regex_parts), re.DOTALL)
        except re.error:
            return None

    def _rebuild_text_index(self) -> None:
        self._text_map = {}
        self._pattern_rules = []
        self._pattern_index = []
        if self._current_lang == DEFAULT_LANGUAGE:
            return

        es_flat = self._flatten_strings(self._fallback_translations)
        tgt_flat = self._flatten_strings(self._translations)

        patterns_tmp: List[Tuple[int, str, str, re.Pattern, str]] = []
        for key, es_val in es_flat.items():
            tgt_val = tgt_flat.get(key)
            if not tgt_val or not es_val:
                continue
            if key.startswith("ui_patterns."):
                pat = self._compile_pattern(es_val)
                if pat is not None:
                    lit_parts = re.split(r"\{\d+\}", es_val)
                    prefix = lit_parts[0]
                    anchor = max(lit_parts, key=len) if lit_parts else ""
                    lit_len = sum(len(p) for p in lit_parts)
                    patterns_tmp.append((lit_len, prefix, anchor, pat, tgt_val))
            elif es_val != tgt_val:
                self._text_map.setdefault(es_val, tgt_val)
                stripped = es_val.strip()
                if stripped and stripped != tgt_val.strip():
                    self._text_map.setdefault(stripped, tgt_val.strip())

        patterns_tmp.sort(key=lambda item: item[0], reverse=True)
        self._pattern_rules = [(pat, tgt) for _, _, _, pat, tgt in patterns_tmp]
        self._pattern_index = [(prefix, anchor, pat, tgt) for _, prefix, anchor, pat, tgt in patterns_tmp]

    def translate_text(self, text: Optional[str]) -> str:
        """Traduce un texto literal de UI (o patrón dinámico) al idioma activo."""
        if not text or not isinstance(text, str) or self._current_lang == DEFAULT_LANGUAGE:
            return text if isinstance(text, str) else ""

        hit = self._text_map.get(text)
        if hit is not None:
            return hit

        m = re.match(r"^(\s*)(.*?)(\s*)$", text, re.DOTALL)
        if m:
            lead, core, trail = m.groups()
            if core:
                hit_core = self._text_map.get(core)
                if hit_core is not None:
                    return f"{lead}{hit_core}{trail}"

        for prefix, anchor, pat, tgt_tpl in self._pattern_index:
            if (prefix and not text.startswith(prefix)) or (anchor and anchor not in text):
                continue
            pm = pat.match(text)
            if pm is not None:
                groups = pm.groupdict()
                return re.sub(r"\{(\d+)\}", lambda gm: groups.get(f"g{gm.group(1)}", gm.group(0)), tgt_tpl)

        return text

    def set_language(self, lang_code: str, save_to_config: bool = True) -> bool:
        """
        Cambia el idioma activo de la aplicación, recarga el diccionario,
        persiste la preferencia en config.json y notifica mediante la señal language_changed.
        """
        if lang_code == self._current_lang and self._translations:
            return True

        success = self.load_language(lang_code)
        if success and save_to_config:
            try:
                from core.config_manager import set_config_val
                set_config_val("language", lang_code)
            except Exception as e:
                print(f"[i18n] No se pudo persistir el idioma en config: {e}")

        self.language_changed.emit(self._current_lang)
        return success

    def _resolve_nested_key(self, dictionary: Dict[str, Any], key: str) -> Optional[Any]:
        """Recorre claves anidadas separadas por punto (ej: 'developer.sections.starnet')."""
        parts = key.split(".")
        curr = dictionary
        for p in parts:
            if isinstance(curr, dict) and p in curr:
                curr = curr[p]
            else:
                return None
        return curr

    def tr(self, key: str, default: Optional[str] = None, **kwargs) -> str:
        """
        Traduce una clave al idioma activo.
        
        Parámetros:
            key: Identificador de la cadena, ej: 'developer.btn_export' o 'app.ready'.
            default: Valor a retornar si la clave no se encuentra en el diccionario actual ni en el fallback.
            **kwargs: Variables a interpolar en el texto (ej: nombre='Archivo.tif').
            
        Retorna:
            La cadena traducida o el valor por defecto.
        """
        val = self._resolve_nested_key(self._translations, key)
        if val is None or not isinstance(val, str):
            # Intentar en diccionario de respaldo (español)
            val = self._resolve_nested_key(self._fallback_translations, key)

        if val is None or not isinstance(val, str):
            val = default if default is not None else key

        if kwargs:
            try:
                return val.format(**kwargs)
            except Exception:
                return val

        return val


# Instancia singleton accesible globalmente
_instance: Optional[I18nManager] = None


def get_i18n() -> I18nManager:
    """Devuelve la instancia global de I18nManager."""
    global _instance
    if _instance is None:
        _instance = I18nManager()
    return _instance


def tr(key: str, default: Optional[str] = None, **kwargs) -> str:
    """Función de acceso directo global para traducir una cadena."""
    return get_i18n().tr(key, default, **kwargs)


def translate_text(text: Optional[str]) -> str:
    """Traduce un texto directo de interfaz al idioma activo usando los diccionarios locales/."""
    return get_i18n().translate_text(text)
