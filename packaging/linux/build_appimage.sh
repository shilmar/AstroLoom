#!/usr/bin/env bash
# Empaqueta dist/AstroLoom (PyInstaller one-dir) en un AppImage autónomo para Linux x86_64.
# Uso:
#   bash packaging/linux/build_appimage.sh
#   DOWNLOAD_APPIMAGETOOL=1 bash packaging/linux/build_appimage.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DIST_DIR="$REPO_ROOT/dist"
SRC_DIR="$DIST_DIR/AstroLoom"
APPDIR="$DIST_DIR/AppDir"
OUT_APPIMAGE="${OUT_APPIMAGE:-$DIST_DIR/AstroLoom-x86_64.AppImage}"
ARCH="${ARCH:-x86_64}"

if [ ! -x "$SRC_DIR/AstroLoom" ]; then
    echo "[ERROR] No se encontró el ejecutable '$SRC_DIR/AstroLoom'. Ejecuta primero: pyinstaller --clean Astroloom.spec" >&2
    exit 1
fi

rm -rf "$APPDIR"
mkdir -p \
    "$APPDIR/usr/bin" \
    "$APPDIR/usr/share/applications" \
    "$APPDIR/usr/share/icons/hicolor/scalable/apps"

cp -a "$SRC_DIR/." "$APPDIR/usr/bin/"
# Un AppImage se monta en solo lectura: config.json y logs/ deben ir a rutas XDG del usuario
rm -f "$APPDIR/usr/bin/portable.flag"

cat > "$APPDIR/AppRun" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
HERE="$(dirname "$(readlink -f "$0")")"
export ASTROLOOM_PORTABLE=0
exec "$HERE/usr/bin/AstroLoom" "$@"
EOF
chmod +x "$APPDIR/AppRun"

cp "$SCRIPT_DIR/astroloom.desktop" "$APPDIR/astroloom.desktop"
cp "$SCRIPT_DIR/astroloom.desktop" "$APPDIR/usr/share/applications/astroloom.desktop"
cp "$SCRIPT_DIR/astroloom.svg" "$APPDIR/astroloom.svg"
cp "$SCRIPT_DIR/astroloom.svg" "$APPDIR/.DirIcon"
cp "$SCRIPT_DIR/astroloom.svg" "$APPDIR/usr/share/icons/hicolor/scalable/apps/astroloom.svg"

APPIMAGETOOL="${APPIMAGETOOL:-}"
if [ -z "$APPIMAGETOOL" ]; then
    if command -v appimagetool >/dev/null 2>&1; then
        APPIMAGETOOL="$(command -v appimagetool)"
    elif [ "${DOWNLOAD_APPIMAGETOOL:-0}" = "1" ]; then
        APPIMAGETOOL="$DIST_DIR/appimagetool-${ARCH}.AppImage"
        if [ ! -x "$APPIMAGETOOL" ]; then
            curl -fsSL \
                "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-${ARCH}.AppImage" \
                -o "$APPIMAGETOOL"
            chmod +x "$APPIMAGETOOL"
        fi
    else
        echo "[ERROR] No se encontró 'appimagetool' en PATH. Instálalo o ejecuta con DOWNLOAD_APPIMAGETOOL=1." >&2
        exit 1
    fi
fi

rm -f "$OUT_APPIMAGE"
ARCH="$ARCH" APPIMAGE_EXTRACT_AND_RUN=1 "$APPIMAGETOOL" "$APPDIR" "$OUT_APPIMAGE"
chmod +x "$OUT_APPIMAGE"
echo "[OK] AppImage generado: $OUT_APPIMAGE"
