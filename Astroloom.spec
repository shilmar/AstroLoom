# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_all, collect_data_files

datas = [
    ('locales', 'locales'),
    ('core/data', 'core/data'),
    ('core/icc_profiles', 'core/icc_profiles'),
    ('gui/assets', 'gui/assets'),
    ('config.default.json', '.'),
    ('presets', 'presets'),
]
binaries = []
hiddenimports = []

tmp_ret = collect_all('onnxruntime')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]

# Solo los códecs de imagecodecs usados por AstroLoom (lz4 en buffer_cache) y tifffile/DNG
_KEPT_IMAGECODECS_SUBMODULES = [
    'imagecodecs',
    'imagecodecs.imagecodecs',
    'imagecodecs._imagecodecs',
    'imagecodecs.typing',
    'imagecodecs._shared',
    'imagecodecs._shared_cython',
    'imagecodecs._numpy',
    'imagecodecs._imcd',
    'imagecodecs._lz4',
    'imagecodecs._zlib',
    'imagecodecs._deflate',
    'imagecodecs._zstd',
    'imagecodecs._lzma',
    'imagecodecs._jpeg',
    'imagecodecs._ljpeg',
    'imagecodecs._png',
    'imagecodecs._webp',
    'imagecodecs._ccitt',
    'imagecodecs._jpeg2k',
    'imagecodecs._lerc',
    'imagecodecs._jpegxr',
]
datas += collect_data_files('imagecodecs')
hiddenimports += _KEPT_IMAGECODECS_SUBMODULES

tmp_ret = collect_all('rawpy')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]

# astroloom_rs es obligatorio: fallar explícitamente si no está instalado en el entorno de build
tmp_ret = collect_all('astroloom_rs')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]


a = Analysis(
    ['run_app.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'scipy',
        'numba',
        'llvmlite',
        'torch',
        'cupy',
        'astropy',
        'tkinter',
        'test',
        'matplotlib',
        'pytest',
        'PIL._imagingcms',
        'PySide6.QtNetwork',
        'PySide6.QtQml',
        'PySide6.QtQuick',
        'PySide6.QtQuickWidgets',
        'PySide6.Qt3DCore',
        'PySide6.Qt3DRender',
        'PySide6.QtSql',
        'PySide6.QtTest',
        'PySide6.QtPdf',
        'PySide6.QtPdfWidgets',
        'PySide6.QtMultimedia',
        'PySide6.QtMultimediaWidgets',
        'PySide6.QtBluetooth',
        'PySide6.QtPositioning',
        'PySide6.QtSensors',
        'PySide6.QtSerialPort',
        'PySide6.QtWebChannel',
        'PySide6.QtWebEngineWidgets',
        'PySide6.QtWebEngineCore',
    ],
    excludedimports=[
        'scipy',
        'matplotlib',
        'pytest',
        'numba',
        'llvmlite',
        'torch',
        'cupy',
        'astropy',
        'PIL._imagingcms',
    ],
    noarchive=False,
    optimize=0,
)

# Excluir plugins C++ de Qt6 no usados (y sus DLLs arrastradas) más traducciones ajenas a ES/EN
_EXCLUDED_QT6_LIBS = (
    'qt6quick',
    'qt6qml',
    'qt6network',
    'qt6pdf',
    'qt6virtualkeyboard',
)
_EXCLUDED_QT6_PLUGINS = (
    'qtvirtualkeyboardplugin.',
    'qpdf.',
    'qtuiotouchplugin.',
)
_KEPT_QT_TRANSLATIONS = {'qtbase_es.qm', 'qtbase_en.qm', 'qt_es.qm', 'qt_en.qm'}


def _keep_pyside6_entry(entry):
    norm = entry[0].replace('\\', '/').lower()
    if norm.endswith('.bak'):
        return False
    parts = norm.split('/')
    if parts[0] != 'pyside6':
        return True
    if len(parts) >= 2 and parts[1] == 'qml':
        return False
    if len(parts) >= 3 and parts[1] == 'translations':
        return parts[-1] in _KEPT_QT_TRANSLATIONS
    name = parts[-1]
    stem = name[3:] if name.startswith('lib') else name
    if stem.startswith(_EXCLUDED_QT6_LIBS):
        return False
    if 'plugins/' in norm and stem.startswith(_EXCLUDED_QT6_PLUGINS):
        return False
    return True


a.binaries = [e for e in a.binaries if _keep_pyside6_entry(e)]
a.datas = [e for e in a.datas if _keep_pyside6_entry(e)]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='AstroLoom',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name='AstroLoom',
)
