@echo off
setlocal
cd /d "%~dp0"

echo [1/4] Verificando entorno virtual...
if not exist ".venv\Scripts\activate.bat" (
    echo Creando entorno virtual .venv...
    python -m venv .venv
    if errorlevel 1 goto :error
)
call .venv\Scripts\activate.bat
if errorlevel 1 goto :error

echo [2/4] Instalando dependencias...
python -m pip install --upgrade pip
if errorlevel 1 goto :error
pip install -r requirements.txt maturin pyinstaller
if errorlevel 1 goto :error

echo [3/4] Compilando motor Rust (astroloom_rs)...
pushd astroloom_rs
maturin develop --release
set "BUILD_ERR=%ERRORLEVEL%"
popd
if not "%BUILD_ERR%"=="0" goto :error

echo [4/4] Empaquetando AstroLoom con PyInstaller...
pyinstaller --clean Astroloom.spec
if errorlevel 1 goto :error

if exist "presets" (
    echo Copiando presets del revelador a dist\AstroLoom\presets...
    xcopy /E /I /Y "presets" "dist\AstroLoom\presets" >nul
)

echo.
echo Compilacion completada. Ejecutable disponible en dist\AstroLoom\AstroLoom.exe
pause
exit /b 0

:error
echo.
echo [ERROR] La compilacion fallo. Revisa los mensajes anteriores.
pause
exit /b 1