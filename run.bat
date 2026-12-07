@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
cd /d "%~dp0"

set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"

if not exist ".venv\Scripts\python.exe" (
    echo [ClipPulse] Создание виртуального окружения .venv...
    where py >nul 2>&1
    if %errorlevel%==0 (
        py -3 -m venv .venv
    ) else (
        python -m venv .venv
    )
    if errorlevel 1 (
        echo [Ошибка] Python 3 не найден. Установите Python 3.10+ и добавьте в PATH.
        pause
        exit /b 1
    )
    echo [ClipPulse] Установка зависимостей из requirements.txt...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [Ошибка] Не удалось установить зависимости.
        pause
        exit /b 1
    )
)

where nvidia-smi >nul 2>&1
if %errorlevel%==0 (
    if not exist ".venv\Lib\site-packages\nvidia\cublas" (
        echo [ClipPulse] Найдена видеокарта NVIDIA — устанавливаем CUDA-библиотеки для быстрого Whisper ^(~1.3 ГБ, один раз^)...
        ".venv\Scripts\python.exe" -m pip install -r requirements-gpu.txt
    )
)

set "HOST=127.0.0.1"
set "PORT=8000"
if not "%~1"=="" set "PORT=%~1"

echo.
echo [ClipPulse] Запуск сервера на http://%HOST%:%PORT% ...
echo [ClipPulse] Нажмите Ctrl+C для остановки.
echo.
".venv\Scripts\python.exe" -m uvicorn backend.main:app --host %HOST% --port %PORT% --timeout-graceful-shutdown 3
endlocal
