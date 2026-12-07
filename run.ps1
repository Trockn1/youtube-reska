param(
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 8000,
    [switch]$Reload
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"

Set-Location -Path $PSScriptRoot

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $venvPython)) {
    Write-Host "[ClipPulse] Создание виртуального окружения .venv..." -ForegroundColor Cyan
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3 -m venv .venv
    } elseif (Get-Command python -ErrorAction SilentlyContinue) {
        & python -m venv .venv
    } else {
        Write-Error "Python 3 не найден в PATH. Установите Python 3.10+."
        exit 1
    }

    Write-Host "[ClipPulse] Установка зависимостей из requirements.txt..." -ForegroundColor Cyan
    & $venvPython -m pip install --upgrade pip
    & $venvPython -m pip install -r requirements.txt
}

# NVIDIA GPU detected but CUDA libraries for Whisper missing -> install once (fast speech recognition)
$cublasDir = Join-Path $PSScriptRoot ".venv\Lib\site-packages\nvidia\cublas"
if ((Get-Command nvidia-smi -ErrorAction SilentlyContinue) -and -not (Test-Path $cublasDir)) {
    Write-Host "[ClipPulse] Найдена видеокарта NVIDIA — устанавливаем CUDA-библиотеки для быстрого Whisper (~1.3 ГБ, один раз)..." -ForegroundColor Cyan
    & $venvPython -m pip install -r requirements-gpu.txt
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ClipPulse] Не удалось установить CUDA-библиотеки — Whisper будет работать на процессоре." -ForegroundColor Yellow
    }
}

# Stop any previous ClipPulse uvicorn process occupying the target port
$existing = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($existing) {
    foreach ($conn in $existing) {
        $proc = Get-Process -Id $conn.OwningProcess -ErrorAction SilentlyContinue
        if ($proc -and $proc.ProcessName -like "python*") {
            Write-Host "[ClipPulse] Останавливаем предыдущий экземпляр (PID $($proc.Id)) на порту $Port..." -ForegroundColor Yellow
            Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
            Start-Sleep -Milliseconds 400
        }
    }
}

$uvicornArgs = @("-m", "uvicorn", "backend.main:app", "--host", $HostAddr, "--port", "$Port", "--timeout-graceful-shutdown", "3")
if ($Reload) {
    $uvicornArgs += "--reload"
}

Write-Host ""
Write-Host "[ClipPulse] Сервер запускается на http://${HostAddr}:${Port}" -ForegroundColor Green
Write-Host "[ClipPulse] Нажмите Ctrl+C для остановки." -ForegroundColor DarkGray
Write-Host ""

& $venvPython @uvicornArgs
