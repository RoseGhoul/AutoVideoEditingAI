@echo off
setlocal
title Auto Video Editing AI Studio (V1.0)
cd /d "%~dp0"

set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%LOCALAPPDATA%\Programs\Ollama;%PATH%"

echo ============================================================
echo   Auto Video Editing AI Studio - V1.0 (Local-First)
echo ============================================================
echo.

REM Auto-start local Ollama server if installed and not already running
where ollama >nul 2>nul
if %errorlevel% equ 0 (
    tasklist /FI "IMAGENAME eq ollama.exe" 2>nul | find /I "ollama.exe" >nul
    if errorlevel 1 (
        echo Starting local Ollama server in background...
        start "" /B ollama serve >nul 2>nul
        timeout /t 2 /nobreak >nul
    )
)

echo Launching local Studio UI at http://127.0.0.1:8765 ...
echo Close this window or press Ctrl+C to stop the server.
echo.

if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" main.py serve --host 127.0.0.1 --port 8765
    goto :done
)

where uv >nul 2>nul
if %errorlevel% equ 0 (
    uv run python main.py serve --host 127.0.0.1 --port 8765
    goto :done
)

echo [ERROR] Neither .venv\Scripts\python.exe nor 'uv' was found.
echo Run scripts\install_windows.ps1 first or install uv from https://docs.astral.sh/uv/
pause
exit /b 1

:done
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Studio server exited with code %errorlevel%.
    pause
)
endlocal
