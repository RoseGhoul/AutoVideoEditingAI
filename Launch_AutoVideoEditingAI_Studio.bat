@echo off
setlocal
title Auto Video Editing AI Studio (V1.0)
cd /d "%~dp0"

echo ============================================================
echo   Auto Video Editing AI Studio — V1.0 (Local-First)
echo ============================================================
echo.

where uv >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] 'uv' was not found on PATH.
    echo Run scripts\install_windows.ps1 first or install uv from https://docs.astral.sh/uv/
    pause
    exit /b 1
)

echo Launching local Studio UI at http://127.0.0.1:8765 ...
echo Close this window or press Ctrl+C to stop the server.
echo.
uv run python main.py serve --host 127.0.0.1 --port 8765
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Studio server exited with code %errorlevel%.
    pause
)
endlocal
