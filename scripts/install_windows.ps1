<#
.SYNOPSIS
    Windows setup & packaging bootstrapper for Auto Video Editing AI (V1.0).
.DESCRIPTION
    Verifies uv, Python, FFmpeg, NVIDIA GPU, and DaVinci Resolve Studio paths,
    installs all project dependencies via `uv sync`, runs environment validation,
    and optionally creates a Desktop shortcut to Launch_AutoVideoEditingAI_Studio.bat.
#>
param(
    [switch]$CreateDesktopShortcut,
    [switch]$IncludeDev
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

Write-Host "=== Auto Video Editing AI (V1.0) — Windows Setup ===" -ForegroundColor Cyan
Write-Host "Repository Root : $RepoRoot"

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "[!] 'uv' not found. Installing via official Astral installer..." -ForegroundColor Yellow
    irm https://astral.sh/uv/install.ps1 | iex
}

Write-Host "[1/4] Syncing Python 3.12 virtual environment via uv..." -ForegroundColor Green
if ($IncludeDev) {
    uv sync --extra dev
} else {
    uv sync
}

Write-Host "[2/4] Verifying hardware, FFmpeg, GPU, Ollama & DaVinci Resolve paths..." -ForegroundColor Green
uv run python main.py check-env

Write-Host "[3/4] Checking local Meme & SFX asset index..." -ForegroundColor Green
uv run python main.py index-assets

if ($CreateDesktopShortcut) {
    Write-Host "[4/4] Creating Desktop shortcut..." -ForegroundColor Green
    $Desktop = [Environment]::GetFolderPath("Desktop")
    $ShortcutPath = Join-Path $Desktop "Auto Video Editing AI Studio.lnk"
    $WshShell = New-Object -ComObject WScript.Shell
    $Shortcut = $WshShell.CreateShortcut($ShortcutPath)
    $Shortcut.TargetPath = Join-Path $RepoRoot "Launch_AutoVideoEditingAI_Studio.bat"
    $Shortcut.WorkingDirectory = $RepoRoot
    $Shortcut.Description = "Launch Auto Video Editing AI Studio (Local Web UI)"
    $Shortcut.Save()
    Write-Host "Shortcut created: $ShortcutPath" -ForegroundColor Cyan
} else {
    Write-Host "[4/4] Skipping Desktop shortcut (pass -CreateDesktopShortcut to create one)." -ForegroundColor DarkGray
}

Write-Host ""
Write-Host "Setup complete! Double-click Launch_AutoVideoEditingAI_Studio.bat or run:" -ForegroundColor Cyan
Write-Host "  uv run python main.py serve" -ForegroundColor White
