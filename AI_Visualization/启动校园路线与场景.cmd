@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" -Campus
if errorlevel 1 (
  pause
  exit /b 1
)
