@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0open_wearable_review.ps1"
if errorlevel 1 pause
