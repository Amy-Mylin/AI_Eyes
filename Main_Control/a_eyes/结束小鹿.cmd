@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Open-AEyes.ps1" -End
if errorlevel 1 pause
