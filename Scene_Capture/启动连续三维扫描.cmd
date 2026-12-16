@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0启动连续三维扫描.ps1"
if errorlevel 1 pause
