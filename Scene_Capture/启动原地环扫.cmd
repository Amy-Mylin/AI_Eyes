@echo off
chcp 65001 >nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0启动连续三维扫描.ps1" -StandingSweep
if errorlevel 1 pause
