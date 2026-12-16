@echo off
chcp 65001 >nul
setlocal
title AI_Eyes Camera
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0启动摄像头.ps1" %*
if errorlevel 1 pause
endlocal
