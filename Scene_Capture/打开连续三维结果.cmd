@echo off
cd /d "%~dp0"
py -3.11 open_connected_result.py
if errorlevel 1 pause
