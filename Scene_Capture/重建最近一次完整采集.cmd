@echo off
cd /d "%~dp0"
echo This rebuilds saved RGB-D data and does not start the camera.
py -3.11 reconstruct_connected.py
if errorlevel 1 pause
