@echo off
cd /d "%~dp0"
".venv-reconstruction\Scripts\python.exe" -X utf8 -B online_connected\refine_saved_room.py --open-result %*
if errorlevel 1 (
  pause
  exit /b 1
)
