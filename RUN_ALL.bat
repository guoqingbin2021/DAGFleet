@echo off
setlocal
cd /d "%~dp0"
python -B -X utf8 -u run.py --all %*
if errorlevel 1 (
  echo Replay failed. Install requirements.txt in your Python environment and check the message above.
  pause
  exit /b 1
)
pause
