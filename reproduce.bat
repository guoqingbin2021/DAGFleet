@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv || exit /b 1
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt || exit /b 1
".venv\Scripts\python.exe" -X utf8 -B reproduce.py --replay --workers 24
if errorlevel 1 (
  echo Reproduction failed. Check the messages above.
  pause
  exit /b 1
)
echo Done. Results are in the replayed directory.
pause
