@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not defined DAGFLEET_V11_PYTHON set "DAGFLEET_V11_PYTHON=python"
if "%~1"=="" (
    "%DAGFLEET_V11_PYTHON%" -B -X utf8 run.py --replay
) else (
    "%DAGFLEET_V11_PYTHON%" -B -X utf8 run.py %*
)
set "result=%ERRORLEVEL%"
popd
if "%~1"=="" if not "%DAGFLEET_NO_PAUSE%"=="1" pause
exit /b %result%
