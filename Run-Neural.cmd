@echo off
setlocal
cd /d "%~dp0"
set "PY=.neural-venv\Scripts\python.exe"
if not exist "%PY%" set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" goto fail
"%PY%" -B -u start_neural.py %*
if errorlevel 1 goto fail
exit /b 0
:fail
echo Please check the messages above and see README.md for the Python 3.11 setup.
pause
exit /b 1
