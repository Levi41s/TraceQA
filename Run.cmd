@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" python -m venv .venv
if not exist "%PY%" goto fail
"%PY%" -c "import dotenv,pymupdf,openai,numpy" 2>nul
if errorlevel 1 (
  "%PY%" -m pip install --disable-pip-version-check --no-cache-dir -r requirements.txt
  if errorlevel 1 goto fail
)
"%PY%" app.py
if errorlevel 1 goto fail
exit /b 0
:fail
echo Check Python 3.11 and the messages above.
pause
exit /b 1
