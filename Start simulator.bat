@echo off
title Room Twin Simulator
cd /d "%~dp0"
if "%~1"=="--kaggle" goto kaggle
if not exist "local-gpu\.venv\Scripts\python.exe" goto kaggle
"local-gpu\.venv\Scripts\python.exe" helper\room_helper.py
pause
exit /b
:kaggle
if exist ".venv\Scripts\python.exe" goto install
echo First start: setting up. This takes a minute or two.
py -3 -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>nul && py -3 -m venv .venv
if exist ".venv\Scripts\python.exe" goto install
python -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>nul && python -m venv .venv
if exist ".venv\Scripts\python.exe" goto install
echo.
echo Python 3.11 or newer was not found. Install it from https://www.python.org/downloads/
echo Tick "Add python.exe to PATH" in the installer, then double-click this file again.
pause
exit /b 1
:install
".venv\Scripts\python.exe" -c "import kaggle.cli" >nul 2>nul && goto run
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --no-cache-dir -r helper\requirements.txt
if errorlevel 1 (
  echo.
  echo The Kaggle tool could not be installed. Check your internet connection and try again.
  pause
  exit /b 1
)
:run
".venv\Scripts\python.exe" helper\room_helper.py %*
pause
