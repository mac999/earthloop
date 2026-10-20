@echo off
rem ==========================================================================
rem  EarthLoop Earthwork Closed-Loop Simulator - Step 1: install
rem  Creates a Python virtual environment (.venv) in the project folder and
rem  installs the dependencies (numpy, flask, matplotlib).
rem ==========================================================================
setlocal
chcp 65001 >nul
cd /d "%~dp0..\.."

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY ( where python >nul 2>nul && set "PY=python" )
if not defined PY (
  echo [ERROR] Python 3.10+ was not found.
  echo         Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
  pause & exit /b 1
)

%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)"
if errorlevel 1 (
  echo [ERROR] Python 3.10 or newer is required.
  %PY% --version
  pause & exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo [1/2] Creating virtual environment .venv ...
  %PY% -m venv .venv || ( echo [ERROR] venv creation failed & pause & exit /b 1 )
)

echo [2/2] Installing packages ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt matplotlib
if errorlevel 1 ( echo [ERROR] pip install failed & pause & exit /b 1 )

echo.
echo Done. Next: run 2_get_data.bat (optional) and then 3_run.bat
pause
