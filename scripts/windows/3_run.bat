@echo off
rem ==========================================================================
rem  EarthLoop Earthwork Closed-Loop Simulator - Step 3: start the web control screen
rem  Opens http://127.0.0.1:8800 in the default browser.
rem  Close this window (or press Ctrl+C) to stop the server.
rem ==========================================================================
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0..\.."
if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] Virtual environment not found. Run 1_setup.bat first.
  pause & exit /b 1
)
start "" "http://127.0.0.1:8800"
".venv\Scripts\python.exe" run.py serve --port 8800 %*
pause
