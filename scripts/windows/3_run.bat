@echo off
rem ==========================================================================
rem  EarthLoop Earthwork Closed-Loop Simulator - Step 3: start the web control screen
rem  Opens http://127.0.0.1:8800 in the default browser.
rem  Optional first argument: machine kind (excavator, dozer, roller), e.g.  3_run.bat dozer
rem  Other arguments are passed through, e.g.  3_run.bat roller --set plan.task=compact_static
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
set "MACHINE="
if exist "machines\%~1.json" ( set "MACHINE=--machine %~1" & shift )
start "" "http://127.0.0.1:8800"
".venv\Scripts\python.exe" run.py %MACHINE% serve --port 8800 %1 %2 %3 %4 %5 %6 %7 %8 %9
pause
