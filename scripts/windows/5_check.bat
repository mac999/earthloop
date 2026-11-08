@echo off
rem ==========================================================================
rem  EarthLoop - Step 5: check the installation on this machine.
rem  Runs the functional test suite (every machine kind and use case through
rem  acquire -> train -> validate -> deploy -> autorun in a temporary workspace,
rem  plus the web API), then a short headless autonomous run per machine.
rem  Results go to runs\check.log. Takes 5-10 minutes.
rem    5_check.bat         quick suite
rem    5_check.bat full    longer episodes
rem ==========================================================================
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0..\.."
if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] Virtual environment not found. Run 1_setup.bat first.
  pause & exit /b 1
)
set "MODE=--quick"
if /i "%~1"=="full" set "MODE="
set PYTHONPATH=%CD%
echo [1/2] functional tests (%MODE%) ...
".venv\Scripts\python.exe" tools\test_all.py %MODE% > runs\check.log 2>&1
set "RC=%ERRORLEVEL%"
findstr /C:"passed" /C:"FAILED" runs\check.log
echo [2/2] headless autonomous run per machine ...
for %%M in (excavator dozer roller) do (
  echo   %%M
  ".venv\Scripts\python.exe" -m earthloop.cli --machine %%M autorun --seconds 60 >> runs\check.log 2>&1
  if errorlevel 1 set "RC=1"
)
if "%RC%"=="0" (echo RESULT: PASS  (details in runs\check.log)) else (echo RESULT: FAIL  (see runs\check.log))
pause
exit /b %RC%
