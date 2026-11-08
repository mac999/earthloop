@echo off
rem ==========================================================================
rem  EarthLoop Earthwork Closed-Loop Simulator - optional: headless check of the default
rem  model. Runs 120 s of autonomous work without the browser and prints residual
rem  reduction, conformance, task completion and inference latency.
rem  Optional first argument: machine kind, e.g.  4_autorun_headless.bat dozer
rem ==========================================================================
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0..\.."
set "MACHINE="
if exist "machines\%~1.json" ( set "MACHINE=--machine %~1" & shift )
".venv\Scripts\python.exe" -m earthloop.cli %MACHINE% autorun --seconds 120
pause
