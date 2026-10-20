@echo off
rem ==========================================================================
rem  EarthLoop Earthwork Closed-Loop Simulator - optional: headless check of the default
rem  model (sp_ft). Runs 120 s of autonomous digging without the browser and
rem  prints residual reduction, conformance, cut volume and inference latency.
rem ==========================================================================
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0..\.."
".venv\Scripts\python.exe" -m earthloop.cli autorun --seconds 120
pause
