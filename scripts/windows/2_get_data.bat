@echo off
rem ==========================================================================
rem  EarthLoop Earthwork Closed-Loop Simulator - Step 2: get the raw collected data
rem
rem  The raw telemetry (runs\raw) and training datasets (runs\datasets) are
rem  shipped separately as  EarthLoop_data.zip  (about 140 MB).
rem
rem  This script looks for the data in this order:
rem    1) a path given as the first argument:   2_get_data.bat D:\dl\EarthLoop_data.zip
rem    2) EarthLoop_data.zip in the project folder
rem    3) EarthLoop_data.zip in %USERPROFILE%\Downloads
rem    4) a URL in the DATA_URL variable (set below or in the environment);
rem       the file is downloaded with curl.exe (built into Windows 10/11)
rem  If none is found it offers to REGENERATE the data with the simulator
rem  (acquire -> compress -> transfer -> dataset). Regenerated data follows the
rem  same pipeline but is not byte-identical to the shipped set.
rem
rem  After extracting, bundles (runs\bundles, runs\center) are rebuilt from
rem  the raw files, so the whole field -> control-center path is available.
rem ==========================================================================
setlocal EnableDelayedExpansion
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0..\.."

rem Put a direct-download link here if you host the data zip yourself
rem (e.g. a shared drive, GitHub release asset or internal web server).
if not defined DATA_URL set "DATA_URL="

set "PYEXE=.venv\Scripts\python.exe"
if not exist "%PYEXE%" (
  echo [ERROR] Virtual environment not found. Run 1_setup.bat first.
  pause & exit /b 1
)

set "ZIP="
if not "%~1"=="" if exist "%~1" set "ZIP=%~f1"
if not defined ZIP if exist "EarthLoop_data.zip" set "ZIP=%CD%\EarthLoop_data.zip"
if not defined ZIP if exist "%USERPROFILE%\Downloads\EarthLoop_data.zip" set "ZIP=%USERPROFILE%\Downloads\EarthLoop_data.zip"

if not defined ZIP if defined DATA_URL (
  echo Downloading data from %DATA_URL% ...
  curl.exe -L --fail -o "EarthLoop_data.zip" "%DATA_URL%"
  if errorlevel 1 ( echo [ERROR] download failed & pause & exit /b 1 )
  set "ZIP=%CD%\EarthLoop_data.zip"
)

if defined ZIP (
  echo Extracting "!ZIP!" ...
  powershell -NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -LiteralPath '!ZIP!' -DestinationPath '.' -Force"
  if errorlevel 1 ( echo [ERROR] extraction failed & pause & exit /b 1 )
  goto rebuild
)

echo.
echo EarthLoop_data.zip was not found and DATA_URL is empty.
choice /C YN /M "Regenerate the raw data with the simulator now (about 10-20 min)"
if errorlevel 2 ( echo Skipped. The app still runs with the shipped models. & pause & exit /b 0 )
"%PYEXE%" -m earthloop.cli acquire --episodes 8 --seconds 120 || goto fail
"%PYEXE%" -m earthloop.cli --set simulation.scenario.randomize=true acquire --episodes 8 --seconds 120 || goto fail

:rebuild
echo Rebuilding compressed bundles and the control-center inbox ...
"%PYEXE%" -m earthloop.cli compress || goto fail
"%PYEXE%" -m earthloop.cli transfer || goto fail
if not exist "runs\datasets\*.npz" ( "%PYEXE%" -m earthloop.cli dataset || goto fail )
"%PYEXE%" -m earthloop.cli info
echo.
echo Done. Next: 3_run.bat
pause
exit /b 0

:fail
echo [ERROR] a pipeline step failed - see the messages above.
pause
exit /b 1
