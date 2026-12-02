@echo off
REM ============================================================================
REM prepare_data_v4.bat -- rebuild every dataset format from data_circle_all
REM
REM Usage:  .\prepare_data_v4.bat
REM         set FRESH=1 to rebuild from scratch instead of resuming
REM
REM Source of truth : ..\data_circle_all   (circle annotations, LabelMe)
REM Split           : 70 / 15 / 15, random_state=42, stratified
REM
REM Produces
REM   ..\data_clean_v4    canonical images + annotations + splits.csv
REM   sd_data_v4          UNet4Head / ablations   (instance + class masks)
REM   ..\bbox_data_v4     YOLO, COCO, COCO+masks  (detectors)
REM   ..\qc_v4            visual QC sheets for a human to eyeball
REM
REM Exit code = number of failed steps.
REM ============================================================================

setlocal EnableDelayedExpansion
cd /d "%~dp0"

set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"

set "RAW=..\data_circle_all"
set "CLEAN=..\data_clean_v4"
set "SD=sd_data_v4"
set "BBOX=..\bbox_data_v4"
set "LOGDIR=..\logs_v4"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"
set "FAILS=0"

set "RESUMEFLAG="
if "%FRESH%"=="1" set "RESUMEFLAG=--no-resume"

echo ============================================================
echo   PREPARE DATA v4
echo ============================================================

if not exist "%RAW%" (
    echo [ERROR] missing raw folder: %RAW%
    if not defined CHAINED pause
    endlocal & exit /b 99
)

REM ---------------------------------------------------------------- 1) clean
echo.
echo [1/4] Cleaning and splitting  (label fixes, 4x downscale, seed 42)
python build_clean_v4.py "%RAW%" --out "%CLEAN%" --seed 42 --ratios 0.70,0.15,0.15 %RESUMEFLAG% > "%LOGDIR%\d1_clean.log" 2>&1
if errorlevel 1 (
    echo       FAILED -- see %LOGDIR%\d1_clean.log
    set /a FAILS+=1
    goto :done
)
type "%LOGDIR%\d1_clean.log"

REM --------------------------------------------------------------- 2) export
echo.
echo [2/4] Exporting sd_data_v4 / bbox_data_v4
python export_formats_v4.py "%CLEAN%" --sd-out "%SD%" --bbox-out "%BBOX%" %RESUMEFLAG% > "%LOGDIR%\d2_export.log" 2>&1
if errorlevel 1 (
    echo       FAILED -- see %LOGDIR%\d2_export.log
    set /a FAILS+=1
    goto :done
)
type "%LOGDIR%\d2_export.log"

REM --------------------------------------------------------------- 3) verify
echo.
echo [3/4] Verifying  (89 checks -- this is the gate before training)
python verify_dataset_v4.py --clean "%CLEAN%" --sd "%SD%" --bbox "%BBOX%" > "%LOGDIR%\d3_verify.log" 2>&1
set "VRC=%ERRORLEVEL%"
type "%LOGDIR%\d3_verify.log"
if not "%VRC%"=="0" (
    echo.
    echo   [STOP] verification FAILED -- do not train on this data
    set /a FAILS+=1
    goto :done
)

REM ------------------------------------------------------------------- 4) QC
echo.
echo [4/4] Rendering visual QC sheets
python qc_visual_v4.py --clean "%CLEAN%" --sd "%SD%" --out "..\qc_v4" --per-family 2 > "%LOGDIR%\d4_qc.log" 2>&1
if errorlevel 1 (
    echo       FAILED -- see %LOGDIR%\d4_qc.log
    set /a FAILS+=1
)

:done
echo.
echo ============================================================
echo   DATA PREPARATION DONE   failed steps: %FAILS%
echo ============================================================
echo   canonical : %CLEAN%
echo   masks     : %SD%
echo   boxes     : %BBOX%
echo   QC sheets : ..\qc_v4\QC_SHEET_*.jpg   ^<-- open these and look
echo   logs      : %LOGDIR%
echo.
if "%FAILS%"=="0" echo   Next: .\train_all_v4.bat
echo.

if not defined CHAINED pause
endlocal & exit /b %FAILS%
