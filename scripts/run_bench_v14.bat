@echo off
REM ---------------------------------------------------------------------------
REM run_bench_v14.bat
REM
REM Measure how long the system takes per image, for Section V of the paper.
REM
REM A system paper has to state throughput, and the number has to include every
REM stage the lab waits for -- not just the detector's forward pass. This times
REM detection, re-scoring, merging and thresholding separately and reports the
REM sum, so the paper can say what fraction is GPU and what is post-processing.
REM
REM Three guards on the timing itself, all in bench_speed_v14.py:
REM   the first 10 images are discarded, because early CUDA calls pay for
REM   context creation and cudnn autotuning and would make the system look
REM   several times slower than it is;
REM   every stage boundary calls torch.cuda.synchronize, because CUDA is
REM   asynchronous and without it the clock stops when work is QUEUED, which
REM   would make the detector look almost free;
REM   the median is reported next to the mean and the 5th/95th percentiles, so
REM   one stalled image is visible rather than averaged away.
REM
REM Runs twice: a quick single pass, then three passes for the number that goes
REM in the paper. The second run is what to quote.
REM
REM   Double-click, or:  run_bench_v14.bat        /  .\run_bench_v14.bat
REM   Unattended:        run_bench_v14.bat /nopause
REM
REM Writes ..\stats_v14\speed.csv and run_bench_v14.log. A few minutes.
REM ---------------------------------------------------------------------------
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set LOG=%~dp0run_bench_v14.log

echo Running. Output is printed at the end and saved to:
echo   %LOG%
echo.

call :main > "%LOG%" 2>&1
set RC=%ERRORLEVEL%

type "%LOG%"
echo.
echo ---------------------------------------------------------------------------
if "%RC%"=="0" echo FINISHED. Quote the SECOND run (3 passes) in the paper.
if not "%RC%"=="0" echo FAILED with code %RC%. Log: %LOG%
echo ---------------------------------------------------------------------------
if /i not "%~1"=="/nopause" pause
exit /b %RC%


REM ===========================================================================
:main
REM ===========================================================================
echo ==========================================================================
echo  environment
echo ==========================================================================
echo Working directory: %CD%
python --version
if errorlevel 1 echo [ERROR] python is not on PATH in this shell
if errorlevel 1 exit /b 1

python -c "import torch; print('  torch', torch.__version__, '| cuda', torch.cuda.is_available()); print('  device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU ONLY - the paper cannot quote this')"
if errorlevel 1 echo [ERROR] torch is not importable
if errorlevel 1 exit /b 1

echo.
echo ==========================================================================
echo  preflight
echo ==========================================================================
set MISSING=0
call :need "..\models_v4\yolo\weights\best.pt"
call :need "..\bbox_data_v4\yolo\images\test"
call :need "..\eval_conf_v4_s42_val_yolo\dets.json"
call :need "..\eval_conf_v4_s42_test_yolo\dets.json"
if not "%MISSING%"=="0" echo [ERROR] %MISSING% required inputs are missing
if not "%MISSING%"=="0" exit /b 1
echo   all inputs present

echo.
echo ==========================================================================
echo  run 1 of 2   single pass, a quick look
echo ==========================================================================
python bench_speed_v14.py --repeats 1
if errorlevel 1 exit /b 1

echo.
echo ==========================================================================
echo  run 2 of 2   three passes, THIS is the number for the paper
echo ==========================================================================
python bench_speed_v14.py --repeats 3 --with-baselines
if errorlevel 1 exit /b 1

echo.
echo Done. Send Claude the second table and the device name.
exit /b 0


REM ---------------------------------------------------------------------------
:need
if exist "%~1" exit /b 0
echo   [MISSING] %~1
set /a MISSING+=1
exit /b 0
