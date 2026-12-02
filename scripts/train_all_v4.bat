@echo off
REM ============================================================================
REM train_all_v4.bat -- train every model on sd_data_v4 / bbox_data_v4
REM
REM Usage:  .\train_all_v4.bat          (can be launched from any directory)
REM         set RESUME=0 to force re-running steps already marked done
REM
REM Data v4: 348 train / 75 val / 75 test images, 16,214 grains
REM          seed 42, stratified by acquisition family and viability
REM
REM The test split is NEVER touched here. It is only used once, at the very
REM end, by  infer_all_v4.bat  with  SPLIT=test.
REM
REM Estimated total on RTX 4070 SUPER: ~11-13 h including ablations
REM Logs         : ..\logs_v4\*.log
REM Progress     : ..\logs_v4\STATUS.txt
REM Done markers : ..\logs_v4\done\*.done
REM
REM Exit code = number of failed steps, or 99 if the preflight check failed.
REM ============================================================================

setlocal EnableDelayedExpansion
cd /d "%~dp0"

REM ---- python env ------------------------------------------------------------
REM If python lives in a conda env, uncomment and edit the next two lines:
REM call "%USERPROFILE%\miniconda3\Scripts\activate.bat" pollen
REM if errorlevel 1 exit /b 2

set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"

if not defined RESUME set "RESUME=1"

set "LOGDIR=..\logs_v4"
set "DONEDIR=%LOGDIR%\done"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"
if not exist "%DONEDIR%" mkdir "%DONEDIR%"
set "FAILS=0"

set "SD=sd_data_v4"
set "BBOX=..\bbox_data_v4"
set "MODELS=..\models_v4"

echo ============================================================
echo   TRAIN ALL v4
echo   logs: %LOGDIR%
echo ============================================================
call :log "=== TRAIN ALL v4 START ==="

REM ---------------------------------------------------------------- preflight
set "MISSING=0"
call :need "%SD%\train"
call :need "%SD%\val"
call :need "%SD%\test"
call :need "%SD%\gt_reference.csv"
call :need "yolo11n.pt"
call :need "%BBOX%\yolo\dataset.yaml"
call :need "%BBOX%\yolo\images\train"
call :need "%BBOX%\yolo\images\val"
call :need "%BBOX%\coco\train.json"
call :need "%BBOX%\coco\val.json"
call :need "%BBOX%\coco_with_masks\train.json"
call :need "%BBOX%\coco_with_masks\val.json"
call :need "C:\pullen_work\dtt2\retinanet\config.yaml"
call :need "C:\pullen_work\dtt2\fasterr\config.yaml"

REM Ultralytics resolves a relative "path:" against its own global datasets
REM directory, not against the yaml, and a POSIX path written by another
REM environment is meaningless here. Rewrite it to this machine's absolute path
REM BEFORE verification, so verification checks what training will actually use.
python fix_yolo_yaml.py "%BBOX%\yolo\dataset.yaml"
if errorlevel 1 (
    call :log "[ERROR] dataset.yaml is unusable -- YOLO and SAHI cannot run"
    set "MISSING=1"
)

REM the dataset must have passed verification before anything is trained
python verify_dataset_v4.py --clean ..\data_clean_v4 --sd "%SD%" --bbox "%BBOX%" --skip-pixels > "%LOGDIR%\0_verify.log" 2>&1
if errorlevel 1 (
    call :log "[ERROR] dataset verification FAILED -- see %LOGDIR%\0_verify.log"
    set "MISSING=1"
) else (
    call :log "[OK   ] dataset verification passed"
)

python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 3)" >nul 2>&1
set "PYRC=%ERRORLEVEL%"
if "%PYRC%"=="0" (
    call :log "[OK   ] python and CUDA are available"
) else if "%PYRC%"=="3" (
    call :log "[WARN ] torch.cuda.is_available is False -- training would be very slow"
) else (
    call :log "[ERROR] cannot run python or import torch -- check the conda env"
    set "MISSING=1"
)

if "%MISSING%"=="1" (
    call :log "[ABORT] preflight failed -- fix the missing items above and rerun"
    if not defined CHAINED pause
    endlocal & exit /b 99
)
call :log "[OK   ] preflight passed"

REM ---------------------------------------------------------------- 1) UNet4Head
set "CMD=python train_unet3head.py %SD% --out models/unet3head_v4 --epochs 150 --device cuda"
call :run 1_unet3head_v4 "1/7 UNet4Head v4, approx 2.5 h"

REM ---------------------------------------------------------------- 2) YOLO
REM dataset.yaml was already repaired and verified in the preflight above.
REM
REM imgsz MUST be 1024, not 256. Images are ~1195 px and a grain is ~27 px
REM across. At imgsz 256 Ultralytics shrinks every image by 4.7x, so YOLO is
REM asked to detect 5.8 px objects while RetinaNet / FasterRCNN / Mask R-CNN all
REM see them at 23 px. That is not a YOLO result, it is a resolution handicap.
set "CMD=python train_yolo_detect.py --data "%BBOX%\yolo\dataset.yaml" --project "%MODELS%" --name yolo --imgsz 1024 --batch 8 --epochs 150 --model yolo11n.pt"
call :run 2_yolo "2/7 YOLO baseline, approx 45 min"

REM ---------------------------------------------------------------- 3) RetinaNet
set "CMD=python train_detectron2.py --arch retinanet --base-config "C:\pullen_work\dtt2\retinanet\config.yaml" --train-json "%BBOX%\coco\train.json" --train-imgdir "%BBOX%\yolo\images\train" --val-json "%BBOX%\coco\val.json" --val-imgdir "%BBOX%\yolo\images\val" --out "%MODELS%\retinanet" --max-iter 2200"
call :run 3_retinanet "3/7 RetinaNet, approx 2 h"

REM ---------------------------------------------------------------- 4) FasterRCNN
set "CMD=python train_detectron2.py --arch fasterrcnn --base-config "C:\pullen_work\dtt2\fasterr\config.yaml" --train-json "%BBOX%\coco\train.json" --train-imgdir "%BBOX%\yolo\images\train" --val-json "%BBOX%\coco\val.json" --val-imgdir "%BBOX%\yolo\images\val" --out "%MODELS%\fasterrcnn" --max-iter 2200"
call :run 4_fasterrcnn "4/7 FasterRCNN, approx 2 h"

REM ---------------------------------------------------------------- 5) Mask R-CNN
REM batch size, LR and input resolution are pinned to the same values RetinaNet
REM and FasterRCNN get. Without this it inherits the model_zoo defaults
REM (batch 2, short edge 640-800) and trains on 6x fewer images at a smaller
REM grain size, which makes the baseline comparison invalid.
REM If the GPU runs out of memory, drop --ims-per-batch to 8 and rerun.
set "CMD=python train_maskrcnn.py --train-json "%BBOX%\coco_with_masks\train.json" --train-imgdir "%BBOX%\yolo\images\train" --val-json "%BBOX%\coco_with_masks\val.json" --val-imgdir "%BBOX%\yolo\images\val" --out "%MODELS%\maskrcnn" --max-iter 2200 --ims-per-batch 12 --base-lr 0.0001 --min-size 1024 --max-size 1024"
call :run 5_maskrcnn "5/7 Mask R-CNN, approx 30 min"

REM ---------------------------------------------------------------- 6) Ablations
set "CMD=python train_ablation.py %SD% --config no_bd --out models/ablation_v4_no_bd --epochs 150 --device cuda"
call :run 6a_ablation_no_bd "6/7 Ablation no_bd, approx 2 h"

set "CMD=python train_ablation.py %SD% --config no_heat --out models/ablation_v4_no_heat --epochs 150 --device cuda"
call :run 6b_ablation_no_heat "7/7 Ablation no_heat, approx 2 h"

REM ---------------------------------------------------------------- summary
call :log "=== TRAIN ALL v4 FINISHED, failed steps: %FAILS% ==="
echo.
echo ============================================================
echo   TRAINING DONE   failed steps: %FAILS%
echo ============================================================
echo   models\unet3head_v4\train_log.csv
echo   %MODELS%\yolo\results.csv
echo   %MODELS%\retinanet\  %MODELS%\fasterrcnn\  %MODELS%\maskrcnn\
echo   models\ablation_v4_no_bd\  models\ablation_v4_no_heat\
echo   status: %LOGDIR%\STATUS.txt
echo.
echo   Next: .\infer_all_v4.bat        (evaluates on val)
echo.

if not defined CHAINED pause
endlocal & exit /b %FAILS%


REM ============================================================ subroutines ==
:run
REM %1 = log/marker tag, %2 = human label. The command itself must be in %CMD%.
REM
REM The .done marker stores the exact command that succeeded. A step is skipped
REM only if the command is byte-identical to last time; if the command changed
REM -- a new imgsz, a new batch size, a different threshold -- it is re-run
REM automatically. Without this, editing a config and rerunning silently keeps
REM the OLD model, which is how the unfair Mask R-CNN and the 256 px YOLO both
REM survived a "successful" rerun.
set "TAG=%~1"
set "LABEL=%~2"
>"%DONEDIR%\%TAG%.cmd" echo !CMD!
if "%RESUME%"=="1" if exist "%DONEDIR%\%TAG%.done" (
    fc /b "%DONEDIR%\%TAG%.done" "%DONEDIR%\%TAG%.cmd" >nul 2>&1
    if not errorlevel 1 (
        call :log "[SKIP ] %LABEL% -- already done, command unchanged"
        goto :eof
    )
    call :log "[REDO ] %LABEL% -- command changed since the last successful run"
)
call :log "[START] %LABEL%"
%CMD% > "%LOGDIR%\%TAG%.log" 2>&1
set "RC=!ERRORLEVEL!"
REM "if errorlevel 1" is true only for codes >= 1, so a NEGATIVE exit code -- what
REM Windows returns when a process dies on an access violation (-1073741819) or is
REM killed -- was being reported as success. That is how a crashed Faster R-CNN
REM run got an [OK] and a .done marker while writing no output at all.
if not "!RC!"=="0" (
    call :log "[FAIL ] %LABEL% -- exit code !RC! -- see %LOGDIR%\%TAG%.log"
    set /a FAILS+=1
) else (
    copy /y "%DONEDIR%\%TAG%.cmd" "%DONEDIR%\%TAG%.done" >nul
    call :log "[OK   ] %LABEL%"
)
goto :eof

:need
if not exist "%~1" (
    call :log "[ERROR] missing: %~1"
    set "MISSING=1"
)
goto :eof

:log
echo [%DATE% %TIME%] %~1
echo [%DATE% %TIME%] %~1 >> "%LOGDIR%\STATUS.txt"
goto :eof
