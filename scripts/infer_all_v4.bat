@echo off
REM ============================================================================
REM infer_all_v4.bat -- run every v4 model on one split and rebuild the tables
REM
REM Usage:  .\infer_all_v4.bat                 run on val   (development)
REM         .\infer_all_v4.bat test            FINAL run, once
REM         set RESUME=0 to force re-running steps already marked done
REM
REM Pass the split as an ARGUMENT. "set SPLIT=test" works in cmd but not in
REM PowerShell, where it fails silently and the script runs on val instead.
REM
REM Defaults to val on purpose. The test split is the held-out set: touching it
REM more than once turns it into a second validation set and the numbers stop
REM meaning anything. Run it with SPLIT=test only when every decision is frozen.
REM
REM Estimated total: ~40-60 min, Cellpose is the slowest step.
REM Exit code = number of failed steps.
REM ============================================================================

setlocal EnableDelayedExpansion
cd /d "%~dp0"

REM ---- python env ------------------------------------------------------------
REM call "%USERPROFILE%\miniconda3\Scripts\activate.bat" pollen
REM if errorlevel 1 exit /b 2

set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"

if not defined RESUME set "RESUME=1"

REM The split can be given as the first argument OR as the SPLIT environment
REM variable. The argument wins, because "set SPLIT=test" does NOT create an
REM environment variable in PowerShell -- there, set is an alias for
REM Set-Variable, so cmd.exe never sees it and this script silently ran on val.
REM   cmd         :  infer_all_v4.bat test        or  set SPLIT=test  ^&  ...
REM   PowerShell  :  .\infer_all_v4.bat test      or  $env:SPLIT="test"; ...
if not "%~1"=="" set "SPLIT=%~1"
if not defined SPLIT set "SPLIT=val"

if /I not "%SPLIT%"=="val" if /I not "%SPLIT%"=="test" if /I not "%SPLIT%"=="train" (
    echo [ERROR] SPLIT must be val, test or train -- got "%SPLIT%"
    endlocal & exit /b 2
)

set "LOGDIR=..\logs_v4"
set "DONEDIR=%LOGDIR%\done_infer_%SPLIT%"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"
if not exist "%DONEDIR%" mkdir "%DONEDIR%"
set "FAILS=0"

set "SD=sd_data_v4"
set "BBOX=..\bbox_data_v4"
set "MODELS=..\models_v4"
set "IMG=%SD%\%SPLIT%\images"
set "MASK=%SD%\%SPLIT%\masks"
set "BIMG=%BBOX%\yolo\images\%SPLIT%"
set "E=..\eval_v4_%SPLIT%"

REM ---- decode thresholds -----------------------------------------------------
REM Selected on v4 val by leave-one-out, minimising MEAN ABSOLUTE COUNTING ERROR
REM (loo_eval_unet3head.py --metric mae). heat=0.45 dist=6 won 65 of 75 folds.
REM
REM MAE is the right selection criterion here, not the old "overall" average of
REM three percentage errors: an image holds 0-5 non-viable grains, so missing one
REM is a 20-100% error and a few sparse images dominated the choice. Optimising
REM MAE instead moved the operating point from under-counting to unbiased:
REM
REM                       MAE    F1      bias    FP    FN
REM   heat 0.48 dist 10   2.55   0.9587  -1.72    31   160
REM   heat 0.45 dist  6   2.05   0.9676  -0.05    75    79
REM
REM and that is the difference between tying YOLO and beating it (p = 0.041).
REM Every UNet-based step below uses the SAME values so the ablation compares
REM architectures, not operating points.
if not defined HEAT set "HEAT=0.45"
if not defined DIST set "DIST=6"
call :log "decode thresholds: heat=%HEAT% min-dist=%DIST%"

echo ============================================================
echo   INFER ALL v4   split = %SPLIT%
echo ============================================================
if /I "%SPLIT%"=="val" echo   (development split -- pass "test" as an argument for the final run)
if /I "%SPLIT%"=="test" (
    echo.
    echo   [!] You are about to consume the HELD-OUT TEST SET.
    echo   [!] Every model and threshold must already be frozen.
    echo.
    if not defined CHAINED (
        choice /C YN /M "Continue"
        if errorlevel 2 endlocal ^& exit /b 0
    )
)
call :log "=== INFER ALL v4 START, split=%SPLIT% ==="

REM ---------------------------------------------------------------- preflight
set "MISSING=0"
call :need "%IMG%"
call :need "%MASK%"
call :need "%BIMG%"
call :need "%SD%\gt_reference.csv"
call :need "models\unet3head_v4\weights_best.pt"
call :need "%MODELS%\yolo\weights\best.pt"
call :need "%MODELS%\retinanet\model_best.pth"
call :need "%MODELS%\fasterrcnn\model_best.pth"
call :need "%MODELS%\maskrcnn\model_best.pth"
call :need "models\ablation_v4_no_bd\weights_best.pt"
call :need "models\ablation_v4_no_heat\weights_best.pt"

if "%MISSING%"=="1" (
    call :log "[WARN ] some model weights are missing -- those steps will fail, continuing anyway"
)

REM ---------------------------------------------------------------- 1) UNet4Head
set "CMD=python infer_unet3head.py %IMG% --model models/unet3head_v4 --out %E%_unet --gt-dir %MASK% --classify head4 --heat-thresh %HEAT% --min-dist %DIST% --device cuda"
call :run i1_unet "1/11 UNet4Head v4, heat=%HEAT% dist=%DIST%"

REM ---------------------------------------------------------------- 2) LOO thresholds
REM --metric mae must match the criterion the frozen HEAT/DIST above came from,
REM otherwise the "unbiased" LOO row reports a different operating point than
REM the one actually deployed.
REM LOO threshold selection only makes sense on the development split. On test
REM the thresholds are already frozen, so running it there would be tuning on
REM the held-out data.
set "LOOCOUNTS="
if /I "%SPLIT%"=="val" (
    set "CMD=python loo_eval_unet3head.py %SD% --split %SPLIT% --model models/unet3head_v4 --device cuda --metric mae --out %E%_unet_loo"
    call :run i2_unet_loo "2/11 UNet4Head v4 LOO threshold selection"
    set "LOOCOUNTS=--counts "UNet4Head_v4_LOO=eval_v4_%SPLIT%_unet_loo/counts.csv""
) else (
    call :log "[SKIP ] 2/11 LOO threshold selection -- development only, thresholds are frozen for %SPLIT%"
)

REM ---------------------------------------------------------------- 3) YOLO
REM imgsz must match training (1024), otherwise inference sees a different
REM grain size than the weights were fitted to.
set "CMD=python infer_yolo_detect.py --weights "%MODELS%\yolo\weights\best.pt" --img-dir %BIMG% --out %E%_yolo --conf 0.25 --imgsz 1024"
call :run i3_yolo "3/11 YOLO"

REM ---------------------------------------------------------------- 4) SAHI
REM slice 512 fed to the model at 512 = no magnification, so a grain stays
REM ~27 px, close to the ~23 px YOLO was trained on. Leaving image-size at
REM Ultralytics' 640 default magnified every slice and produced 2,557 FPs.
set "CMD=python infer_sahi.py --model "%MODELS%\yolo\weights\best.pt" --img-dir %BIMG% --out %E%_sahi --conf 0.25 --slice-size 512 --image-size 512 --overlap 0.2"
call :run i4_sahi "4/11 SAHI"

REM Detectron2 truncates at TEST.DETECTIONS_PER_IMAGE = 100 by default. Three
REM val images hold more than 100 grains (max 171), so all three detectors were
REM being cut off at exactly 100 on the densest images. --max-det 300 removes a
REM config artefact that was making the baselines look worse than they are.
REM ---------------------------------------------------------------- 5) RetinaNet
set "CMD=python infer_detectron2.py --arch retinanet --config "%MODELS%\retinanet\config.yaml" --weights "%MODELS%\retinanet\model_best.pth" --img-dir %BIMG% --out %E%_retina --conf 0.5 --max-det 300"
call :run i5_retina "5/11 RetinaNet"

REM ---------------------------------------------------------------- 6) FasterRCNN
set "CMD=python infer_detectron2.py --arch fasterrcnn --config "%MODELS%\fasterrcnn\config.yaml" --weights "%MODELS%\fasterrcnn\model_best.pth" --img-dir %BIMG% --out %E%_faster --conf 0.5 --max-det 300"
call :run i6_faster "6/11 FasterRCNN"

REM ---------------------------------------------------------------- 7) Mask R-CNN
set "CMD=python infer_maskrcnn.py --config "%MODELS%\maskrcnn\config.yaml" --weights "%MODELS%\maskrcnn\model_best.pth" --img-dir %BIMG% --out %E%_maskrcnn --conf 0.5 --max-det 300"
call :run i7_maskrcnn "7/11 Mask R-CNN"

REM ---------------------------------------------------------------- 8) Cellpose
set "CMD=python infer_cellpose.py %IMG% --model cpsam --diameter 27 --gt-dir %MASK% --device cuda --out %E%_cellpose"
call :run i8_cellpose "8/11 Cellpose cpsam, slowest, 15-30 min"

REM ---------------------------------------------------------------- 9-11) Ablations
set "CMD=python infer_ablation.py %IMG% --model models/ablation_v4_no_bd --out %E%_ab_no_bd --gt-dir %MASK% --heat-thresh %HEAT% --min-dist %DIST% --device cuda"
call :run i9_ab_no_bd "9/11 Ablation no_bd"

set "CMD=python infer_ablation.py %IMG% --model models/ablation_v4_no_heat --out %E%_ab_no_heat --gt-dir %MASK% --heat-thresh %HEAT% --min-dist %DIST% --device cuda"
call :run i10_ab_no_heat "10/11 Ablation no_heat"

set "CMD=python infer_unet3head.py %IMG% --model models/unet3head_v4 --out %E%_ab_no_cls --gt-dir %MASK% --classify color --heat-thresh %HEAT% --min-dist %DIST% --device cuda"
call :run i11_ab_no_cls "11/11 Ablation no_cls, full model plus color rule"

REM ---------------------------------------------------------------- tables
REM Tables are always rebuilt, they are cheap and depend on every step above.
set "RESUME=0"
set "CMD=python recompute_vs_current_gt.py --gt %SD%/gt_reference.csv --split %SPLIT% --no-defaults --base .. --counts "UNet4Head_v4=eval_v4_%SPLIT%_unet/counts.csv" !LOOCOUNTS! --counts "YOLO=eval_v4_%SPLIT%_yolo/counts.csv" --counts "SAHI=eval_v4_%SPLIT%_sahi/counts.csv" --counts "RetinaNet=eval_v4_%SPLIT%_retina/counts.csv" --counts "FasterRCNN=eval_v4_%SPLIT%_faster/counts.csv" --counts "MaskRCNN=eval_v4_%SPLIT%_maskrcnn/counts.csv" --counts "Cellpose=eval_v4_%SPLIT%_cellpose/counts.csv" --out ..\comparison_v4_%SPLIT%"
call :run t1_comparison "Table 1, model comparison"
type "%LOGDIR%\t1_comparison.log"

set "CMD=python recompute_vs_current_gt.py --gt %SD%/gt_reference.csv --split %SPLIT% --no-defaults --base .. --counts "full=eval_v4_%SPLIT%_unet/counts.csv" --counts "no_boundary=eval_v4_%SPLIT%_ab_no_bd/counts.csv" --counts "no_heat=eval_v4_%SPLIT%_ab_no_heat/counts.csv" --counts "no_cls=eval_v4_%SPLIT%_ab_no_cls/counts.csv" --out ..\ablation_v4_%SPLIT%"
call :run t2_ablation "Table 2, ablation"
type "%LOGDIR%\t2_ablation.log"

REM ---------------------------------------------------------------- summary
call :log "=== INFER ALL v4 FINISHED, split=%SPLIT%, failed steps: %FAILS% ==="
echo.
echo ============================================================
echo   INFERENCE DONE   split=%SPLIT%   failed steps: %FAILS%
echo ============================================================
echo   Model comparison : ..\comparison_v4_%SPLIT%\model_comparison.csv
echo   Ablation table   : ..\ablation_v4_%SPLIT%\model_comparison.csv
echo   All logs         : %LOGDIR%
echo   Status           : %LOGDIR%\STATUS.txt
echo.
if /I "%SPLIT%"=="val" echo   [!] Test split NOT touched -- reserved for the final run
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
    call :log "[WARN ] missing: %~1"
    set "MISSING=1"
)
goto :eof

:log
echo [%DATE% %TIME%] %~1
echo [%DATE% %TIME%] %~1 >> "%LOGDIR%\STATUS.txt"
goto :eof
