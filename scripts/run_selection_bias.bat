@echo off
REM ---------------------------------------------------------------------------
REM run_selection_bias.bat -- review item 3.6, the selection-bias check.
REM
REM WHAT IT ANSWERS
REM   The paper says the 523 crops were picked by annotation effort and not by
REM   image quality, then admits it cannot rule out that easier material was
REM   annotated first, because the unannotated images have no counts. They have
REM   no counts, but the detector can supply predicted ones.
REM
REM   Dataset\CROP_IMAGE_POLLEN holds 398 crops already rectified to the same
REM   1 mm square as the corpus. Exactly 49 were annotated, so 349 differ from
REM   the annotated ones in one respect only: nobody annotated them.
REM
REM WHAT TO EXPECT
REM   About a thousand images through YOLOv11n three times, so a few minutes on
REM   the 4070. It writes ..\stats_v24\selection_bias.csv and .png.
REM
REM   Read the second and third rows of the table before the first. The
REM   detector trained on annotated crops, so if it scores the ones it trained
REM   on very differently from the ones it did not, the test cannot separate
REM   selection bias from memorisation and the result is inconclusive.
REM
REM   Double-click, or:  run_selection_bias.bat   /   .\run_selection_bias.bat
REM   Unattended:        run_selection_bias.bat /nopause
REM ---------------------------------------------------------------------------
setlocal
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8

echo Running the selection-bias check over all three seeds...
echo.
python selection_bias_v24.py --seed all
if errorlevel 1 goto :failed

echo.
echo ---------------------------------------------------------------------------
echo   done. Results in ..\stats_v24\
echo ---------------------------------------------------------------------------
if /i not "%~1"=="/nopause" pause
endlocal
exit /b 0

:failed
echo.
echo [FAILED] the script stopped. Common causes:
echo   - ultralytics not installed in this environment
echo   - detector weights missing under ..\models_v4\ or ..\models_seeds_v4\
echo   - Dataset\CROP_IMAGE_POLLEN not reachable at ..\..\main\Dataset\
if /i not "%~1"=="/nopause" pause
endlocal
exit /b 1
