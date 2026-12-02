@echo off
REM Re-measure the later-session robustness result with every method given the
REM same leave-one-out calibration. CPU only: it re-thresholds cached
REM detections, so it needs no GPU and no retraining.
REM Writes ..\stats_v25\old_vs_new_calibrated.csv and paired_newsession.csv
cd /d "%~dp0"
python robustness_newsession_v25.py --boot 5000
pause
