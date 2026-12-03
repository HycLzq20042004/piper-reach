@echo off
setlocal
set "PICK_CHECKPOINT=latest"
if exist "%~dp0evidence\pickplace\recommended-checkpoint.txt" set /p "PICK_CHECKPOINT="<"%~dp0evidence\pickplace\recommended-checkpoint.txt"
call "%~dp0Piper.cmd" python scripts/evaluate_pick_place.py --checkpoint "%PICK_CHECKPOINT%" --num_envs 64 --batches 4 --output evaluation-rerun.json %*
