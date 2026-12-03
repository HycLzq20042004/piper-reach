@echo off
setlocal
set "PICK_CHECKPOINT=latest"
if exist "%~dp0evidence\pickplace\recommended-checkpoint.txt" set /p "PICK_CHECKPOINT="<"%~dp0evidence\pickplace\recommended-checkpoint.txt"
call "%~dp0Piper.cmd" isaaclab play --task Isaac-PiPER-PickPlace-v0 --num_envs 1 --checkpoint "%PICK_CHECKPOINT%" --viz newton_gl --real-time physics=newton_mjwarp %*
