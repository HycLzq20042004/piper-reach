@echo off
call "%~dp0Piper.cmd" isaaclab train --task Isaac-PiPER-Reach-v0 --num_envs 512 --viz newton_gl --max_visible_envs 4 physics=newton_mjwarp
if errorlevel 1 pause
