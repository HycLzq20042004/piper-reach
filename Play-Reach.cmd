@echo off
call "%~dp0Piper.cmd" isaaclab play --task Isaac-PiPER-Reach-v0 --num_envs 1 --checkpoint latest --viz newton_gl --real-time physics=newton_mjwarp
if errorlevel 1 pause
