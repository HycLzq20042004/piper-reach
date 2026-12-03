@echo off
call "%~dp0Piper.cmd" isaaclab train --task Isaac-PiPER-PickPlace-v0 --num_envs 256 --viz none physics=newton_mjwarp %*
