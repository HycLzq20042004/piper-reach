@echo off
call "%~dp0Piper.cmd" python scripts/test_three_cameras.py --steps 540 --viz none %*
