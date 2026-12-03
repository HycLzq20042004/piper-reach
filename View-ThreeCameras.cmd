@echo off
call "%~dp0Piper.cmd" python scripts/test_three_cameras.py --live --viz newton_gl --capture-hz 10 --real-time %*
