@echo off
call "%~dp0Piper.cmd" python scripts\stop_playback.py
if errorlevel 1 pause
