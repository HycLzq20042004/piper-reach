@echo off
call "%~dp0Piper.cmd" python scripts\evaluate.py
if errorlevel 1 pause
