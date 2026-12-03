@echo off
call "%~dp0Piper.cmd" python scripts/run_dual_ball.py --num_envs 4 --trials 16 --output evaluation-latest.json %*
