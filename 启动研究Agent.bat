@echo off
chcp 65001
set PYTHONUTF8=1
cd /d "%~dp0"
python launch_ui.py
if errorlevel 1 py launch_ui.py
pause
