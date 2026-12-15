@echo off
chcp 65001
set PYTHONUTF8=1
cd /d "%~dp0"
python -m pytest -q
if errorlevel 1 py -m pytest -q
pause
