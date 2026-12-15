@echo off
chcp 65001
set PYTHONUTF8=1
cd /d "%~dp0"
python main.py --config configs/research_protocol_v1.yaml --all
if errorlevel 1 py main.py --config configs/research_protocol_v1.yaml --all
pause
