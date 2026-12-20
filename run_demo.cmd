@echo off
setlocal
cd /d "%~dp0"
set YOLO_OFFLINE=true
set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
set "PY=%~dp0.interview\Scripts\python.exe"
if not exist "%PY%" set "PY=%USERPROFILE%\anaconda3\envs\garbage\python.exe"
if not exist "%PY%" set "PY=python"
if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
"%PY%" -m streamlit run main.py --server.address 127.0.0.1
