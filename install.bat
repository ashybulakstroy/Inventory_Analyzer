@echo off
cd /d "%~dp0"
py -3.14 -m venv .venv || exit /b 1
.venv\Scripts\python -m pip install --upgrade pip || exit /b 1
.venv\Scripts\python -m pip install --upgrade -r requirements.txt || exit /b 1
.venv\Scripts\python -m pip freeze > requirements.lock.txt
.venv\Scripts\python -m pytest -q
pause
