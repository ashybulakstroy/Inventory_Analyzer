@echo off
cd /d "%~dp0"
for /f "usebackq tokens=1,* delims==" %%A in (".env") do set "%%A=%%B"
:: Stop any existing server on this port
for /f "tokens=5" %%P in ('netstat -ano ^| findstr ":%PORT%" ^| findstr "LISTENING"') do taskkill /F /PID %%P >nul 2>&1
timeout /t 1 /nobreak >nul
:: Create logs directory
if not exist "logs" mkdir "logs"
:: Start server with logs
.venv\Scripts\python -m uvicorn app.main:app --host %HOST% --port %PORT% --reload --reload-delay 5 > logs\server.log 2>&1