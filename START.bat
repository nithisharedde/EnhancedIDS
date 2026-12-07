
@echo off
title Enhanced IDS - Updated Application
cd /d "%~dp0"

echo.
echo ==========================================
echo       ENHANCED IDS - CYBERSECURITY
echo ==========================================
echo.

REM Check required files
if not exist ".venv\Scripts\python.exe" goto :novenv
if not exist "backend\main.py" goto :nomain
if not exist "frontend\index.html" goto :nofront
if not exist "ids_artifacts\final_ids_model.keras" goto :noart

REM Set improved model artifacts
set "IDS_ARTIFACTS=%~dp0ids_artifacts"

REM Check port 8000
netstat -ano | findstr ":8000 " | findstr "LISTENING" >nul
if not errorlevel 1 goto :portbusy

echo Using improved model: ids_artifacts
echo Starting updated FastAPI application...
echo.
echo Keep this window open.
echo.

REM Open website after API starts
start "" /min powershell -NoProfile -Command "for($i=0;$i -lt 120;$i++){try{Invoke-WebRequest 'http://127.0.0.1:8000/health' -UseBasicParsing -TimeoutSec 2 | Out-Null; Start-Process 'http://127.0.0.1:8000/'; exit}catch{Start-Sleep 1}}; Write-Host 'API did not respond in time.'"

REM IMPORTANT: Start from project root
".venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

echo.
echo API has stopped.
pause
exit /b 0

:novenv
echo ERROR: Python virtual environment not found.
pause
exit /b 1

:nomain
echo ERROR: backend\main.py not found.
pause
exit /b 1

:nofront
echo ERROR: frontend\index.html not found.
pause
exit /b 1

:noart
echo ERROR: Improved model artifacts not found.
pause
exit /b 1

:portbusy
echo ERROR: Port 8000 is already occupied.
echo.
echo Stop the previously running API before starting again.
echo Press Ctrl+C in its PowerShell window.
pause
exit /b 1
