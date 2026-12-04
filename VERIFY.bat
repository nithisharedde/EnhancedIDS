@echo off
title Enhanced IDS - Verify model
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
  echo Could not find the .venv folder. Put VERIFY.bat in the project folder, next to "backend" and ".venv".
  pause
  exit /b 1
)

call ".venv\Scripts\activate.bat"
set IDS_ARTIFACTS=artifacts

echo Drag your KDDTest CSV file into this window, then press Enter.
set /p CSV=CSV path: 
echo.

cd backend
python verify_model.py %CSV%

echo.
pause
