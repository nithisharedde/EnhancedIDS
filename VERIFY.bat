
@echo off
title Enhanced IDS - Verify New Model
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo Could not find .venv folder.
    pause
    exit /b 1
)

call ".venv\Scripts\activate.bat"

set "IDS_ARTIFACTS=%~dp0ids_artifacts"

if not exist "%IDS_ARTIFACTS%" (
    echo Could not find ids_artifacts folder.
    pause
    exit /b 1
)

echo Using NEW model: %IDS_ARTIFACTS%
echo.
echo Drag your KDDTest CSV file into this window, then press Enter.
set /p "CSV=CSV path: "

cd backend
python verify_model.py "%CSV%"

echo.
pause
