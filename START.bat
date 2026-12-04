@echo off
title Enhanced IDS - API
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" goto :novenv
if not exist "backend\main.py" goto :nomain

call ".venv\Scripts\activate.bat"

REM Absolute path, so it works no matter which folder uvicorn starts in
set "IDS_ARTIFACTS=%~dp0artifacts"
if not exist "%IDS_ARTIFACTS%" set "IDS_ARTIFACTS=%~dp0backend\artifacts"
if not exist "%IDS_ARTIFACTS%" goto :noart

REM Is port 8000 already in use?
netstat -ano | findstr ":8000 " | findstr "LISTENING" >nul
if not errorlevel 1 goto :portbusy

REM Find the web page
set "PAGE="
for %%P in ("%~dp0frontend\index.html" "%~dp0index.html" "%~dp0backend\index.html" "%~dp0public\index.html" "%~dp0static\index.html" "%~dp0web\index.html") do if not defined PAGE if exist "%%~P" set "PAGE=%%~P"

echo Artifacts folder: %IDS_ARTIFACTS%
echo Starting the Enhanced IDS API. Loading the model can take 10-30 seconds...
echo Keep this window open while you use the page. Close it to stop the API.
echo.

if not defined PAGE goto :nopage
set "IDS_PAGE=%PAGE%"
echo The page will open automatically once the API is ready.
start "" /min powershell -NoProfile -Command "for($i=0;$i -lt 120;$i++){try{Invoke-WebRequest 'http://127.0.0.1:8000/docs' -UseBasicParsing -TimeoutSec 2|Out-Null;break}catch{Start-Sleep 1}}; $q=[char]34; try{Start-Process msedge -ArgumentList ($q+$env:IDS_PAGE+$q)}catch{Start-Process $env:IDS_PAGE}"
goto :run

:nopage
echo NOTE: index.html was not found. The API will still start. Open your index.html manually.

:run
echo.
cd backend
python -m uvicorn main:app --host 127.0.0.1 --port 8000

echo.
echo The API has stopped. Scroll up for any error message.
pause
exit /b 0

:novenv
echo Could not find the .venv folder. Put START.bat in the project folder, next to "backend" and ".venv".
pause
exit /b 1

:nomain
echo Could not find backend\main.py.
pause
exit /b 1

:noart
echo Could not find the artifacts folder (checked "artifacts" and "backend\artifacts").
pause
exit /b 1

:portbusy
echo Port 8000 is already in use. An old API window is probably still open.
echo Close it, or restart your PC, then run START.bat again.
pause
exit /b 1
