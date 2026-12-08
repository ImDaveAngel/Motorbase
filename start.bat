@echo off
cd /d "%~dp0"
title Motorbase
if not exist venv (
  echo Setting up for the first time...
  py -3 -m venv venv
)
rem Use the venv's own Python directly (activate.bat still pointed at the old Desktop copy).
echo Checking add-ons (the first time this downloads the AI upscaler - several GB, please be patient)...
venv\Scripts\python -m pip install -q -r requirements.txt
echo.
echo Starting Motorbase at http://localhost:5000
echo (close this window to stop it)
if /i not "%~1"=="restart" start "" http://localhost:5000
rem Exit code 3 = Motorbase updated itself and opened a new window, so this one closes. Keep this on ONE line.
venv\Scripts\python app.py & if errorlevel 3 exit
pause
