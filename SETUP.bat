@echo off
cd /d "%~dp0"
python -m venv .venv
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
if exist frontend\dist\index.html goto done
cd frontend
call npm.cmd ci
if errorlevel 1 goto fail
call npm.cmd run build
if errorlevel 1 goto fail
:done
echo Setup complete. Run START.bat and open http://127.0.0.1:8000
pause
exit /b 0
:fail
echo Setup failed. Read the error above before continuing.
pause
exit /b 1
