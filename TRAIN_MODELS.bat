@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" train_models.py %*
) else (
  python train_models.py %*
)
pause
