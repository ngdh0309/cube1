@echo off
setlocal enabledelayedexpansion
title Rubik's Cube 3D Tracker Starter

cd /d "%~dp0"
cls
echo ===================================================
echo     Rubik's Cube 3D Tracker Starter
echo ===================================================
echo.
echo [INFO] Python Virtual Environment: C:\Users\PC-001\.venv_cube
echo.

:: Check virtual environment existence
if not exist "C:\Users\PC-001\.venv_cube\Scripts\python.exe" (
    echo [ERROR] Virtual environment python.exe not found at:
    echo         C:\Users\PC-001\.venv_cube\Scripts\python.exe
    echo         Please install virtualenv first.
    goto ERROR_EXIT
)

:: Prompt for Camera Index or use default
echo [CAMERA SELECTION]
echo Default camera index is 4 (config default).
echo To use another index (e.g. 0, 1, 2, 3), type it below.
echo Otherwise, press [ENTER] to use default (4).
echo.
set /p CAM_INDEX="Select Camera Index [4]: "
if "%CAM_INDEX%"=="" set CAM_INDEX=4

echo.
echo [INFO] Running orchestrator.py with camera index %CAM_INDEX%...
echo.

"C:\Users\PC-001\.venv_cube\Scripts\python.exe" orchestrator.py %CAM_INDEX%
if %errorlevel% neq 0 (
    echo.
    echo [CRITICAL ERROR] Python script exited with code %errorlevel%.
    goto ERROR_EXIT
)

echo.
echo [SUCCESS] Tracker finished successfully.
pause
exit

:ERROR_EXIT
echo.
echo [FAIL] Execution terminated with error.
pause
exit
