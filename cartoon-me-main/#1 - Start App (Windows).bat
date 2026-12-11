@echo off
setlocal EnableExtensions
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto :check_deps

set "PY_CMD="
for %%V in (3.13 3.12 3.11 3.10) do (
    if not defined PY_CMD (
        py -%%V --version >nul 2>&1
        if not errorlevel 1 set "PY_CMD=py -%%V"
    )
)
if not defined PY_CMD (
    where python >nul 2>&1
    if not errorlevel 1 set "PY_CMD=python"
)
if not defined PY_CMD (
    echo Python 3.10-3.13 was not found. Please install Python 3.10-3.13 and try again.
    pause
    exit /b 1
)

echo Creating virtual environment in .venv using %PY_CMD%...
%PY_CMD% -m venv .venv
if errorlevel 1 (
    echo Failed to create virtual environment.
    pause
    exit /b 1
)

:check_deps
".venv\Scripts\python.exe" -c "import streamlit, cv2, numpy, PIL, pytest" >nul 2>&1
if errorlevel 1 (
    echo Installing requirements into .venv...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Failed to install dependencies. Check your Python version and internet connection.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" -m streamlit run app.py
if errorlevel 1 pause
