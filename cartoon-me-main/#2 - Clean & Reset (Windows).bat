@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo Cleaning Cartoon Me! local environment and caches...

if exist ".venv" (
    echo Removing .venv...
    rmdir /s /q ".venv"
)

for %%D in (.pytest_cache .ruff_cache .mypy_cache build dist htmlcov) do (
    if exist "%%D" rmdir /s /q "%%D"
)

for /d /r %%D in (__pycache__) do (
    if exist "%%D" rmdir /s /q "%%D"
)

del /s /q "*.pyc" "*.pyo" >nul 2>&1

if exist "%TEMP%\cartoon_me_tray" (
    echo Removing temp tray cache...
    rmdir /s /q "%TEMP%\cartoon_me_tray"
)

echo Done! The folder is clean and ready to copy to another PC. Run "#1 - Start App (Windows).bat" to set up and start.
pause
