@echo off
rem ChessVisionAuto launcher. ASCII only - see the note in download.bat.
setlocal EnableExtensions
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" goto :noenv
if not exist "engine\stockfish.exe" goto :noengine

if not exist ".cache\tmp" mkdir ".cache\tmp"
set "PYTHONPATH="
set "TMP=%CD%\.cache\tmp"
set "TEMP=%CD%\.cache\tmp"
set "QT_ENABLE_HIGHDPI_SCALING=0"
set "QT_LOGGING_RULES=qt.qpa.window=false"

".venv\Scripts\python.exe" "app\main.py"
if errorlevel 1 goto :crashed
exit /b 0

:noenv
echo [ERROR] Runtime is not installed yet.
echo         Run download.bat first - it checks the environment, installs
echo         dependencies and downloads Stockfish.
echo.
pause
exit /b 1

:noengine
echo [ERROR] Stockfish is missing: engine\stockfish.exe
echo         Run download.bat to download and verify it.
echo.
pause
exit /b 1

:crashed
echo.
echo The program exited with an error, see the messages above.
echo.
pause
exit /b 1
