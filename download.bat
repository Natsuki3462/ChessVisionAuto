@echo off
rem ChessVisionAuto installer launcher.
rem Keep this file ASCII-only: cmd.exe parses .bat in the OEM codepage and
rem non-ASCII text here breaks the parser on some locales. All Chinese text
rem lives in tools/setup/index.html instead.
setlocal EnableExtensions
rem Console at UTF-8 so the installer's Chinese log lines are readable.
chcp 65001 >nul 2>nul
cd /d "%~dp0"
set "PYTHONPATH="
set "PYTHONIOENCODING=utf-8"
set "PY="

set "MODE=--webui"
if /i "%~1"=="--cli" set "MODE=--cli"

echo ============================================
echo  ChessVisionAuto - setup / repair
echo ============================================
echo.

call :find_python
if defined PY goto :launch

echo Python 3.10+ not found, trying to install it...
call :install_python
call :find_python
if not defined PY goto :nopython

:launch
echo Using Python: %PY%
echo Starting installer (%MODE%)...
echo.
%PY% "tools\setup\setup.py" %MODE%
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" goto :failed
exit /b 0

:failed
echo.
echo Installer exited with code %CODE%.
echo You can run this file again - finished steps are skipped.
echo.
pause
exit /b %CODE%

:nopython
echo.
echo [ERROR] Still no usable Python.
echo         Install Python 3.10+ manually (tick "Add python.exe to PATH"):
echo         https://www.python.org/downloads/
echo.
pause
exit /b 1

rem ---------------------------------------------------------------- helpers

:find_python
set "PY="
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul
if not errorlevel 1 set "PY=py -3"
if defined PY exit /b 0
python -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul
if not errorlevel 1 set "PY=python"
if defined PY exit /b 0
rem Fresh silent installs are not on PATH yet; check the usual places.
if exist "%LocalAppData%\Programs\Python\Python312\python.exe" set "PY=%LocalAppData%\Programs\Python\Python312\python.exe"
if defined PY exit /b 0
if exist "%LocalAppData%\Programs\Python\Python311\python.exe" set "PY=%LocalAppData%\Programs\Python\Python311\python.exe"
exit /b 0

:install_python
where winget >nul 2>nul
if errorlevel 1 goto :python_download
echo [1/2] winget install Python 3.12 ...
winget install --id Python.Python.3.12 -e --silent --accept-package-agreements --accept-source-agreements
if not errorlevel 1 exit /b 0
echo winget failed, falling back to the official installer.

:python_download
set "INSTALLER=%TEMP%\cva-python-3.12.8-amd64.exe"
if exist "%INSTALLER%" del /q "%INSTALLER%"
echo [2/2] downloading Python 3.12.8 ...
where curl >nul 2>nul
if errorlevel 1 goto :python_download_ps
curl -L --fail --retry 3 --connect-timeout 20 -o "%INSTALLER%" "https://www.python.org/ftp/python/3.12.8/python-3.12.8-amd64.exe"
if exist "%INSTALLER%" goto :python_run
curl -L --fail --retry 3 --connect-timeout 20 -o "%INSTALLER%" "https://mirrors.huaweicloud.com/python/3.12.8/python-3.12.8-amd64.exe"
goto :python_run

:python_download_ps
powershell -NoProfile -Command "try { Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.12.8/python-3.12.8-amd64.exe' -OutFile '%INSTALLER%' -UseBasicParsing } catch { Invoke-WebRequest -Uri 'https://mirrors.huaweicloud.com/python/3.12.8/python-3.12.8-amd64.exe' -OutFile '%INSTALLER%' -UseBasicParsing }"

:python_run
if not exist "%INSTALLER%" exit /b 0
echo Installing Python silently (current user, no admin needed)...
start /wait "" "%INSTALLER%" /quiet InstallAllUsers=0 PrependPath=1 Include_launcher=1 Include_test=0
del /q "%INSTALLER%" >nul 2>nul
exit /b 0
