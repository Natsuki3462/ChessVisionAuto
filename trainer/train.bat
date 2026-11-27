@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONPATH="

if not exist ".venv\Scripts\python.exe" (
    echo [错误] 训练器还没安装，请先运行 install.bat
    pause
    exit /b 1
)

if "%~1"=="" (
    echo 用法: train.bat ..\profiles\你的样式名
    echo.
    echo 现有样式：
    for /d %%D in ("..\profiles\*") do echo   %%~nxD
    pause
    exit /b 1
)

".venv\Scripts\python.exe" "train_cnn.py" "%~1" %2 %3 %4 %5
echo.
pause
