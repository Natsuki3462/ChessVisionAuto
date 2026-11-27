@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONPATH="

echo ============================================
echo  ChessVisionAuto - 训练器安装（一次性）
echo ============================================
echo.

set "PY="
where py >nul 2>nul
if not errorlevel 1 set "PY=py -3"
if not defined PY (
    where python >nul 2>nul
    if not errorlevel 1 set "PY=python"
)

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import torch, numpy, PIL, onnx" >nul 2>nul
    if not errorlevel 1 (
        echo 训练器已就绪，无需重装。
        goto :done
    )
    echo 发现已存在的 .venv，但依赖不完整，继续补装...
    goto :deps
)

if not defined PY (
    echo [错误] 没找到 Python。请先安装 Python 3.10+ 并勾选 "Add to PATH"。
    pause
    exit /b 1
)

echo [1/3] 创建独立虚拟环境 .venv ...
%PY% -m venv .venv
if errorlevel 1 goto :fail

:deps
echo [2/3] 安装 torch（CPU 版，约 200MB）...
".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto :fail

echo [3/3] 安装 numpy / pillow / onnx ...
".venv\Scripts\python.exe" -m pip install numpy pillow onnx
if errorlevel 1 goto :fail

:done
echo.
echo 完成。现在可以在软件的「样式标定」里右键样式，选「训练此样式…」。
echo 想彻底清理：直接删掉本文件夹（trainer）即可，不写注册表、不落 C 盘。
echo.
pause
exit /b 0

:fail
echo.
echo [失败] 上面有报错。可以把本文件夹整个删掉重来。
pause
exit /b 1
