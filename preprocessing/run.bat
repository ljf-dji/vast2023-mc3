@echo off
chcp 65001 >nul
cd /d "%~dp0\.."
echo.
echo ============================================
echo   VAST 2023 MC3 — 数据预处理
echo ============================================
echo.

REM 自动检测 Python 路径
set PYTHON_EXE=
for %%p in (
    "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    "C:\Python311\python.exe"
    "C:\Python312\python.exe"
) do (
    if exist %%p if "%PYTHON_EXE%"=="" set PYTHON_EXE=%%p
)

REM 回退到 PATH 中的 python
if "%PYTHON_EXE%"=="" set PYTHON_EXE=python

echo Using Python: %PYTHON_EXE%
echo.
%PYTHON_EXE% -m preprocessing.main
pause
