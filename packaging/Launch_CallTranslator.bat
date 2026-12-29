@echo off
setlocal

set "RAW_DIR=%~dp0"
if "%RAW_DIR:~-1%"=="\" (
    set "SCRIPT_DIR=%RAW_DIR:~0,-1%"
) else (
    set "SCRIPT_DIR=%RAW_DIR%"
)

set "APP_EXE=%SCRIPT_DIR%\app\CallTranslator.exe"
if exist "%APP_EXE%" goto :portable_launch

for %%I in ("%SCRIPT_DIR%\..") do set "REPO_ROOT=%%~fI"
set "PYTHONW_EXE=%REPO_ROOT%\.venv\Scripts\pythonw.exe"
set "PYTHON_EXE=%REPO_ROOT%\.venv\Scripts\python.exe"
set "APP_PY=%REPO_ROOT%\app.py"

if not exist "%APP_PY%" (
    echo [Error] Cannot find app\CallTranslator.exe or app.py at: "%SCRIPT_DIR%"
    pause
    exit /b 1
)

cd /d "%REPO_ROOT%"
if exist "%PYTHONW_EXE%" (
    if "%~1"=="" (
        start "CallTranslator" "%PYTHONW_EXE%" "%APP_PY%"
        exit /b 0
    )
    "%PYTHON_EXE%" "%APP_PY%" %*
    exit /b %errorlevel%
)

if exist "%PYTHON_EXE%" (
    "%PYTHON_EXE%" "%APP_PY%" %*
    exit /b %errorlevel%
)

echo [Error] Virtual environment (.venv) not found at: "%REPO_ROOT%\.venv"
pause
exit /b 1

:portable_launch
set "PORTABLE_ROOT=%SCRIPT_DIR%"
set "CALL_TRANSLATOR_PORTABLE_ROOT=%PORTABLE_ROOT%"
set "CALL_TRANSLATOR_STRICT_PORTABLE=1"
set "PENDING_JSON=%PORTABLE_ROOT%\data\update_pending.json"
set "APPLY_PS1=%PORTABLE_ROOT%\cache\update\apply_update.ps1"

if exist "%APPLY_PS1%" (
    if exist "%PORTABLE_ROOT%\app_next" (
        powershell -NoProfile -ExecutionPolicy Bypass -File "%APPLY_PS1%" -PortableRoot "%PORTABLE_ROOT%"
    ) else if exist "%PORTABLE_ROOT%\app_bak" (
        if exist "%PENDING_JSON%" (
            powershell -NoProfile -ExecutionPolicy Bypass -File "%APPLY_PS1%" -PortableRoot "%PORTABLE_ROOT%"
        )
    )
)

if not exist "%PORTABLE_ROOT%\app_bak" goto :after_verify
if not exist "%PENDING_JSON%" goto :after_verify
powershell -NoProfile -Command "$ErrorActionPreference='SilentlyContinue'; $s = Get-Content -LiteralPath $env:PENDING_JSON -Raw | ConvertFrom-Json; if ($s.status -eq 'swapped') { exit 10 } else { exit 0 }"
if %errorlevel% neq 10 goto :after_verify
"%APP_EXE%" --verify-startup
if %errorlevel% equ 0 goto :after_verify
if exist "%APPLY_PS1%" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%APPLY_PS1%" -PortableRoot "%PORTABLE_ROOT%" -Rollback
)
:after_verify

cd /d "%PORTABLE_ROOT%\app"
if "%~1"=="" (
    start "CallTranslator" /D "%PORTABLE_ROOT%\app" "%APP_EXE%"
    exit /b 0
)

"%APP_EXE%" %*
exit /b %errorlevel%
