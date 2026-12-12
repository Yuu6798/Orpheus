@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "UV_PROJECT_ENVIRONMENT=.venv-orpheus"
set "PYTHONUTF8=1"
set "CHECK="
if /I "%~1"=="--check" set "CHECK=--check"
where.exe uv.exe >nul 2>&1
if errorlevel 1 (
    echo Orpheus needs uv 0.13.5 or later. See https://docs.astral.sh/uv/
    echo Install uv, reopen this folder and run Start-Orpheus.cmd again.
    set "RESULT=1"
    goto finish
)
echo Orpheus - setting up the local environment. The first launch needs an internet connection.
uv.exe run --locked --no-dev --extra fx orpheus-start %CHECK%
set "RESULT=%ERRORLEVEL%"
:finish
popd
if not "%RESULT%"=="0" if not defined CHECK pause
exit /b %RESULT%
