@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
set "UV_PROJECT_ENVIRONMENT=.venv-orpheus"
set "PYTHONUTF8=1"
set "CHECK="
if /I "%~1"=="--check" set "CHECK=--check"
set "UV_BINARY="
for %%U in (uv.exe) do set "UV_BINARY=%%~$PATH:U"
if not defined UV_BINARY goto missing
set "RESULT=1"
if not exist "pyproject.toml" goto setup
if not exist "uv.lock" goto setup
echo Orpheus - setting up the local environment. The first launch needs an internet connection.
"%UV_BINARY%" sync --locked --inexact --no-dev --extra fx
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" goto setup
".venv-orpheus\Scripts\python.exe" -I -X utf8 -m mv_pipeline.start %CHECK%
set "RESULT=%ERRORLEVEL%"
if "%RESULT%"=="0" goto finish
echo [ORP-03] Could not start Orpheus. Check Python, Tk and FFmpeg.
goto help
:missing
set "RESULT=1"
echo [ORP-01] Orpheus needs uv 0.13.5 or later in PATH. https://docs.astral.sh/uv/
goto help
:setup
echo [ORP-02] Could not prepare the environment. Check the extracted files, uv, network and permissions.
:help
echo See Windows-Help.html in this folder for instructions in Japanese.
if not defined CHECK if exist "Windows-Help.html" start "" "Windows-Help.html"
:finish
popd
if not "%RESULT%"=="0" if not defined CHECK pause
exit /b %RESULT%
