@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
set "CHECK="
if /I "%~1"=="--check" set "CHECK=--check"
set "RESULT=1"
if not exist "prepare.py" goto setup
if not exist "uv.toml" goto setup
set "ENV_PY=.venv-orpheus\Scripts\python.exe"
if exist ".venv-orpheus\.ready" goto ready
echo Preparing Orpheus in this folder. The first launch needs an internet connection.
if defined ORPHEUS_PYTHON goto installed
set "UV_BINARY="
for %%U in (uv.exe) do set "UV_BINARY=%%~$PATH:U"
if defined UV_BINARY goto uv
for %%P in (python.exe) do set "ORPHEUS_PYTHON=%%~$PATH:P"
if /I "%ORPHEUS_PYTHON%"=="%LOCALAPPDATA%\Microsoft\WindowsApps\python.exe" goto missing
:installed
if not defined ORPHEUS_PYTHON goto missing
if not exist "%ORPHEUS_PYTHON%" goto missing
"%ORPHEUS_PYTHON%" -I -X utf8 prepare.py
goto prepared
:uv
"%UV_BINARY%" --config-file uv.toml run --no-project --python ">=3.11,<3.14" python -I -X utf8 prepare.py --uv "%UV_BINARY%"
:prepared
if errorlevel 1 goto setup
:ready
if not exist "%ENV_PY%" goto setup
"%ENV_PY%" -I -X utf8 prepare.py --verify
if errorlevel 1 goto setup
"%ENV_PY%" -I -X utf8 -m mv_pipeline.start %CHECK%
set "RESULT=%ERRORLEVEL%"
if "%RESULT%"=="0" goto finish
echo [ORP-03] Could not start Orpheus. Check Python, Tk and FFmpeg.
goto help
:missing
echo [ORP-01] Provide uv 0.13.5 or later, or Python 3.11-3.13 with Tk and pip.
goto help
:setup
echo [ORP-02] Could not prepare Orpheus. Check the extracted files, runtime, network and permissions.
:help
echo See Windows-Help.html in this folder for instructions in Japanese.
if not defined CHECK if exist "Windows-Help.html" start "" "Windows-Help.html"
:finish
popd
if not "%RESULT%"=="0" if not defined CHECK pause
exit /b %RESULT%
