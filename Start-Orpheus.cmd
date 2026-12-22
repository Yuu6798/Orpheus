@echo off
rem Shared by the source checkout and the packaged trial. prepare.py holds the actual setup.
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "CHECK="
if /I "%~1"=="--check" set "CHECK=--check"
set "RESULT=1"
set "ENV_PY=.venv-orpheus\Scripts\python.exe"
set "BODY=tools\preview\prepare.py"
set "PACKED="
if exist "prepare.py" set "PACKED=1"
if defined PACKED set "BODY=prepare.py"
if not exist "%BODY%" goto runtime
if not exist "%ENV_PY%" goto runtime
"%ENV_PY%" -I -X utf8 "%BODY%" --verify
if "%ERRORLEVEL%"=="0" goto ready
if "%ERRORLEVEL%"=="1" goto setup
:runtime
rem Anything else means the environment is missing, moved, or its Python is gone.
set "UV_BINARY="
for %%U in (uv.exe) do set "UV_BINARY=%%~$PATH:U"
if defined PACKED if defined ORPHEUS_PYTHON goto python
if defined UV_BINARY goto uv
if not defined PACKED goto missing
for %%P in (python.exe) do set "ORPHEUS_PYTHON=%%~$PATH:P"
if /I "%ORPHEUS_PYTHON%"=="%LOCALAPPDATA%\Microsoft\WindowsApps\python.exe" goto missing
:python
if not defined ORPHEUS_PYTHON goto missing
if not exist "%ORPHEUS_PYTHON%" goto missing
if not exist "%BODY%" goto setup
echo Preparing Orpheus in this folder. This needs an internet connection unless "wheels" is included.
"%ORPHEUS_PYTHON%" -I -X utf8 "%BODY%"
goto prepared
:uv
if not exist "%BODY%" goto setup
set "CONFIG="
if defined PACKED set "CONFIG=--config-file uv.toml"
echo Preparing Orpheus in this folder. This needs an internet connection unless "wheels" is included.
"%UV_BINARY%" %CONFIG% run --no-project --python ">=3.11,<3.14" python -I -X utf8 "%BODY%" --uv "%UV_BINARY%"
:prepared
if errorlevel 1 goto setup
if not exist "%ENV_PY%" goto setup
:ready
"%ENV_PY%" -I -X utf8 -m mv_pipeline.start %CHECK%
set "RESULT=%ERRORLEVEL%"
if "%RESULT%"=="0" goto finish
echo [ORP-03] Could not start Orpheus. Check Python, Tk and FFmpeg.
goto help
:missing
if defined PACKED echo [ORP-01] Provide uv 0.13.5 or later, or Python 3.11-3.13 with Tk and pip.
if not defined PACKED echo [ORP-01] Orpheus needs uv 0.13.5 or later in PATH. https://docs.astral.sh/uv/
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
