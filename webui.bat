@echo off
set "_AIKIMI_LAUNCH_DIR=%~dp0"
cd /d "%_AIKIMI_LAUNCH_DIR%" || exit /b 1

if exist .\webui.settings.bat (
    call .\webui.settings.bat
    cd /d "%_AIKIMI_LAUNCH_DIR%" || exit /b 1
)

if not defined PYTHON (set PYTHON=python)
if defined GIT (set "GIT_PYTHON_GIT_EXECUTABLE=%GIT%")
if not defined VENV_DIR (set "VENV_DIR=%_AIKIMI_LAUNCH_DIR%venv")

set SD_WEBUI_RESTART=tmp/restart
set ERROR_REPORTING=FALSE

mkdir tmp 2>NUL

if "%VENV_DIR%"=="-" goto :launch
if "%SKIP_VENV%"=="1" goto :launch
if exist "%VENV_DIR%\Scripts\Python.exe" goto :activate_venv

echo Creating venv in directory "%VENV_DIR%" using %PYTHON%
%PYTHON% -m venv "%VENV_DIR%"
set "LAUNCH_STATUS=%ERRORLEVEL%"
if not "%LAUNCH_STATUS%"=="0" (
    echo Unable to create venv in directory "%VENV_DIR%"
    goto :finish
)

"%VENV_DIR%\Scripts\Python.exe" -m pip install --upgrade pip
if errorlevel 1 echo Warning: Failed to upgrade PIP version

:activate_venv
set PYTHON="%VENV_DIR%\Scripts\Python.exe"
rem Expand the path only on CALL's second pass to preserve literal percent signs.
call "%%VENV_DIR%%\Scripts\activate.bat"
echo venv %PYTHON%

:launch
%PYTHON% launch.py %*
set "LAUNCH_STATUS=%ERRORLEVEL%"
if EXIST tmp/restart goto :launch

:finish
pause
exit /b %LAUNCH_STATUS%
