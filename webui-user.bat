@echo off
set "_AIKIMI_LAUNCH_DIR=%~dp0"
cd /d "%_AIKIMI_LAUNCH_DIR%" || exit /b 1

:: Keep personal settings in the ignored webui-user.local.bat. Never put
:: passwords, API keys, or tunnel tokens in this tracked compatibility wrapper.
if exist .\webui-user.local.bat (
  call .\webui-user.local.bat
  cd /d "%_AIKIMI_LAUNCH_DIR%" || exit /b 1
)

if not defined VENV_DIR set "VENV_DIR=%_AIKIMI_LAUNCH_DIR%venv"
set "_AIKIMI_DEFAULT_ARGS=0"
if not defined COMMANDLINE_ARGS (
  set "COMMANDLINE_ARGS=--uv --bnb --api --server-name 127.0.0.1 --port 7861 --theme dark --tiled-conv2d 128 --cuda-malloc"
  set "_AIKIMI_DEFAULT_ARGS=1"
)
if "%_AIKIMI_DEFAULT_ARGS%"=="1" if exist "%_AIKIMI_LAUNCH_DIR%forge_neo_model_paths.yaml" set "COMMANDLINE_ARGS=%COMMANDLINE_ARGS% --forge-ref-comfy-yaml forge_neo_model_paths.yaml"

rem Chain directly so CALL cannot expand percent signs in the arguments again.
.\webui.bat %*
