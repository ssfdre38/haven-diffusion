@echo off
setlocal EnableExtensions EnableDelayedExpansion
title haven-diffusion Studio (Clean-Room C++20)

set "REPO_DIR=%~dp0"
if "%REPO_DIR:~-1%"=="\" set "REPO_DIR=%REPO_DIR:~0,-1%"

REM Locate compiled haven-diff-server.exe (Ninja/LLVM-MinGW or MSVC Release)
set "SERVER_EXE="
if exist "%REPO_DIR%\build\haven-diff-server.exe" set "SERVER_EXE=%REPO_DIR%\build\haven-diff-server.exe"
if not defined SERVER_EXE if exist "%REPO_DIR%\build\Release\haven-diff-server.exe" set "SERVER_EXE=%REPO_DIR%\build\Release\haven-diff-server.exe"
if not defined SERVER_EXE (
    echo [ERROR] haven-diff-server.exe not found under "%REPO_DIR%\build".
    echo Run: cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release ^&^& cmake --build build
    pause
    exit /b 1
)

REM Defaults (all overridable via environment variables)
if not defined HAVEN_HOST set "HAVEN_HOST=127.0.0.1"
if not defined HAVEN_PORT set "HAVEN_PORT=1234"
if not defined HAVEN_GALLERY_DIR set "HAVEN_GALLERY_DIR=%REPO_DIR%\haven_gallery"
if not defined HAVEN_VAE_TILE set "HAVEN_VAE_TILE=64"

if not defined HAVEN_MODELS_DIR (
    if exist "%USERPROFILE%\stable-diffusion-cpp\models" (
        set "HAVEN_MODELS_DIR=%USERPROFILE%\stable-diffusion-cpp\models"
    ) else if exist "%REPO_DIR%\models" (
        set "HAVEN_MODELS_DIR=%REPO_DIR%\models"
    )
)

if not defined HAVEN_MODEL if defined HAVEN_MODELS_DIR (
    if exist "%HAVEN_MODELS_DIR%\DreamShaper8_LCM.safetensors" (
        set "HAVEN_MODEL=%HAVEN_MODELS_DIR%\DreamShaper8_LCM.safetensors"
    ) else if exist "%HAVEN_MODELS_DIR%\checkpoints\realvisxl-v5.0-lightning-Q4_K_S.gguf" (
        set "HAVEN_MODEL=%HAVEN_MODELS_DIR%\checkpoints\realvisxl-v5.0-lightning-Q4_K_S.gguf"
    ) else (
        for %%F in ("%HAVEN_MODELS_DIR%\*.safetensors" "%HAVEN_MODELS_DIR%\*.gguf" "%HAVEN_MODELS_DIR%\checkpoints\*.safetensors" "%HAVEN_MODELS_DIR%\checkpoints\*.gguf") do (
            if not defined HAVEN_MODEL if exist "%%~fF" set "HAVEN_MODEL=%%~fF"
        )
    )
)

if not defined HAVEN_SDXL_VAE if defined HAVEN_MODELS_DIR (
    if exist "%HAVEN_MODELS_DIR%\vae\sdxl_vae-fp16-fix.safetensors" (
        set "HAVEN_SDXL_VAE=%HAVEN_MODELS_DIR%\vae\sdxl_vae-fp16-fix.safetensors"
    )
)

if not defined HAVEN_LORAS_DIR if defined HAVEN_MODELS_DIR (
    if exist "%HAVEN_MODELS_DIR%\lora-models" (
        set "HAVEN_LORAS_DIR=%HAVEN_MODELS_DIR%\lora-models"
    )
)

if not defined HAVEN_HMB_VAULT (
    if exist "%USERPROFILE%\source\ag2-discord-gateway\data\memory_vault.hmb" (
        set "HAVEN_HMB_VAULT=%USERPROFILE%\source\ag2-discord-gateway\data\memory_vault.hmb"
    )
)

REM Parse optional script flags (--no-browser, --dry-run)
set "OPEN_BROWSER=1"
set "DRY_RUN=0"
for %%A in (%*) do (
    if /I "%%~A"=="--no-browser" set "OPEN_BROWSER=0"
    if /I "%%~A"=="--dry-run" set "DRY_RUN=1"
)

REM Build command arguments safely
set "ARGS=--host %HAVEN_HOST% --port %HAVEN_PORT% --tile %HAVEN_VAE_TILE% --gallery-dir "%HAVEN_GALLERY_DIR%""
if defined HAVEN_MODEL set "ARGS=%ARGS% --model "%HAVEN_MODEL%""
if defined HAVEN_SDXL_VAE set "ARGS=%ARGS% --sdxl-vae "%HAVEN_SDXL_VAE%""
if defined HAVEN_FLUX_VAE set "ARGS=%ARGS% --flux-vae "%HAVEN_FLUX_VAE%""
if defined HAVEN_T5 set "ARGS=%ARGS% --t5 "%HAVEN_T5%""
if defined HAVEN_CLIP set "ARGS=%ARGS% --clip "%HAVEN_CLIP%""
if defined HAVEN_SPIECE set "ARGS=%ARGS% --spiece "%HAVEN_SPIECE%""
if defined HAVEN_MODELS_DIR set "ARGS=%ARGS% --models-dir "%HAVEN_MODELS_DIR%""
if defined HAVEN_LORAS_DIR set "ARGS=%ARGS% --loras-dir "%HAVEN_LORAS_DIR%""
if defined HAVEN_HMB_VAULT set "ARGS=%ARGS% --hmb "%HAVEN_HMB_VAULT%""
if defined HAVEN_ESRGAN set "ARGS=%ARGS% --esrgan "%HAVEN_ESRGAN%""

echo ============================================================================
echo   haven-diffusion Studio  ^|  Clean-Room ISO C++20 Sovereign Engine
echo ============================================================================
echo   URL        : http://%HAVEN_HOST%:%HAVEN_PORT%/
echo   Server     : %SERVER_EXE%
if defined HAVEN_MODEL echo   Model      : %HAVEN_MODEL%
if defined HAVEN_SDXL_VAE echo   SDXL VAE   : %HAVEN_SDXL_VAE%
if defined HAVEN_LORAS_DIR echo   LoRAs Dir  : %HAVEN_LORAS_DIR%
if defined HAVEN_HMB_VAULT echo   HMB Vault  : %HAVEN_HMB_VAULT%
echo   Gallery    : %HAVEN_GALLERY_DIR%
echo ============================================================================
echo.

if "%DRY_RUN%"=="1" (
    echo [DRY-RUN] "%SERVER_EXE%" %ARGS%
    exit /b 0
)

if "%OPEN_BROWSER%"=="1" (
    start "" /B cmd /c "timeout /t 2 /nobreak >nul & start "" "http://%HAVEN_HOST%:%HAVEN_PORT%/""
)

"%SERVER_EXE%" %ARGS%
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [haven-diff-server exited with code %EXIT_CODE%]
    pause
)
exit /b %EXIT_CODE%
