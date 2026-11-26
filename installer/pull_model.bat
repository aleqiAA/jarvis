@echo off
REM Pull the default Ollama model for Jarvis
REM This runs after Ollama is installed

echo =========================================
echo Jarvis: Downloading AI model
echo =========================================
echo.
echo This will download qwen2.5-coder:3b (~2 GB)
echo It may take several minutes depending on your connection.
echo.

REM Wait for Ollama service to be ready
echo Waiting for Ollama service...
:wait_ollama
ollama list >nul 2>&1
if errorlevel 1 (
    timeout /t 5 /nobreak >nul
    goto wait_ollama
)

echo Ollama service is ready.
echo.

REM Pull the model
echo Downloading qwen2.5-coder:3b...
ollama pull qwen2.5-coder:3b

if errorlevel 1 (
    echo.
    echo =========================================
    echo ERROR: Failed to download model
    echo =========================================
    echo You can download it manually later by running:
    echo   ollama pull qwen2.5-coder:3b
    echo.
    pause
    exit /b 1
)

echo.
echo =========================================
echo SUCCESS: Model downloaded successfully!
echo =========================================
echo.
echo Jarvis is now ready to use with plain-English questions.
echo.
pause