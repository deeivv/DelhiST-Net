@echo off
title DelhiST-Net Live Frontend Demo
echo ========================================================
echo   Launching DelhiST-Net Live Interactive Web Dashboard...
echo ========================================================
echo.

where node >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Node.js is required but was not found in PATH.
    echo Please install Node.js from https://nodejs.org or use Python.
    pause
    exit /b 1
)

echo Starting local server on http://localhost:8080...
echo Opening your default browser...
echo.

start "" "http://localhost:8080"
node server.js
pause
