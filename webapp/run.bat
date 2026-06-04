@echo off
title MedXAI - Medical AI Web App
echo.
echo  =========================================
echo    MedXAI - Explainable Medical AI
echo  =========================================
echo.
echo  Starting Flask server...
echo  Open http://localhost:5000 in your browser
echo.
cd /d "%~dp0"
..\\.venv\\Scripts\\python.exe app.py
pause
