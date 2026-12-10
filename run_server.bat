@echo off
echo Starting Fake News Detector — AI XAI 1.0 (with Rotten Tomatoes / IMDb Platform Ratings)...
cd /d "%~dp0"
py -3.12 -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
pause
