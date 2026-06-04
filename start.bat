@echo off
cd /d "%~dp0"
echo Starting Vector Learning App on port 8001...
python -m uvicorn main:app --host 0.0.0.0 --port 8002
