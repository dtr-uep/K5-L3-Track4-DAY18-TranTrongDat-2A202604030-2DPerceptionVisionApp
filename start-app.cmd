@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Python environment missing. See REPORT.md section 8 for setup.
  pause
  exit /b 1
)
echo Open http://127.0.0.1:8765 in your browser. Press Ctrl+C to stop.
".venv\Scripts\python.exe" -m uvicorn src.app:app --host 127.0.0.1 --port 8765 --reload --reload-dir src --reload-dir web
