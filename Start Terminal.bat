@echo off
rem Starts the course terminal helper and opens the course in your browser.
rem Keep this window open while you work. Close it to stop the helper.
cd /d "%~dp0terminal_server"
uv run server.py
pause
