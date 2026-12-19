@echo off
rem MOI: launch the local GUI with the selected Python environment.
cd /d "%~dp0"
python scripts\run_gui.py %*
if errorlevel 1 pause
