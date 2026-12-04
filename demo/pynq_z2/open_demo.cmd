@echo off
powershell.exe -NoProfile -File "%~dp0start_demo.ps1" -Quadrants -Open
if errorlevel 1 pause
