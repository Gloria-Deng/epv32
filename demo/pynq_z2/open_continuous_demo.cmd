@echo off
powershell.exe -NoProfile -File "%~dp0start_demo.ps1" -LiveImageClock 30 -LiveImageFolder epv32-cifar-continuous-final -OverlayDirectory "%~dp0..\..\results\pynq_z2\cifar_mean_continuous_30mhz" -Port 8770 -Open
if errorlevel 1 pause
