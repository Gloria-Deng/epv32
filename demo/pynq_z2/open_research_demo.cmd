@echo off
powershell.exe -NoProfile -File "%~dp0start_demo.ps1" -LiveImageClock 30 -LiveImageFolder epv32-cifar-live-joint-30mhz -OverlayDirectory "%~dp0..\..\results\pynq_z2\cifar_joint_30mhz" -Port 8769 -Open
if errorlevel 1 pause
