@echo off
rem Runs the desktop face tracker with the Python that install-windows.ps1 set up in this folder.
cd /d "%~dp0"
"venv\Scripts\python.exe" desktop_face.py %*
pause
