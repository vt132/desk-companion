@echo off
start "" "%USERPROFILE%\miniconda3\envs\ml\pythonw.exe" "%~dp0app.py" --test
