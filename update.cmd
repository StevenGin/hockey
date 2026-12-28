@echo off
rem Refreshes the hockey site: downloads new games, rebuilds the numbers and publishes them. See update.py.
setlocal
cd /d "%~dp0"
rem Packages live in a short path, because Windows cannot install them in deeply nested folders.
set "ENV=%USERPROFILE%\.hockey-python"
fc /b requirements.txt "%ENV%\installed.txt" >nul 2>nul
if not errorlevel 1 goto run
echo Setting up Python packages in %ENV%
where py >nul 2>nul
if errorlevel 1 (python -m venv "%ENV%") else (py -3 -m venv "%ENV%")
if errorlevel 1 goto nopython
"%ENV%\Scripts\python.exe" -m pip install -q --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto nopackages
copy /y requirements.txt "%ENV%\installed.txt" >nul
:run
"%ENV%\Scripts\python.exe" -X utf8 update.py %*
exit /b %errorlevel%
:nopython
echo Python could not be set up. Install it from https://www.python.org/downloads/ and run this again.
exit /b 1
:nopackages
echo The Python packages did not install. Check your connection and run this again.
exit /b 1