@echo off
rem Double-click launcher for a coaching + recording session.
rem
rem Starts the overlay exactly as `race-master record` does from a terminal, with the
rem session filename left to the CLI so it is named after the track and the current
rem time. Deliberately not built here: %DATE% is formatted by the Windows locale and
rem produces names that neither sort nor parse on a non-English install.
rem
rem The window stays open at the end on purpose. The overlay prints where it opened,
rem and warns if a recording was cut short — messages that are worth reading, and that
rem a launcher closing on exit would throw away.

cd /d "%~dp0"

if not exist ".venv\Scripts\race-master.exe" (
    echo Cannot find .venv\Scripts\race-master.exe
    echo Run this first, from this folder:  uv sync --extra overlay
    echo.
    pause
    exit /b 1
)

echo Starting race-master. Get a car on track first, or it will exit straight away.
echo.
".venv\Scripts\race-master.exe" record

echo.
echo Session ended. Press any key to close.
pause >nul
