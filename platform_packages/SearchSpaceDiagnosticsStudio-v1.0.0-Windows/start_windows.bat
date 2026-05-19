@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
set "ROOT=%SCRIPT_DIR%"

:find_root
if exist "%ROOT%run_app.py" goto found_root
for %%I in ("%ROOT%..") do set "ROOT=%%~fI\"
if "%ROOT%"=="%SystemDrive%\" goto not_found
goto find_root

:found_root
cd /d "%ROOT%"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" run_app.py
) else (
  python run_app.py
)
goto end

:not_found
echo Cannot find run_app.py. Run this script from the project tree or release package.
exit /b 1

:end
endlocal
