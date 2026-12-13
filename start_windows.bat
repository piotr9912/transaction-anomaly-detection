@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" py -3 -m venv .venv
if not exist ".venv\Scripts\python.exe" goto fail
if not exist ".venv\ready" (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto fail
  echo OK > ".venv\ready"
)
".venv\Scripts\python.exe" -m pulse --open
if errorlevel 1 goto fail
echo Raport zapisano w output\pulse.html
pause
exit /b
:fail
echo Sprawdz polecenie py -V i polaczenie z internetem. Gotowy panel jest w pliku pulse.html.
pause
exit /b 1
