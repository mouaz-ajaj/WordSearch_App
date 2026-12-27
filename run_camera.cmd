@echo off
setlocal
pushd "%~dp0"
set "PYTHON_EXE=%USERPROFILE%\PycharmProjects\PythonProject\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" set "PYTHON_EXE=python"
"%PYTHON_EXE%" -m ar_wordsearch %*
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" pause
popd
exit /b %RESULT%
