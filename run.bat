@echo off
cd /d "%~dp0"
echo ==================================================
echo    Academic Document Classifier  -  starting up
echo ==================================================
echo.
echo Installing the required libraries (first run only,
echo needs internet - after that it is instant)...
echo.
python -m pip install --quiet --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
  echo.
  echo Could not install the libraries. Is Python installed and added to PATH?
  echo Install Python from https://www.python.org/downloads/ and tick
  echo "Add Python to PATH", then run this file again.
  echo.
  pause
  exit /b
)
echo.
echo Opening the app in your browser...
echo (To stop it later, close this black window.)
echo.
python -m streamlit run app.py
pause
