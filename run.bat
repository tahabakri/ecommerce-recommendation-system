@echo off
cd /d "%~dp0"

echo Starting E-Commerce Recommendation System...

if not exist ".venv\Scripts\python.exe" (
    echo Creating local virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo Failed to create virtual environment. Please install Python 3.10 or newer.
        pause
        exit /b 1
    )
    echo Installing required packages...
    ".venv\Scripts\pip.exe" install -r requirements.txt
    if errorlevel 1 (
        echo Failed to install dependencies.
        pause
        exit /b 1
    )
)

if not exist "data\products.csv" (
    echo Generating simulated dataset...
    ".venv\Scripts\python.exe" generate_data.py
)

if not exist "results\evaluation_results.csv" (
    echo Running model evaluation...
    ".venv\Scripts\python.exe" evaluate.py
)

echo Opening Streamlit application in your browser...
".venv\Scripts\streamlit.exe" run app.py
pause
