DeepFake-Detect Setup and Usage Guide
=====================================

1. Install Python 3.10 on Windows 11
-----------------------------------

1. Open your web browser and go to: https://www.python.org/downloads/release/python-3100/
2. Download the Windows installer for Python 3.10 (choose the 64-bit executable installer).
3. Run the installer and make sure to check:
   - "Add Python 3.10 to PATH"
   - "Install launcher for all users (recommended)"
4. Choose "Customize installation" if you want, but the default options are fine.
5. Finish the installation.

2. Verify Python 3.10 installation
-----------------------------------

Open Windows PowerShell or Command Prompt and run:

  py -3.10 --version

You should see a response like:

  Python 3.10.x

If the command fails, use the full path to the installed Python 3.10 `python.exe`.

3. Create a virtual environment with Python 3.10
------------------------------------------------

From this project root folder:

  f:\DeepFakeDetection\DeepFake-Detect\application

Run:

  py -3.10 -m venv .venv

If that does not work, run with the explicit path to Python 3.10:

  "C:\Path\To\Python310\python.exe" -m venv .venv

4. Activate the virtual environment
------------------------------------

In PowerShell:

  .\.venv\Scripts\Activate.ps1

In Command Prompt (cmd.exe):

  .\.venv\Scripts\activate.bat

5. Install required libraries
-----------------------------

First, activate the virtual environment.

Then install the API dependencies:

  pip install -r api\requirements.txt

Install the frontend dependencies:

  pip install -r frontend\requirements.txt

Note: The frontend uses Flask and requests. The API uses FastAPI, TensorFlow 2.10, OpenCV, MTCNN, and related packages.

6. Confirm required files
-------------------------

Make sure the API folder contains the model weights file:

  api\best_model_weights.h5

If this file is not present, the API cannot load the model and will fail at startup.

7. Run the backend API
----------------------

From the project root or the `api` folder, start the API with:

  cd api
  py -3.10 -m uvicorn main:app --host 0.0.0.0 --port 8000

Or with the explicit Python 3.10 path:

  "C:\Path\To\Python310\python.exe" -m uvicorn main:app --host 0.0.0.0 --port 8000

The API will be available at:

  http://localhost:8000

Test the root endpoint:

  http://localhost:8000/

8. Run the frontend web app
---------------------------

In a separate terminal (with the same virtual environment activated):

  cd frontend
  py -3.10 app.py

Then open your browser at:

  http://localhost:5000

The frontend sends image files to the API endpoint at:

  http://localhost:8000/predict

9. Using the application
------------------------

1. Start the API server first.
2. Start the frontend server second.
3. Open the front-end page in the browser.
4. Upload an image and submit it for analysis.

10. Notes and troubleshooting
----------------------------

- If `py -3.10` is not found, verify Python 3.10 is installed and added to PATH.
- If the API cannot start, check that `api\best_model_weights.h5` exists.
- If TensorFlow or the dependencies fail to install, make sure the virtual environment is active and try upgrading pip:

  python -m pip install --upgrade pip

- If you want to use the exact `python.exe` from Python 3.10, replace `py -3.10` with the full path to that executable.

11. Optional: deactivate the virtual environment
------------------------------------------------

When you are done using the project, run:

  deactivate
