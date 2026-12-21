# Installation

## Windows
1. Install Python 3.11 or a compatible version.
2. Open a terminal in the project root.
3. Create a virtual environment: `python -m venv venv`
4. Activate it: `venv\Scripts\activate`
5. Install dependencies: `python -m pip install -r backend\requirements.txt`
6. Copy `.env.example` to `.env` and set required values.
7. Initialize missing tables: `python backend\init_db.py`
8. Start the server: `python app.py`

## Linux
1. Install Python 3 and venv support.
2. `python3 -m venv venv`
3. `source venv/bin/activate`
4. `python -m pip install -r backend/requirements.txt`
5. Copy `.env.example` to `.env`.
6. `python backend/init_db.py`
7. `python app.py`

The existing `instance/voters.db` is preserved; setup never recreates it.

## Face-recognition environment

The existing face workflows require `face_recognition`, `dlib`, OpenCV and NumPy. The tested source requirements are:

- Python 3.10 or 3.11 is recommended on Windows.
- `dlib==19.24.2`
- `face-recognition==1.3.0`
- `opencv-python==4.8.1.78`
- `numpy==1.24.3`
- CMake and a working C++ build toolchain may be required if no dlib wheel exists for the Python version.

Windows: install Visual Studio Build Tools with Desktop development with C++, CMake, then install `backend/requirements.txt` in a 64-bit virtual environment.

Linux: install compiler, CMake and Python development headers, for example on Debian/Ubuntu:

```bash
sudo apt-get update
sudo apt-get install build-essential cmake python3-dev
python3 -m venv venv
source venv/bin/activate
python -m pip install -r backend/requirements.txt
```

The current validation environment does not have `face_recognition` or `dlib` installed; face endpoints return HTTP 503 there instead of silently treating unverified faces as valid. Install and verify native dependencies before enabling registration or face login.
