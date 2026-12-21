# Troubleshooting

## Virtual environment points to missing Python
Create a new environment instead of reusing `venv/` copied from another machine:

```bash
python -m venv venv
venv\Scripts\activate
python -m pip install -r backend\requirements.txt
```

## Flask or face-recognition is missing
Activate the environment and install `backend/requirements.txt`. On Windows, install a compatible Python/build toolchain if `dlib` or `face-recognition` cannot compile.

## OTP email fails
Set `MAIL_USERNAME` and `MAIL_PASSWORD` in `.env`. Gmail normally requires an app password, not the account password.

## Database is missing or unavailable
Run `python backend/init_db.py`; the script only creates missing tables and does not reset data.

## Static uploads return 404
Verify files exist under `frontend/static/uploads` and candidate/symbol database filenames match uploaded filenames.

## CSRF request rejected
Ensure browser forms include the injected `csrf_token` field or fetch calls include `X-CSRF-Token`. API clients must obtain the token from a rendered HTML response before unsafe requests.

## Face endpoint returns HTTP 503
The host does not have `face_recognition`, `dlib`, or compatible native dependencies. Install the pinned versions documented in [Installation](INSTALLATION.md); do not deploy with face features disabled for a production election.
