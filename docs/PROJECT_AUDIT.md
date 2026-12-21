# Project Audit

## Existing architecture
The original application was a monolithic Flask/Jinja application rooted in `app.py`. `models.py` contained SQLAlchemy models, `config.py` held application settings, Jinja templates were in `templates/`, and uploads were in `static/`. The SQLite database was stored at `instance/voters.db`.

## Technology stack
- Python 3
- Flask, Flask-Mail, Flask-SQLAlchemy
- SQLite and SQLAlchemy
- Jinja2
- OpenCV and face_recognition
- bcrypt
- FPDF

## Functionality inventory
The application includes voter registration with OTP and face capture, voter login with password, OTP and face verification, cast-vote enforcement, voter results, administrator login with password/OTP/face verification, election and candidate management, voter management, result publishing and CSV/PDF exports.

## Findings
- Production secrets and an SMTP password were hardcoded.
- The original entry point hardcoded a debug server and default administrator credential.
- A debug session route exposed session identifiers and voter/admin session data.
- Several administrative routes did not enforce login server-side.
- Voter and admin face encodings were stored as JSON text.
- The original vote query and uniqueness constraint were the first line of duplicate-vote protection; transaction rollback handling was incomplete.
- The database location and static/template paths were coupled to the process working directory.
- The original virtual environment was a machine-specific directory and was not reproducible.
- `init_db.py` did not perform safe database initialization.
- CSRF protection was not present.

## Refactoring decision
The application remains Flask/Jinja. The templates and static uploads move under `frontend/`; the Flask entry point, models and configuration move under `backend/`. A root `app.py` remains as a backward-compatible Vercel/application entry point.
