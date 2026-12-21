# Smart Election Voting System

A Flask/Jinja smart election and voting application with voter registration, OTP and face verification, election/candidate administration and results reporting.

## Features
- Voter registration and login
- Password, OTP and face verification
- Candidate and election management
- One-vote-per-voter-per-election enforcement
- Voter and administrator dashboards
- Published results, CSV export and PDF reporting

## Technology
Python, Flask, Jinja2, SQLite/SQLAlchemy, Flask-Mail, OpenCV, face_recognition and bcrypt.

## Structure
```text
app.py                 Backward-compatible entry point
backend/app.py         Flask application and existing routes
backend/models.py      SQLAlchemy models
backend/config.py      Environment configuration
frontend/templates/    Jinja templates
frontend/static/       Images and uploaded assets
docs/                  Technical documentation
instance/voters.db     Existing SQLite database
```

## Setup
```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install -r backend\requirements.txt
Copy-Item .env.example .env
python backend\init_db.py
python app.py
```

Open `http://127.0.0.1:5000`.

For production, set `APP_ENV=production`, a strong `SECRET_KEY`, HTTPS cookie settings, database URL and SMTP credentials. The system will reject unsafe requests without a valid CSRF token and will enforce secure session cookies in production.

## Testing
```powershell
python -m pip install pytest
python -m pytest -q backend/tests
```

The test suite uses an isolated temporary SQLite database. It does not modify `instance/voters.db`.

Release test count: 11 automated tests.

## Production database and storage
Set `DATABASE_URL` to a PostgreSQL URL such as `postgresql+psycopg2://user:password@host:5432/database`. PostgreSQL credentials and an isolated server were not available for this validation, so server-level PostgreSQL execution remains unverified.

Set `UPLOAD_STORAGE_PATH` to persistent storage mounted outside the application container. Local `frontend/static/uploads` survives normal restarts but is ephemeral in stateless or serverless deployments.

See [Installation](docs/INSTALLATION.md), [Architecture](docs/ARCHITECTURE.md), [API documentation](docs/API_DOCUMENTATION.md), [Deployment](docs/DEPLOYMENT.md) and [Troubleshooting](docs/TROUBLESHOOTING.md).
