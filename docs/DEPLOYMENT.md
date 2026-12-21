# Deployment

## Local production-style run
Set `APP_ENV=production`, `SECRET_KEY`, mail variables and `DATABASE_URL` in the deployment environment. Run:

```bash
python backend/init_db.py
python app.py
```

## Vercel
The existing `vercel.json` remains a root Flask entry-point configuration. It is suitable for a function-only, server-rendered deployment only if all persistent requirements are provided:
- use a hosted database rather than a writable local SQLite file;
- provide persistent object/file storage for uploads;
- configure secrets as Vercel environment variables;
- do not depend on `instance/voters.db` being writable or durable.

This configuration is **not production-ready for face verification or persistent voting** without external database/object storage and native dependency support. Vercel serverless cold starts and package build compatibility must be verified for `dlib` and `face_recognition`.

## Recommended architecture
Deploy the Flask application as a persistent WSGI/Gunicorn service on a Linux host or container. Use PostgreSQL for the database, persistent object/storage for uploads, SMTP for OTP, and HTTPS termination at a reverse proxy.

Example:

```bash
gunicorn --bind 0.0.0.0:5000 app:app
```

Gunicorn is not included in the existing requirements and must be intentionally added before production deployment. Static assets can remain served by Flask for a small deployment, or by the reverse proxy/object host for scale.

No deployment was performed, so hosting success is not claimed.

## Recommended production split
Deploy `frontend/static` and templates with the Flask application. SQLite and local uploads are not durable for a horizontally scaled serverless deployment. Use a persistent managed database and object storage for a production election service.
