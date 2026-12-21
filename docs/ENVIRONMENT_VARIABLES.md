# Environment Variables

| Variable | Required | Purpose |
|---|---:|---|
| `APP_ENV` | No | `development` or `production`; production requires `SECRET_KEY`. |
| `SECRET_KEY` | Production | Flask session signing secret. |
| `DATABASE_URL` | No | SQLAlchemy database URL. Defaults to `instance/voters.db`. |
| `UPLOAD_STORAGE_PATH` | No | Persistent filesystem directory for candidate photos and symbols. Defaults to `frontend/static/uploads`. |
| `MAIL_SERVER` | No | SMTP server; default `smtp.gmail.com`. |
| `MAIL_PORT` | No | SMTP port; default `587`. |
| `MAIL_USE_TLS` | No | Enable SMTP TLS; default `true`. |
| `MAIL_USE_SSL` | No | Enable SMTP SSL; default `false`. |
| `MAIL_USERNAME` | Yes for OTP | SMTP account username. |
| `MAIL_PASSWORD` | Yes for OTP | SMTP account password or app password. |
| `HOST` | No | Local bind host; default `127.0.0.1`. |
| `PORT` | No | Local port; default `5000`. |
| `FLASK_DEBUG` | No | Enables debug mode only when `true`. |
| `MAX_CONTENT_LENGTH` | No | Maximum upload size in bytes; default 16 MB. |
| `SESSION_COOKIE_HTTPONLY` | No | Prevent JavaScript access to the session cookie; default `true`. |
| `SESSION_COOKIE_SECURE` | No | Require HTTPS for session cookies; forced `true` in production. |
| `SESSION_COOKIE_SAMESITE` | No | Session cookie SameSite policy; default `Lax`. |
