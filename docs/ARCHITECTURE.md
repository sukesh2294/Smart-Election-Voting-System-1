# Architecture

The application remains a server-rendered Flask/Jinja system. Flask owns routes and template rendering; Jinja templates and static uploads remain frontend assets.

```mermaid
flowchart LR
  Browser --> Flask["backend/app.py"]
  Flask --> Templates["frontend/templates"]
  Flask --> Static["frontend/static"]
  Flask --> Models["backend/models.py"]
  Models --> SQLite["instance/voters.db"]
  Flask --> Mail["SMTP"]
  Flask --> Face["OpenCV / face_recognition"]
```

## Responsibilities
- `backend/app.py`: application setup, existing routes and request orchestration.
- `backend/models.py`: SQLAlchemy models and relationships.
- `backend/config.py`: environment-backed configuration.
- `frontend/templates/`: Jinja templates.
- `frontend/static/`: uploaded and existing static assets.
- `app.py`: backward-compatible root entry point.
