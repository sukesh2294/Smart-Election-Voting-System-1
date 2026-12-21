"""Create missing database tables without resetting existing data."""

from backend.app import app
from backend.models import db


with app.app_context():
    db.create_all()

import logging

logging.basicConfig(level=logging.INFO)
logging.getLogger(__name__).info("Database tables verified")
