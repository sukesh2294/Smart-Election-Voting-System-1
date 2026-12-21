import os
import secrets
from datetime import timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / '.env')
except ModuleNotFoundError:
    pass
ENVIRONMENT = os.getenv('APP_ENV', 'development').lower()


class Config:
    SECRET_KEY = os.getenv('SECRET_KEY')
    if not SECRET_KEY:
        if ENVIRONMENT == 'production':
            raise RuntimeError('SECRET_KEY is required when APP_ENV=production')
        SECRET_KEY = 'development-only-secret-key'

    SQLALCHEMY_DATABASE_URI = os.getenv(
        'DATABASE_URL',
        f"sqlite:///{(PROJECT_ROOT / 'instance' / 'voters.db').as_posix()}",
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_ENGINE_OPTIONS = {'pool_pre_ping': True}

    MAIL_SERVER = os.getenv('MAIL_SERVER', 'smtp.gmail.com')
    MAIL_PORT = int(os.getenv('MAIL_PORT', '587'))
    MAIL_USE_TLS = os.getenv('MAIL_USE_TLS', 'true').lower() == 'true'
    MAIL_USE_SSL = os.getenv('MAIL_USE_SSL', 'false').lower() == 'true'
    MAIL_USERNAME = os.getenv('MAIL_USERNAME')
    MAIL_PASSWORD = os.getenv('MAIL_PASSWORD')

    PERMANENT_SESSION_LIFETIME = timedelta(minutes=30)
    UPLOAD_FOLDER = str(PROJECT_ROOT / 'frontend' / 'static' / 'uploads')
    UPLOAD_STORAGE_PATH = os.getenv(
        'UPLOAD_STORAGE_PATH',
        str(PROJECT_ROOT / 'frontend' / 'static' / 'uploads'),
    )
    CANDIDATE_PHOTO_FOLDER = str(Path(UPLOAD_STORAGE_PATH) / 'candidate_photos')
    SYMBOL_FOLDER = str(Path(UPLOAD_STORAGE_PATH) / 'symbols')
    MAX_CONTENT_LENGTH = int(os.getenv('MAX_CONTENT_LENGTH', str(16 * 1024 * 1024)))
    SESSION_COOKIE_HTTPONLY = os.getenv('SESSION_COOKIE_HTTPONLY', 'true').lower() == 'true'
    SESSION_COOKIE_SAMESITE = os.getenv('SESSION_COOKIE_SAMESITE', 'Lax')
    SESSION_COOKIE_SECURE = (
        ENVIRONMENT == 'production'
        or os.getenv('SESSION_COOKIE_SECURE', 'false').lower() == 'true'
    )
    CSRF_COOKIE_NAME = os.getenv('CSRF_COOKIE_NAME', 'csrf_token')
