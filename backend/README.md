# Backend

Run the application from the repository root:

```powershell
python app.py
```

The existing database is initialized safely with:

```powershell
python backend\init_db.py
```

Configuration is defined in `config.py` and loads environment variables from `.env` or process environment.
