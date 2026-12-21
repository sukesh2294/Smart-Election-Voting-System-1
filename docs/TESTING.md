# Testing

## Test setup
Install dependencies and run:

```bash
python -m pip install pytest
python -m pytest -q backend/tests
```

Tests use a temporary SQLite database and verify application startup, public page rendering and administrative authorization.

## Verification status
- Python syntax: passed `python -m compileall -q app.py backend`.
- Application import: passed; 58 routes loaded.
- Release test suite: passed, `11 passed`.
- Voting integration workflow: passed registration, OTP-backed session setup, authentication, live election/candidate retrieval, vote persistence, duplicate rejection and results-page rendering.
- Invalid-candidate vote rejection: passed.
- Concurrent duplicate-vote model test: passed with one commit and one constraint rejection.
- Live HTTP check: `/` returned 200 and a sample static upload returned 200.
- Temporary SQLite database verification: passed for password hashing, CSRF rejection/acceptance, OTP expiry, OTP resend throttling and duplicate-vote uniqueness.
- Actual existing database read-only integrity check: `integrity_check=ok`, no foreign-key violations.
- Existing database counts: 3 voters, 1 admin, 6 OTP records, 1 election, 4 candidates, 0 votes, 8 activity records.
- Face and SMTP workflows are not verified in this environment.
- Existing database workflows: require manual authenticated testing because face/OTP workflows depend on external image and mail data.
