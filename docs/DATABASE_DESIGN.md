# Database Design

The existing SQLite database remains `instance/voters.db`. No schema or production data was reset.

## Tables
- `voter`: registered voter identity, password hash, face encoding and verification status.
- `otp_verification`: OTP records, expiry context, usage state and temporary face encoding.
- `admin`: administrator identity and authentication data.
- `candidate`: candidate profile and election relationship.
- `election`: election dates, status, voting settings and live-result state.
- `vote`: voter/candidate/election vote record.
- `activity_log`: recent administrative activity.

The `vote` table has a unique constraint on `(voter_id, election_id)` to enforce one vote per voter per election.

## Data integrity
This refactoring preserves existing tables and values. Safe initialization uses `db.create_all()` and does not recreate or delete data.

## PostgreSQL compatibility
The SQLAlchemy models use standard relationships and constraints and are compatible with PostgreSQL through `DATABASE_URL=postgresql+psycopg2://...`.
The existing schema has no SQLite-only SQL in the models. `db.create_all()` can create missing tables, but schema evolution should use Flask-Migrate/Alembic before production use.
The `unique_vote_per_election` constraint is the database-level concurrent duplicate-vote guard. PostgreSQL also should be configured with persistent connections and `pool_pre_ping`.
No PostgreSQL server or credentials were available for an isolated server test in this environment.
