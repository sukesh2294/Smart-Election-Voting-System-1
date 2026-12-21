# Security

## Fixed in this refactoring
- Removed hardcoded secret, SMTP password and database override values.
- Removed the hardcoded default administrator password and automatic debug admin creation.
- Removed debug routes that exposed session data.
- Added server-side checks for protected administrative routes.
- Added transaction rollback to vote recording.
- Disabled debug mode unless explicitly enabled.
- Added environment-variable-based database and mail configuration.
- Added CSRF validation for unsafe HTTP requests, JSON requests and HTML forms.
- Added an injected CSRF token plus `X-CSRF-Token` support for existing fetch calls.
- Added secure-cookie configuration with production HTTPS enforcement.
- Added `HttpOnly` and `SameSite=Lax` session-cookie defaults.
- Added OTP resend throttling for voter and administrator login.
- Replaced add-voter plaintext password storage with bcrypt hashing.
- Restricted candidate photo and symbol uploads to allowed image extensions.
- Removed remaining debug and login-state print logging.

## Remaining risks
- CSRF token coverage should receive browser-level end-to-end verification, especially on third-party deployment domains.
- Face matching is a biometric comparison and is not by itself cryptographic identity proof.
- Session cookies should be reviewed for `Secure`, `HttpOnly` and `SameSite` settings in HTTPS deployments.
- OTPs and face registration state should be rate-limited and cleaned up in a production deployment.
- SQLite is suitable for local/small deployments but requires migration to a managed transactional database for concurrent production voting.
- Uploaded filenames should be constrained and scanned before production use.

## Production requirements
Set a strong `SECRET_KEY`, use production mail credentials, use HTTPS, configure secure cookies, add CSRF/rate limiting, and verify the database and file storage on a persistent host.
