# API and Route Documentation

All routes return HTML unless otherwise identified as JSON or file responses.

## Public
- `GET /`, `GET /home`: landing page.
- `GET|POST /register/step1`: begin registration and send OTP.
- `POST /verify-otp`: verify voter registration OTP.
- `GET /register/step2`: registration details step.
- `POST /api/start-face-scan`, `POST /api/process-face-frame`: voter face capture API.
- `GET /register/step3`: face/password registration step.
- `POST /complete-registration`: create a voter.
- `GET|POST /voter-login/step1`: submit voter credentials.
- `GET /voter-login/step2`: OTP login step.
- `POST /voter-login/verify-otp`, `POST /voter-login/resend-otp`: OTP operations.
- `GET /voter-login/step3`: face login step.
- `POST /voter-login/verify-face`: verify captured voter face.
- `GET /check-login-status`: JSON login status.
- `GET /logout`: clear voter login state.

## Voter
- `GET /voter-dashboard`: authenticated voter dashboard.
- `GET /voter-profile`: authenticated voter profile.
- `POST /mark-face-verified`: set face-verified state after a successful client workflow.
- `POST /cast-vote`: JSON vote submission with face image.
- `GET|POST /voter-results-page`: published results view.
- `GET /voter_login`, `GET /success`: compatibility redirects/pages.

## Administrator
The following routes require a verified administrator session.

- `GET /admin_login`, `GET /admin-login`, `GET|POST /admin-login/step1`
- `GET /admin-login/step2`
- `POST /admin-login/verify-otp`
- `GET|POST /admin-login/face-verify`
- `POST /admin-login/verify-face`
- `GET /admin-login/step3`
- `GET|POST /admin-register-face`, `POST /admin-register/face`
- `GET /admin-dashboard`, `GET /admin-logout`
- `GET /view-voters`, `GET|POST /add-voter`, `GET|POST /delete-voter`
- `GET /export-voter-list`, `GET /export-voter-list/download`
- `GET|POST /add-candidate`, `GET|POST /candidate-info`
- `GET /remove-candidate`, `POST /delete-candidate/<candidate_id>`
- `GET|POST /create-election`, `GET /assigned-election`
- `POST /assign-election/<election_id>`, `POST /unassign-election/<election_id>`
- `POST /make-election-live/<election_id>`, `POST /end-election/<election_id>`
- `POST /schedule-voting`
- `GET|POST /admin-results-page`
- `POST /admin/toggle-live`, `POST /admin/publish-results`
- `GET /admin/generate-report`, `GET /admin/export-votes`
