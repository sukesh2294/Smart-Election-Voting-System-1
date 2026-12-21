import os
import tempfile
import threading
import base64
import numpy as np
from types import SimpleNamespace
from importlib import import_module
import sqlite3
from datetime import datetime, timedelta
from unittest.mock import patch


db_file = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
db_file.close()
os.environ["APP_ENV"] = "development"
os.environ["SECRET_KEY"] = "test-only-secret"
os.environ["DATABASE_URL"] = "sqlite:///" + db_file.name

from backend.app import app, db
from backend.models import Admin, Candidate, Election, OTPVerification, Vote, Voter


def setup_module():
    app.config["TESTING"] = True
    with app.app_context():
        db.create_all()


def teardown_module():
    with app.app_context():
        db.engine.dispose()
    os.unlink(db_file.name)


def clear_tables():
    with app.app_context():
        db.session.query(Vote).delete()
        db.session.query(Candidate).delete()
        db.session.query(Election).delete()
        db.session.query(OTPVerification).delete()
        db.session.query(Admin).delete()
        db.session.query(Voter).delete()
        db.session.commit()


def get_csrf(client):
    response = client.get("/")
    html = response.get_data(as_text=True)
    marker = 'name="csrf-token" content="'
    start = html.index(marker) + len(marker)
    return html[start:html.index('"', start)]


def test_home_page_and_static_asset():
    with app.test_client() as client:
        response = client.get("/")
        assert response.status_code == 200
        assert b'csrf-token' in response.data

        asset = client.get("/static/uploads/symbols/download.jpeg")
        assert asset.status_code == 200


def test_admin_dashboard_requires_login():
    with app.test_client() as client:
        response = client.get("/admin-dashboard")
        assert response.status_code == 302
        assert "/admin-login/step1" in response.headers["Location"]


def test_admin_api_requires_login():
    with app.test_client() as client:
        response = client.post("/admin/toggle-live", json={}, headers={"X-CSRF-Token": "missing"})
        assert response.status_code in (401, 403)


def test_csrf_rejects_missing_and_accepts_valid_token():
    with app.test_client() as client:
        missing = client.post("/verify-otp", json={"otp": "123456"})
        assert missing.status_code == 403

        token = get_csrf(client)
        response = client.post(
            "/verify-otp",
            json={"otp": "123456", "csrf_token": token},
        )
        assert response.status_code == 200


def test_voter_password_hashing():
    clear_tables()
    with app.app_context():
        voter = Voter(first_name="Test", email="test@example.com")
        voter.set_password("strong-password")
        db.session.add(voter)
        db.session.commit()
        voter_id = voter.id
        stored_hash = voter.password_hash

        assert stored_hash != "strong-password"
        assert voter.check_password("strong-password")
        assert not voter.check_password("wrong-password")
        assert db.session.get(Voter, voter_id).email == "test@example.com"


def test_unique_vote_per_election_constraint():
    clear_tables()
    with app.app_context():
        election = Election(
            title="Test Election",
            type="General",
            level="Local",
            nomination_start=datetime.utcnow().date(),
            nomination_end=datetime.utcnow().date(),
            voting_start=datetime.utcnow(),
            voting_end=datetime.utcnow() + timedelta(hours=1),
        )
        voter = Voter(first_name="Voter", email="voter@example.com")
        voter.set_password("password123")
        db.session.add_all([election, voter])
        db.session.flush()
        candidate = Candidate(
            election_id=election.election_id,
            name="Candidate",
            party="Party",
            election_title=election.title,
            dob="2000-01-01",
            gender="Other",
            email="candidate@example.com",
            phone="123",
            address="Address",
            education="Degree",
            symbol="symbol.png",
        )
        db.session.add(candidate)
        db.session.flush()
        db.session.add(Vote(
            voter_id=voter.id,
            candidate_id=candidate.candidate_id,
            election_id=election.election_id,
        ))
        db.session.commit()

        db.session.add(Vote(
            voter_id=voter.id,
            candidate_id=candidate.candidate_id,
            election_id=election.election_id,
        ))
        try:
            db.session.commit()
            assert False, "Duplicate vote unexpectedly committed"
        except Exception:
            db.session.rollback()


def test_otp_expiration_logic():
    clear_tables()
    with app.app_context():
        record = OTPVerification(
            email="otp@example.com",
            otp="123456",
            created_at=datetime.utcnow() - timedelta(minutes=11),
        )
        db.session.add(record)
        db.session.commit()

        is_expired = datetime.utcnow() - record.created_at > timedelta(minutes=10)
        assert is_expired


@patch("backend.app.send_otp_email", return_value=True)
def test_voter_login_resend_is_rate_limited(mock_send):
    clear_tables()
    with app.test_client() as client:
        with client.session_transaction() as sess:
            sess["voter_login"] = {
                "email": "otp@example.com",
                "otp_sent_at": datetime.utcnow().isoformat(),
            }
        token = get_csrf(client)
        response = client.post(
            "/voter-login/resend-otp",
            json={"csrf_token": token},
        )
        assert response.status_code == 429
        mock_send.assert_not_called()


@patch("backend.app.send_otp_email", return_value=True)
def test_registration_authentication_vote_and_results_workflow(mock_send):
    clear_tables()
    backend_app = import_module("backend.app")

    with app.test_client() as client:
        token = get_csrf(client)

        registration = client.post(
            "/register/step1",
            json={
                "first_name": "Release Voter",
                "email": "release@example.com",
                "csrf_token": token,
            },
        )
        assert registration.status_code == 200
        assert registration.get_json()["success"] is True
        mock_send.assert_called()

        with app.app_context():
            otp_record = OTPVerification.query.filter_by(email="release@example.com").first()
            otp_record.temp_face_encoding = "[0.1,0.2,0.3]"
            otp_record.is_used = True
            db.session.commit()

        with client.session_transaction() as sess:
            sess["registration_data"] = {
                "first_name": "Release Voter",
                "email": "release@example.com",
                "step": 3,
                "otp_verified": True,
            }

        complete = client.post(
            "/complete-registration",
            json={
                "password": "secure-password",
                "confirm_password": "secure-password",
                "csrf_token": token,
            },
        )
        assert complete.status_code == 200
        assert complete.get_json()["success"] is True

        with app.app_context():
            voter = Voter.query.filter_by(email="release@example.com").first()
            assert voter is not None
            assert voter.check_password("secure-password")

            election = Election(
                title="Release Election",
                type="General",
                level="Local",
                nomination_start=datetime.utcnow().date(),
                nomination_end=datetime.utcnow().date(),
                voting_start=datetime.utcnow() - timedelta(minutes=5),
                voting_end=datetime.utcnow() + timedelta(hours=1),
                status="Live",
                is_assigned=True,
                show_live_results=True,
            )
            db.session.add(election)
            db.session.flush()
            candidate = Candidate(
                election_id=election.election_id,
                name="Release Candidate",
                party="Release Party",
                election_title=election.title,
                dob="2000-01-01",
                gender="Other",
                email="candidate@release.example",
                phone="123",
                address="Address",
                education="Degree",
                symbol="symbol.png",
            )
            db.session.add(candidate)
            db.session.commit()
            election_id = election.election_id
            candidate_id = candidate.candidate_id
            voter_id = voter.id

        login = client.post(
            "/voter-login/step1",
            json={
                "email": "release@example.com",
                "password": "secure-password",
                "csrf_token": token,
            },
        )
        assert login.status_code == 200
        assert login.get_json()["success"] is True

        with client.session_transaction() as sess:
            sess["voter_login"]["step"] = 3
            sess["voter_login"]["face_verified"] = True
            sess["voter_id"] = voter_id

        fake_face = SimpleNamespace(
            face_locations=lambda *_args, **_kwargs: [(0, 1, 1, 0)],
            face_encodings=lambda *_args, **_kwargs: [np.array([0.1, 0.2, 0.3])],
            face_distance=lambda *_args: np.array([0.1]),
        )
        fake_cv2 = SimpleNamespace(
            imdecode=lambda *_args, **_kwargs: object(),
            cvtColor=lambda *_args, **_kwargs: object(),
            COLOR_BGR2RGB=4,
            IMREAD_COLOR=1,
        )

        payload = {
            "election_id": election_id,
            "candidate_id": candidate_id,
            "face_image": "data:image/jpeg;base64," + base64.b64encode(b"test").decode(),
            "csrf_token": token,
        }
        with patch.object(backend_app, "face_recognition", fake_face), \
             patch.object(backend_app, "cv2", fake_cv2), \
             patch.object(backend_app, "np", np):
            cast = client.post("/cast-vote", json=payload)
            assert cast.status_code == 200
            assert cast.get_json()["success"] is True

            duplicate = client.post("/cast-vote", json=payload)
            assert duplicate.status_code == 200
            assert duplicate.get_json()["success"] is False

        results = client.post(
            "/voter-results-page",
            data={"election_id": election_id, "csrf_token": token},
        )
        assert results.status_code == 200

        with app.app_context():
            stored = Vote.query.filter_by(
                voter_id=voter_id,
                election_id=election_id,
            ).all()
            assert len(stored) == 1
            assert stored[0].candidate_id == candidate_id


def test_invalid_candidate_is_rejected_before_vote_persistence():
    clear_tables()
    backend_app = import_module("backend.app")
    with app.app_context():
        voter = Voter(first_name="Voter", email="invalid-candidate@example.com")
        voter.set_password("password123")
        voter.face_encoding = "[0.1,0.2,0.3]"
        election = Election(
            title="Election",
            type="General",
            level="Local",
            nomination_start=datetime.utcnow().date(),
            nomination_end=datetime.utcnow().date(),
            voting_start=datetime.utcnow() - timedelta(minutes=1),
            voting_end=datetime.utcnow() + timedelta(hours=1),
            status="Live",
            is_assigned=True,
        )
        other_election = Election(
            title="Other Election",
            type="General",
            level="Local",
            nomination_start=datetime.utcnow().date(),
            nomination_end=datetime.utcnow().date(),
            voting_start=datetime.utcnow() - timedelta(minutes=1),
            voting_end=datetime.utcnow() + timedelta(hours=1),
            status="Live",
            is_assigned=True,
        )
        db.session.add_all([voter, election, other_election])
        db.session.flush()
        candidate = Candidate(
            election_id=other_election.election_id,
            name="Other Candidate",
            party="Party",
            election_title=election.title,
            dob="2000-01-01",
            gender="Other",
            email="other@example.com",
            phone="123",
            address="Address",
            education="Degree",
            symbol="symbol.png",
        )
        db.session.add(candidate)
        db.session.commit()
        voter_id = voter.id
        election_id = election.election_id
        candidate_id = candidate.candidate_id

    fake_face = SimpleNamespace(
        face_locations=lambda *_args, **_kwargs: [(0, 1, 1, 0)],
        face_encodings=lambda *_args, **_kwargs: [np.array([0.1, 0.2, 0.3])],
        face_distance=lambda *_args: np.array([0.1]),
    )
    fake_cv2 = SimpleNamespace(
        imdecode=lambda *_args, **_kwargs: object(),
        cvtColor=lambda *_args, **_kwargs: object(),
        IMREAD_COLOR=1,
        COLOR_BGR2RGB=4,
    )
    with app.test_client() as client:
        token = get_csrf(client)
        with client.session_transaction() as sess:
            sess["voter_login"] = {
                "voter_id": voter_id,
                "step": 3,
                "face_verified": True,
            }
        voter_payload = {
            "election_id": election_id,
            "candidate_id": candidate_id,
            "face_image": "data:image/jpeg;base64," + base64.b64encode(b"test").decode(),
            "csrf_token": token,
        }
        with patch.object(backend_app, "face_recognition", fake_face), \
             patch.object(backend_app, "cv2", fake_cv2), \
             patch.object(backend_app, "np", np):
            response = client.post("/cast-vote", json=voter_payload)
        assert response.status_code == 400


def test_concurrent_duplicate_vote_submission():
    clear_tables()
    with app.app_context():
        voter = Voter(first_name="Concurrent", email="concurrent@example.com")
        voter.set_password("password123")
        election = Election(
            title="Concurrent Election",
            type="General",
            level="Local",
            nomination_start=datetime.utcnow().date(),
            nomination_end=datetime.utcnow().date(),
            voting_start=datetime.utcnow() - timedelta(minutes=1),
            voting_end=datetime.utcnow() + timedelta(hours=1),
            status="Live",
            is_assigned=True,
        )
        db.session.add_all([voter, election])
        db.session.flush()
        candidate = Candidate(
            election_id=election.election_id,
            name="Concurrent Candidate",
            party="Party",
            election_title=election.title,
            dob="2000-01-01",
            gender="Other",
            email="concurrent-candidate@example.com",
            phone="123",
            address="Address",
            education="Degree",
            symbol="symbol.png",
        )
        db.session.add(candidate)
        db.session.commit()
        ids = voter.id, election.election_id, candidate.candidate_id

    barrier = threading.Barrier(2)
    outcomes = []

    def submit_vote():
        barrier.wait()
        with app.app_context():
            new_vote = Vote(
                voter_id=ids[0],
                candidate_id=ids[2],
                election_id=ids[1],
            )
            db.session.add(new_vote)
            try:
                db.session.commit()
                outcomes.append("committed")
            except Exception:
                db.session.rollback()
                outcomes.append("rejected")

    threads = [threading.Thread(target=submit_vote) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert outcomes.count("committed") == 1
    assert outcomes.count("rejected") == 1
