
import uuid
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.api import app
from src.database.connection import SessionLocal
from src.database.models import User, Conversation, AgentRun


client = TestClient(app)


# ==================================================
# TEST ACCOUNT HELPERS
# ==================================================

def delete_test_user(email):
    """Delete a temporary test account."""
    db = SessionLocal()

    try:
        db.query(User).filter(User.email == email).delete()
        db.commit()
    finally:
        db.close()


def create_authenticated_user():
    """Create a temporary user and return an access token."""
    email = f"pytest_{uuid.uuid4().hex[:12]}@example.com"
    password = "TestPassword123!"

    response = client.post(
        "/auth/register",
        json={
            "email": email,
            "password": password,
        },
    )

    assert response.status_code == 201

    login_response = client.post(
        "/auth/login",
        data={
            "username": email,
            "password": password,
        },
    )

    assert login_response.status_code == 200

    token = login_response.json()["access_token"]

    return email, token


def auth_headers(token):
    return {
        "Authorization": f"Bearer {token}",
    }


# ==================================================
# AGENT CONVERSATION TEST DATA HELPERS
# ==================================================

def create_test_conversation(user_id):
    """Create a conversation and associated agent run."""
    conversation_id = str(uuid.uuid4())

    db = SessionLocal()

    try:
        conversation = Conversation(
            conversation_id=conversation_id,
            user_id=user_id,
            title="Pytest security conversation",
        )
        db.add(conversation)
        db.commit()

        agent_run = AgentRun(
            run_id=str(uuid.uuid4()),
            conversation_id=conversation_id,
            user_id=str(user_id),
            user_input="Test conversation ownership",
            final_output="Test response",
            status="completed",
        )

        db.add(agent_run)
        db.commit()

        return conversation_id

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


def delete_test_conversation(conversation_id):
    """Delete temporary conversation and associated agent runs."""
    db = SessionLocal()

    try:
        db.query(AgentRun).filter(
            AgentRun.conversation_id == conversation_id
        ).delete()

        db.query(Conversation).filter(
            Conversation.conversation_id == conversation_id
        ).delete()

        db.commit()

    finally:
        db.close()


# ==================================================
# HEALTH AND AUTHENTICATION SECURITY TESTS
# ==================================================

def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_auth_me_without_token():
    response = client.get("/auth/me")

    assert response.status_code == 401


def test_search_without_token():
    response = client.post(
        "/search",
        json={
            "query": "employee leave policy",
            "top_k": 5,
        },
    )

    assert response.status_code == 401


def test_chat_without_token():
    response = client.post(
        "/chat",
        json={
            "query": "What is the employee leave policy?",
        },
    )

    assert response.status_code == 401


def test_usage_without_token():
    response = client.get("/usage")

    assert response.status_code == 401


def test_agent_run_without_token():
    response = client.post(
        "/agent/run",
        json={
            "query": "Calculate 100 + 200",
        },
    )

    assert response.status_code == 401


def test_agent_conversations_without_token():
    response = client.get("/agent/conversations")

    assert response.status_code == 401


def test_document_analysis_without_token():
    response = client.post(
        "/analyze/document",
        files={
            "file": (
                "resume.txt",
                b"Sample resume content",
                "text/plain",
            ),
        },
    )

    assert response.status_code == 401


# ==================================================
# USER REGISTRATION TESTS
# ==================================================

def test_register_invalid_email():
    response = client.post(
        "/auth/register",
        json={
            "email": "invalid-email",
            "password": "TestPassword123!",
        },
    )

    assert response.status_code == 400


def test_register_and_login_successfully():
    email = f"pytest_{uuid.uuid4().hex[:12]}@example.com"
    password = "TestPassword123!"

    try:
        register_response = client.post(
            "/auth/register",
            json={
                "email": email,
                "password": password,
            },
        )

        assert register_response.status_code == 201
        assert register_response.json()["email"] == email

        login_response = client.post(
            "/auth/login",
            data={
                "username": email,
                "password": password,
            },
        )

        assert login_response.status_code == 200

        token = login_response.json()["access_token"]

        assert token
        assert login_response.json()["token_type"] == "bearer"

        me_response = client.get(
            "/auth/me",
            headers=auth_headers(token),
        )

        assert me_response.status_code == 200
        assert me_response.json()["email"] == email

    finally:
        delete_test_user(email)


def test_duplicate_email_registration():
    email = f"pytest_{uuid.uuid4().hex[:12]}@example.com"
    password = "TestPassword123!"

    try:
        first_response = client.post(
            "/auth/register",
            json={
                "email": email,
                "password": password,
            },
        )

        assert first_response.status_code == 201

        duplicate_response = client.post(
            "/auth/register",
            json={
                "email": email,
                "password": password,
            },
        )

        assert duplicate_response.status_code == 409

    finally:
        delete_test_user(email)


# ==================================================
# LOGIN SECURITY TESTS
# ==================================================

def test_login_with_invalid_credentials():
    email = f"missing_{uuid.uuid4().hex[:12]}@example.com"

    response = client.post(
        "/auth/login",
        data={
            "username": email,
            "password": "WrongPassword123!",
        },
    )

    assert response.status_code == 401


# ==================================================
# MACHINE LEARNING TESTS
# ==================================================

def test_churn_prediction_authenticated():
    email, token = create_authenticated_user()

    try:
        response = client.post(
            "/predict/churn",
            headers=auth_headers(token),
            json={
                "age": 35,
                "country": "India",
                "region": "Tamil Nadu",
                "subscription_type": "Premium",
                "monthly_spend": 999.0,
                "signup_date": "2025-01-01",
                "capital": None,
                "world_region": None,
                "population": None,
            },
        )

        assert response.status_code == 200

        result = response.json()

        assert result["prediction_label"] in [
            "Churn",
            "No Churn",
        ]

        assert 0 <= result["churn_probability"] <= 1
        assert 0 <= result["no_churn_probability"] <= 1
        assert "model_name" in result

    finally:
        delete_test_user(email)


def test_ticket_prediction_authenticated():
    email, token = create_authenticated_user()

    try:
        response = client.post(
            "/predict/ticket",
            headers=auth_headers(token),
            json={
                "ticket_text": (
                    "I was charged twice for my "
                    "monthly subscription. Please "
                    "refund the duplicate payment."
                ),
            },
        )

        assert response.status_code == 200

        result = response.json()

        assert result["predicted_category"]
        assert 0 <= result["confidence"] <= 1
        assert "probabilities" in result
        assert "model_name" in result

    finally:
        delete_test_user(email)


# ==================================================
# RAG DOCUMENT SEARCH TESTS
# ==================================================

def test_document_search_authenticated():
    email, token = create_authenticated_user()

    mock_results = [
        {
            "source": "employee_handbook.pdf",
            "category": "HR",
            "page": 3,
            "text": "Employees receive annual leave.",
            "score": 0.92,
        },
    ]

    try:
        with patch(
            "app.api.perform_search",
            return_value=mock_results,
        ) as mock_search:

            response = client.post(
                "/search",
                headers=auth_headers(token),
                json={
                    "query": "employee annual leave",
                    "top_k": 5,
                },
            )

        assert response.status_code == 200

        result = response.json()

        assert result["query"] == "employee annual leave"
        assert result["total_results"] == 1
        assert len(result["results"]) == 1

        assert (
            result["results"][0]["source"]
            == "employee_handbook.pdf"
        )

        assert result["results"][0]["score"] == 0.92

        mock_search.assert_called_once()

    finally:
        delete_test_user(email)


# ==================================================
# DOCUMENT ANALYSIS UPLOAD VALIDATION TESTS
# ==================================================

def test_document_analysis_rejects_unsupported_file():
    email, token = create_authenticated_user()

    try:
        response = client.post(
            "/analyze/document",
            headers=auth_headers(token),
            files={
                "file": (
                    "malicious.exe",
                    b"Sample file content",
                    "application/octet-stream",
                ),
            },
        )

        assert response.status_code == 400
        assert (
            response.json()["detail"]
            == "Only PDF, DOCX and TXT files are supported."
        )

    finally:
        delete_test_user(email)


def test_document_analysis_rejects_empty_file():
    email, token = create_authenticated_user()

    try:
        response = client.post(
            "/analyze/document",
            headers=auth_headers(token),
            files={
                "file": (
                    "empty.txt",
                    b"",
                    "text/plain",
                ),
            },
        )

        assert response.status_code == 400
        assert response.json()["detail"] == "Uploaded file is empty."

    finally:
        delete_test_user(email)


def test_document_analysis_rejects_file_over_10mb():
    email, token = create_authenticated_user()

    try:
        large_content = b"A" * (10 * 1024 * 1024 + 1)

        response = client.post(
            "/analyze/document",
            headers=auth_headers(token),
            files={
                "file": (
                    "large_resume.txt",
                    large_content,
                    "text/plain",
                ),
            },
        )

        assert response.status_code == 413
        assert (
            response.json()["detail"]
            == "File size must not exceed 10 MB."
        )

    finally:
        delete_test_user(email)


# ==================================================
# CONVERSATION OWNERSHIP SECURITY TESTS
# ==================================================

def test_conversation_rejects_invalid_id():
    email, token = create_authenticated_user()

    try:
        response = client.get(
            "/conversations/not-a-valid-uuid",
            headers=auth_headers(token),
        )

        assert response.status_code == 400
        assert response.json()["detail"] == "Invalid conversation ID."

    finally:
        delete_test_user(email)


def test_user_can_retrieve_own_conversation():
    email, token = create_authenticated_user()
    conversation_id = None

    try:
        me_response = client.get(
            "/auth/me",
            headers=auth_headers(token),
        )

        user_id = me_response.json()["id"]

        conversation_id = create_test_conversation(user_id)

        response = client.get(
            f"/conversations/{conversation_id}",
            headers=auth_headers(token),
        )

        assert response.status_code == 200

        result = response.json()

        assert result["conversation_id"] == conversation_id
        assert result["title"] == "Pytest security conversation"
        assert result["total_messages"] == 0

    finally:
        if conversation_id:
            delete_test_conversation(conversation_id)

        delete_test_user(email)


def test_user_cannot_retrieve_another_users_conversation():
    owner_email, owner_token = create_authenticated_user()
    other_email, other_token = create_authenticated_user()
    conversation_id = None

    try:
        owner_response = client.get(
            "/auth/me",
            headers=auth_headers(owner_token),
        )

        owner_id = owner_response.json()["id"]

        conversation_id = create_test_conversation(owner_id)

        response = client.get(
            f"/conversations/{conversation_id}",
            headers=auth_headers(other_token),
        )

        assert response.status_code == 404
        assert response.json()["detail"] == "Conversation not found."

    finally:
        if conversation_id:
            delete_test_conversation(conversation_id)

        delete_test_user(owner_email)
        delete_test_user(other_email)


def test_agent_conversation_list_isolated_by_user():
    owner_email, owner_token = create_authenticated_user()
    other_email, other_token = create_authenticated_user()
    conversation_id = None

    try:
        owner_response = client.get(
            "/auth/me",
            headers=auth_headers(owner_token),
        )

        owner_id = owner_response.json()["id"]

        conversation_id = create_test_conversation(owner_id)

        owner_list = client.get(
            "/agent/conversations",
            headers=auth_headers(owner_token),
        )

        assert owner_list.status_code == 200

        owner_result = owner_list.json()

        assert owner_result["total_conversations"] == 1
        assert (
            owner_result["conversations"][0]["conversation_id"]
            == conversation_id
        )

        other_list = client.get(
            "/agent/conversations",
            headers=auth_headers(other_token),
        )

        assert other_list.status_code == 200

        other_result = other_list.json()

        assert other_result["total_conversations"] == 0
        assert other_result["conversations"] == []

    finally:
        if conversation_id:
            delete_test_conversation(conversation_id)

        delete_test_user(owner_email)
        delete_test_user(other_email)
