"""API: streaming, aprovação, double-texting e A2A."""

import json

import pytest
from fastapi.testclient import TestClient

from agentic_rag.api.main import create_app
from agentic_rag.services.chat import TurnConflictError, TurnGate, turn_gate

HOTEL = "Paguei 2 diárias de hospedagem em capitais por R$ 900,00. Registre o reembolso."


def register(client, name):
    body = {"name": name, "email": f"{name}@example.com", "password": "senha-de-teste"}
    token = client.post("/api/auth/register", json=body).json()["access_token"]
    client.cookies.clear()
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def client():
    with TestClient(create_app()) as test_client:
        yield test_client


@pytest.fixture
def users(client):
    return {name: register(client, name) for name in ("admin", "ana")}


def stream(response):
    assert response.status_code == 200, response.text
    events = []
    for block in response.text.strip().split("\n\n"):
        name, data = block.split("\n", 1)
        events.append((name[7:], json.loads(data[6:])))
    return events


def chat(client, headers, text, conversation=None):
    body = {"conversation_id": conversation, "message": text}
    return client.post("/api/chat", json=body, headers=headers)


def test_stream_shows_the_coordination(client, users):
    question = "Gastei 30 dólares em refeição em viagem, quanto recebo?"
    events = stream(chat(client, users["ana"], question))
    names = [name for name, _ in events]
    assert names[0] == "conversation" and names[-2:] == ["answer", "done"]
    assert [d["decision"] for n, d in events if n == "verification"] == ["revisar", "aprovar"]
    assert {d["agent"] for n, d in events if n == "agent"} == {"pesquisador", "analista"}


def test_approval_flow_and_authority(client, users):
    ana, admin = users["ana"], users["admin"]
    events = dict(stream(chat(client, ana, HOTEL)))
    thread = events["conversation"]["id"]
    assert events["approval"]["requires_director"] and "answer" not in events
    opened = client.get(f"/api/conversations/{thread}", headers=ana).json()
    assert opened["pending_approval"]["id"] == events["approval"]["id"]

    assert chat(client, ana, "oi", thread).status_code == 409  # decisão pendente
    decision = {"conversation_id": thread, "action": "approve"}
    assert client.post("/api/chat/resume", json=decision, headers=admin).status_code == 404
    # O papel no corpo é ignorado: a alçada vem do usuário logado
    forged = {**decision, "role": "diretor"}
    stream(client.post("/api/chat/resume", json=forged, headers=ana))
    records = client.get("/api/reimbursements", headers=ana).json()
    assert [r["status"] for r in records] == ["aguardando_diretor"]
    assert client.post("/api/chat/resume", json=decision, headers=ana).status_code == 409
    assert client.get("/api/reimbursements", headers=admin).json() == []


def test_double_texting_is_rejected(client, users):
    thread = dict(stream(chat(client, users["ana"], "Qual o prazo de férias?")))["conversation"]
    turn_gate.acquire(thread["id"])
    try:
        assert chat(client, users["ana"], "e aí?", thread["id"]).status_code == 409
    finally:
        turn_gate.release(thread["id"])
    assert chat(client, users["ana"], "Qual o prazo de férias?", thread["id"]).status_code == 200


def test_gate_is_per_conversation():
    gate = TurnGate()
    gate.acquire("a")
    gate.acquire("b")
    with pytest.raises(TurnConflictError):
        gate.acquire("a")


def test_a2a_over_http(client, users):
    card = client.get("/.well-known/agent-card.json").json()
    assert card["protocolVersion"] == "0.3.0" and len(card["skills"]) == 2
    message = {"role": "user", "parts": [{"kind": "text", "text": "limite de refeição em viagem"}]}
    call = {"jsonrpc": "2.0", "id": 1, "method": "message/send", "params": {"message": message}}
    url = "/api/a2a/pesquisador"
    assert client.post(url, json=call).status_code == 401
    task = client.post(url, json=call, headers=users["ana"]).json()["result"]
    query = {"jsonrpc": "2.0", "id": 2, "method": "tasks/get", "params": {"id": task["id"]}}
    for _ in range(100):
        found = client.post(url, json=query, headers=users["ana"]).json()["result"]
        if found["status"]["state"] == "completed":
            break
    assert "110,00" in found["artifacts"][0]["parts"][0]["text"]
    assert "error" in client.post(url, json=query, headers=users["admin"]).json()
