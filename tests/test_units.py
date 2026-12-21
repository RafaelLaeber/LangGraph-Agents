"""Consenso, leitura de valores, A2A e cálculo."""

import time

from agentic_rag.multiagent.a2a import A2ABus, A2AMessage, AgentReply, Part, TaskState
from agentic_rag.multiagent.numbers import amounts_in, brl_amounts_in
from agentic_rag.multiagent.specialists import CARDS, RESEARCHER
from agentic_rag.multiagent.verification import WEIGHTS, weigh
from agentic_rag.tools.api_tool import calculate_reimbursement


def votes(**approvals):
    return [
        {"voter": v, "approve": a, "confidence": 1.0, "weight": WEIGHTS[v], "reason": ""}
        for v, a in approvals.items()
    ]


def test_consensus_rule():
    both = {"verificador_fatos": True, "auditor_fidelidade": True}
    # O conferente sozinho não barra; qualquer LLM sozinho barra (limiar 0,70)
    assert weigh(votes(**both, conferente_valores=False)) == 0.8
    assert weigh(votes(**{**both, "auditor_fidelidade": False}, conferente_valores=True)) < 0.7
    assert weigh(votes(**{**both, "verificador_fatos": False}, conferente_valores=True)) < 0.7
    # Abstenção sai da conta, e só abstenções não aprovam nada
    assert weigh(votes(**both, conferente_valores=None)) == 1.0
    assert weigh(votes(conferente_valores=None)) is None


def test_amounts():
    assert brl_amounts_in("R$ 1.250,00 e 169.26 BRL, 15 dias") == {1250.0, 169.26}
    assert brl_amounts_in("R$ 110,00.") == {110.0}
    assert {30.0, 5.64} <= amounts_in("30 USD × 5.6419")


def bus_with(executor):
    bus = A2ABus()
    bus.register("x", CARDS[RESEARCHER], executor)
    return bus


def message(text="oi"):
    return A2AMessage(role="user", parts=[Part(text=text)])


def test_a2a_lifecycle_and_ownership():
    bus = bus_with(lambda text: AgentReply(text=text.upper()))
    sent = bus.send("x", message(), owner="ana")
    assert sent.status.state is TaskState.SUBMITTED  # não bloqueia
    done = bus.wait(sent.id, 5)
    assert done.status.state is TaskState.COMPLETED
    assert done.artifacts[0].parts[0].text == "OI"
    assert bus.get(sent.id, owner="beto") is None


def test_a2a_rejects_and_ignores_late_results():
    bus = bus_with(lambda text: time.sleep(0.3) or AgentReply(text="tarde"))
    assert bus.send("nao-existe", message()).status.state is TaskState.REJECTED
    assert bus.send("x", message(" ")).status.state is TaskState.REJECTED
    sent = bus.send("x", message())
    bus.cancel(sent.id)
    time.sleep(0.5)
    task = bus.get(sent.id)
    assert task.status.state is TaskState.CANCELED and not task.artifacts


def test_refund_math():
    run = calculate_reimbursement.invoke
    assert "reembolsável: 1350.00 BRL" in run(
        {"amount_brl": 1500, "unit_limit_brl": 450, "units": 3}
    )
    assert "reembolsável: 90.10 BRL" in run({"amount_brl": 90.1, "unit_limit_brl": 110})
    assert "= 162.00 BRL" in run({"unit_limit_brl": 1.35, "units": 120})
    assert "maiores que zero" in run({"amount_brl": -1, "unit_limit_brl": 110})
