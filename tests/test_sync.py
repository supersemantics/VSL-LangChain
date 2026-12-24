"""VSLToolMiddleware in synchronous agent runs (invoke), and next to a
sync-only middleware such as AGT's LangChain GovernanceMiddleware. A real
create_agent with a scripted chat model: no network, no API key."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.prebuilt.tool_node import ToolCallRequest
from vsl_core.constructs import Invariant, PreNode
from vsl_core.metrics import GammaEstimate

from vsl_langchain import LangChainAdapter, VSLToolMiddleware

HARD_CAP = 1000.0
ran: list[float] = []


@tool
def issue_refund(amount: float) -> str:
    """Refund a customer."""
    ran.append(amount)
    return f"refunded {amount}"


class ScriptedModel(GenericFakeChatModel):
    """Asks for one issue_refund call, then answers."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedModel":
        return self


def scripted(amount: float) -> ScriptedModel:
    return ScriptedModel(messages=iter([
        AIMessage(content="", tool_calls=[{"name": "issue_refund", "args": {"amount": amount}, "id": "c1", "type": "tool_call"}]),
        AIMessage(content="done"),
    ]))


async def within_cap(candidate: Any) -> bool:
    return 0 < candidate["args"]["amount"] <= HARD_CAP


async def budget_headroom(candidate: Any) -> GammaEstimate:
    amount = candidate["args"]["amount"]
    return GammaEstimate(gamma_hat=500.0 / amount if amount > 0 else 0.0)


def vsl_middleware() -> VSLToolMiddleware:
    return VSLToolMiddleware(gates_by_tool_name={
        "issue_refund": LangChainAdapter().compile_invariant(Invariant(name="refund-cap", description="d", rule=within_cap)),
    })


class SyncOnlyPolicy(AgentMiddleware):
    """Stands in for AGT's LangChain GovernanceMiddleware, which implements
    only the sync wrap_tool_call and blocks by raising."""

    def __init__(self, blocked: set[str] | None = None) -> None:
        self.blocked = blocked or set()
        self.seen: list[str] = []

    def wrap_tool_call(self, request: Any, handler: Any) -> Any:
        name = request.tool_call["name"]
        self.seen.append(name)
        if name in self.blocked:
            raise PermissionError(f"policy blocks {name}")
        return handler(request)


def tool_messages(result: dict) -> list[ToolMessage]:
    return [m for m in result["messages"] if isinstance(m, ToolMessage)]


def run_agent(agent: Any, asynchronous: bool) -> dict:
    inputs = {"messages": [("user", "refund")]}
    return asyncio.run(agent.ainvoke(inputs)) if asynchronous else agent.invoke(inputs)


@pytest.fixture(autouse=True)
def clear_ran():
    ran.clear()


# ---- a sync run (invoke) ---------------------------------------------------------------------

@pytest.mark.parametrize("asynchronous", [False, True])
def test_agent_allowed_call_runs_the_tool_once(asynchronous):
    agent = create_agent(model=scripted(120.0), tools=[issue_refund], middleware=[vsl_middleware()])
    result = run_agent(agent, asynchronous)
    assert ran == [120.0]
    assert tool_messages(result)[-1].status == "success"


@pytest.mark.parametrize("asynchronous", [False, True])
def test_agent_denied_call_never_runs_the_tool(asynchronous):
    agent = create_agent(model=scripted(5000.0), tools=[issue_refund], middleware=[vsl_middleware()])
    result = run_agent(agent, asynchronous)
    assert ran == []
    message = tool_messages(result)[-1]
    assert message.status == "error" and "refund-cap" in message.content
    assert message.tool_call_id == "c1"


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("amount,allowed", [(120.0, True), (5000.0, False)])
def test_agent_pre_node_allow_and_deny(asynchronous, amount, allowed):
    gate = LangChainAdapter().compile_pre_node(
        PreNode(name="budget", description="d", monitor=budget_headroom)
    )
    agent = create_agent(model=scripted(amount), tools=[issue_refund],
                         middleware=[VSLToolMiddleware({"issue_refund": gate})])
    message = tool_messages(run_agent(agent, asynchronous))[-1]
    assert ran == ([amount] if allowed else [])
    assert message.status == ("success" if allowed else "error")
    assert message.tool_call_id == "c1"


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("invalid", ["false", "", 0, 1, None, [], {}, [True]])
def test_agent_invalid_invariant_result_raises_without_running_tool(asynchronous, invalid):
    async def rule(_candidate: Any) -> Any:
        return invalid

    gate = LangChainAdapter().compile_invariant(Invariant(name="invalid", description="d", rule=rule))
    agent = create_agent(model=scripted(120.0), tools=[issue_refund],
                         middleware=[VSLToolMiddleware({"issue_refund": gate})])
    with pytest.raises(TypeError, match="rule must return a bool"):
        run_agent(agent, asynchronous)
    assert ran == []


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("invalid", [None, "2", 2, {}, []])
def test_agent_invalid_monitor_result_raises_without_running_tool(asynchronous, invalid):
    async def monitor(_candidate: Any) -> Any:
        return invalid

    gate = LangChainAdapter().compile_pre_node(PreNode(name="invalid", description="d", monitor=monitor))
    agent = create_agent(model=scripted(120.0), tools=[issue_refund],
                         middleware=[VSLToolMiddleware({"issue_refund": gate})])
    with pytest.raises(TypeError, match="monitor must return a GammaEstimate"):
        run_agent(agent, asynchronous)
    assert ran == []


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("field,value", [
    ("gamma_hat", float("nan")), ("gamma_hat", float("-inf")),
    ("delta_estimation_error", -1.0), ("delta_estimation_error", float("nan")),
])
def test_agent_invalid_gamma_raises_without_running_tool(asynchronous, field, value):
    async def monitor(_candidate: Any) -> GammaEstimate:
        estimate = GammaEstimate(gamma_hat=2.0)
        object.__setattr__(estimate, field, value)
        return estimate

    gate = LangChainAdapter().compile_pre_node(PreNode(name="invalid", description="d", monitor=monitor))
    agent = create_agent(model=scripted(120.0), tools=[issue_refund],
                         middleware=[VSLToolMiddleware({"issue_refund": gate})])
    with pytest.raises(ValueError, match=field):
        run_agent(agent, asynchronous)
    assert ran == []


@pytest.mark.parametrize("asynchronous", [False, True])
def test_agent_invalid_gamma_sufficiency_raises_without_running_tool(asynchronous):
    class InvalidEstimate(GammaEstimate):
        def sufficient(self, threshold=1.1):
            return "yes"

    async def monitor(_candidate: Any) -> GammaEstimate:
        return InvalidEstimate(gamma_hat=2.0)

    gate = LangChainAdapter().compile_pre_node(PreNode(name="invalid", description="d", monitor=monitor))
    agent = create_agent(model=scripted(120.0), tools=[issue_refund],
                         middleware=[VSLToolMiddleware({"issue_refund": gate})])
    with pytest.raises(TypeError, match="Gamma sufficiency must return a bool"):
        run_agent(agent, asynchronous)
    assert ran == []


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("threshold", [1.0, float("nan"), float("inf")])
def test_agent_invalid_gamma_threshold_raises_without_running_tool(asynchronous, threshold):
    pre_node = PreNode(name="budget", description="d", monitor=budget_headroom)
    object.__setattr__(pre_node, "gamma_threshold", threshold)
    gate = LangChainAdapter().compile_pre_node(pre_node)
    agent = create_agent(model=scripted(120.0), tools=[issue_refund],
                         middleware=[VSLToolMiddleware({"issue_refund": gate})])
    with pytest.raises(ValueError, match="Gamma threshold"):
        run_agent(agent, asynchronous)
    assert ran == []


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("gate_kind", ["invariant", "monitor"])
def test_agent_evaluation_exception_preserves_cause_and_never_runs_tool(asynchronous, gate_kind):
    cause = ConnectionError("judge unavailable")

    async def broken(_candidate: Any) -> Any:
        try:
            raise cause
        except ConnectionError as exc:
            raise RuntimeError("evaluation failed") from exc

    adapter = LangChainAdapter()
    gate = (adapter.compile_invariant(Invariant(name="judge", description="d", rule=broken))
            if gate_kind == "invariant" else
            adapter.compile_pre_node(PreNode(name="judge", description="d", monitor=broken)))
    agent = create_agent(model=scripted(120.0), tools=[issue_refund],
                         middleware=[VSLToolMiddleware({"issue_refund": gate})])
    with pytest.raises(RuntimeError, match="evaluation failed") as raised:
        run_agent(agent, asynchronous)
    assert raised.value.__cause__ is cause
    assert ran == []


@pytest.mark.parametrize("asynchronous", [False, True])
def test_agent_ungated_tool_runs_once(asynchronous):
    agent = create_agent(model=scripted(120.0), tools=[issue_refund], middleware=[VSLToolMiddleware({})])
    result = run_agent(agent, asynchronous)
    assert ran == [120.0]
    assert tool_messages(result)[-1].status == "success"


@pytest.mark.parametrize("asynchronous", [False, True])
def test_agent_tool_handler_exception_propagates(asynchronous):
    @tool("issue_refund")
    def broken_tool(amount: float) -> str:
        """A tool that fails after being called."""
        ran.append(amount)
        raise RuntimeError("tool failed")

    agent = create_agent(model=scripted(120.0), tools=[broken_tool], middleware=[vsl_middleware()])
    with pytest.raises(RuntimeError, match="tool failed"):
        run_agent(agent, asynchronous)
    assert ran == [120.0]


def test_unlimited_headroom_is_allowed():
    async def monitor(_candidate: Any) -> GammaEstimate:
        return GammaEstimate(gamma_hat=float("inf"))

    gate = LangChainAdapter().compile_pre_node(PreNode(name="speed", description="d", monitor=monitor))
    assert asyncio.run(gate({})) is None


def test_sync_run_with_a_pre_node():
    middleware = VSLToolMiddleware(gates_by_tool_name={
        "issue_refund": LangChainAdapter().compile_pre_node(
            PreNode(name="budget", description="d", monitor=budget_headroom, gamma_threshold=1.1)),
    })
    agent = create_agent(model=scripted(480.0), tools=[issue_refund], middleware=[middleware])  # 500/480 = 1.04
    agent.invoke({"messages": [("user", "refund 480")]})
    assert ran == []


# ---- next to a sync-only middleware --------------------------------------------------------------

@pytest.mark.parametrize("vsl_first", [True, False])
def test_beside_a_sync_only_policy_both_must_allow(vsl_first):
    policy = SyncOnlyPolicy()
    stack = [vsl_middleware(), policy] if vsl_first else [policy, vsl_middleware()]
    agent = create_agent(model=scripted(120.0), tools=[issue_refund], middleware=stack)
    agent.invoke({"messages": [("user", "refund 120")]})
    assert ran == [120.0] and policy.seen == ["issue_refund"]


@pytest.mark.parametrize("vsl_first", [True, False])
def test_beside_a_sync_only_policy_a_vsl_denial_stops_the_tool(vsl_first):
    policy = SyncOnlyPolicy()
    stack = [vsl_middleware(), policy] if vsl_first else [policy, vsl_middleware()]
    agent = create_agent(model=scripted(5000.0), tools=[issue_refund], middleware=stack)
    result = agent.invoke({"messages": [("user", "refund 5000")]})
    assert ran == []
    assert "Denied by VSL governance" in tool_messages(result)[-1].content


def test_beside_a_sync_only_policy_its_denial_stops_the_tool_too():
    policy = SyncOnlyPolicy(blocked={"issue_refund"})
    agent = create_agent(model=scripted(120.0), tools=[issue_refund], middleware=[policy, vsl_middleware()])
    with pytest.raises(PermissionError):
        agent.invoke({"messages": [("user", "refund 120")]})
    assert ran == []


# ---- the sync hook directly -----------------------------------------------------------------------

def request(name: str, args: dict) -> ToolCallRequest:
    return ToolCallRequest(tool_call={"name": name, "args": args, "id": "c1", "type": "tool_call"}, tool=None, state={}, runtime=None)


def test_the_sync_hook_passes_ungated_tools_straight_through():
    calls: list[str] = []
    result = vsl_middleware().wrap_tool_call(request("lookup_order", {}), lambda r: calls.append(r.tool_call["name"]) or "ok")
    assert result == "ok" and calls == ["lookup_order"]


async def test_the_sync_hook_works_from_a_thread_with_a_running_event_loop():
    # A sync agent run started from async code (a notebook, a web handler) calls
    # the sync hook on a thread whose loop is already running.
    calls: list[str] = []
    middleware = vsl_middleware()
    allowed = middleware.wrap_tool_call(request("issue_refund", {"amount": 120.0}), lambda r: calls.append("ran") or "ok")
    denied = middleware.wrap_tool_call(request("issue_refund", {"amount": 5000.0}), lambda r: calls.append("ran") or "ok")
    assert allowed == "ok" and calls == ["ran"]
    assert isinstance(denied, ToolMessage) and denied.status == "error"


def test_a_gate_that_fails_for_another_reason_raises_in_a_sync_run_too():
    async def broken(_candidate: Any) -> bool:
        raise ConnectionError("judge down")

    middleware = VSLToolMiddleware(gates_by_tool_name={
        "issue_refund": LangChainAdapter().compile_invariant(Invariant(name="judge", description="d", rule=broken)),
    })
    with pytest.raises(ConnectionError):
        middleware.wrap_tool_call(request("issue_refund", {"amount": 1.0}), lambda r: "ok")
