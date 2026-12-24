"""LangChainAdapter + VSLToolMiddleware: a VSLAdapter conformant with
vsl-core's conformance contract, plus the LangChain-specific wiring to gate
tool calls inside a create_agent() agent via AgentMiddleware.wrap_tool_call.

wrap_tool_call is a confirmed F1 pre-commitment interception point --
verified directly against langchain's actual source
(langchain/agents/middleware/types.py) and langgraph's ToolCallRequest
(langgraph/prebuilt/tool_node.py), not assumed from docs prose. The
middleware receives the ToolCallRequest strictly before the tool executes,
and structurally controls whether the real call (`handler`) ever runs --
the framework's own docstring says outright you can "skip calling it to
short-circuit". This is the same F1 property vsl-langgraph's LangGraphAdapter
relies on, just reached through create_agent's own sanctioned middleware
hook instead of a hand-wrapped node function.

The compiled gate is a framework-agnostic async callable shaped like
vsl-core's own PlainPythonReferenceAdapter, with adapter-local validation
for direct invariant rules and Gamma evaluations. What this package adds on
top is VSLToolMiddleware: the tool-name-keyed wiring for create_agent's
middleware list, and the ToolMessage-shaped denial response create_agent
actually expects back from wrap_tool_call.

VSLToolMiddleware implements both hooks: awrap_tool_call for an agent run
with ainvoke/astream, and wrap_tool_call for invoke/stream. The compiled
gates are async either way; the sync hook runs them on one private event
loop thread (started on first use), so it works whether or not the calling
thread has a running loop. That also lets it sit in the same middleware list
as a sync-only middleware, such as AGT's LangChain GovernanceMiddleware.

Requires langchain>=1.0's create_agent API (AgentMiddleware.wrap_tool_call).
Does not support the deprecated AgentExecutor/create_react_agent path --
that API predates the middleware system this adapter depends on.
"""

from __future__ import annotations

import asyncio
import math
import threading
from typing import Any, Awaitable, Callable, Coroutine, Mapping

from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.messages import ToolMessage
from vsl_core.constructs import Invariant, PreNode
from vsl_core.conformance.protocol import CompiledGate
from vsl_core.exceptions import AutomationDeniedException, InvariantViolation
from vsl_core.metrics import GammaEstimate

DEFAULT_DENIAL_KEY = "vsl_denial"


def _require_bool(value: Any, description: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{description} must return a bool, got {value!r}.")
    return value


def _finite_number(value: Any, description: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{description} must be a finite number.")


class _GateLoop:
    """One private asyncio loop on a daemon thread, for running compiled
    gates from the sync hook."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()

    def run(self, coro: Coroutine[Any, Any, Any]) -> Any:
        with self._lock:
            if self._loop is None:
                self._loop = asyncio.new_event_loop()
                threading.Thread(target=self._loop.run_forever, name="vsl-langchain-gates", daemon=True).start()
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()


_GATE_LOOP = _GateLoop()


class LangChainAdapter:
    """VSLAdapter implementation. Gate-compilation logic is intentionally
    identical in shape to vsl-langgraph's LangGraphAdapter -- the compiled
    gate is framework-agnostic (vsl_core.conformance.protocol.CompiledGate);
    only the wiring around it (VSLToolMiddleware, below) is LangChain-specific.
    """

    def compile_pre_node(self, pre_node: PreNode) -> CompiledGate:
        async def gate(candidate_input: Any) -> None:
            estimate = await pre_node.monitor(candidate_input)
            if not isinstance(estimate, GammaEstimate):
                raise TypeError(f"Pre-node '{pre_node.name}' monitor must return a GammaEstimate.")
            _finite_number(estimate.gamma_hat, "gamma_hat")
            _finite_number(estimate.delta_estimation_error, "delta_estimation_error")
            if estimate.delta_estimation_error < 0:
                raise ValueError("delta_estimation_error must be nonnegative.")
            _finite_number(pre_node.gamma_threshold, "Gamma threshold")
            if pre_node.gamma_threshold <= 1:
                raise ValueError("Gamma threshold must be greater than 1.")
            sufficient = _require_bool(estimate.sufficient(pre_node.gamma_threshold), "Gamma sufficiency")
            if not sufficient:
                raise AutomationDeniedException(
                    reason=f"Pre-node '{pre_node.name}' insufficient Gamma",
                    identity_key="vsl-langchain",
                )

        return gate

    def compile_invariant(self, invariant: Invariant) -> CompiledGate:
        async def gate(candidate_input: Any) -> None:
            holds = _require_bool(await invariant.rule(candidate_input), f"Invariant {invariant.name!r} rule")
            if not holds:
                reason = f"Invariant '{invariant.name}' violated"
                terminal_state_name = invariant.on_violation.name if invariant.on_violation is not None else None
                if terminal_state_name is not None:
                    reason += f" -- entering terminal state '{terminal_state_name}'"
                raise InvariantViolation(
                    reason=reason,
                    identity_key="vsl-langchain",
                    invariant_name=invariant.name,
                    terminal_state_name=terminal_state_name,
                )

        return gate


class VSLToolMiddleware(AgentMiddleware):
    """Gates specific tools inside a create_agent() agent, via
    AgentMiddleware.awrap_tool_call (async runs) and wrap_tool_call (sync
    runs). Both run the same gates and return the same denial.

    `gates_by_tool_name` maps a tool's name (matched against
    request.tool_call["name"]) to a CompiledGate produced by
    LangChainAdapter.compile_pre_node/compile_invariant. Tools with no
    entry in this mapping are ungated -- they pass straight to `handler`,
    matching vsl-core's own "not every action needs a gate" posture (a
    read-only lookup tool, for example, shouldn't be gated at all).

    `candidate_input_fn` extracts whatever the gate should evaluate from the
    ToolCallRequest; defaults to passing the request's tool_call dict
    (name/args/id) through unchanged, matching vsl-langgraph's gated_node
    default of passing the whole state through.

    On denial, returns a ToolMessage (status="error") carrying the raised
    exception's reason instead of letting it propagate -- the tool call
    itself never fires, since `handler` is never called. This mirrors
    gated_node's convention (denial becomes a state update, not a crash)
    adapted to what create_agent's tool-call loop actually expects back:
    a ToolMessage, not a raised exception. Other evaluation errors propagate
    without calling the handler.
    """

    def __init__(
        self,
        gates_by_tool_name: Mapping[str, CompiledGate],
        *,
        candidate_input_fn: Callable[[Any], Any] | None = None,
        denial_key: str = DEFAULT_DENIAL_KEY,
    ) -> None:
        self._gates = dict(gates_by_tool_name)
        self._extract = candidate_input_fn or (lambda request: request.tool_call)
        self._denial_key = denial_key

    async def awrap_tool_call(
        self,
        request: Any,
        handler: Callable[[Any], Awaitable[ToolMessage | Any]],
    ) -> ToolMessage | Any:
        gate = self._gates.get(request.tool_call["name"])
        if gate is None:
            return await handler(request)

        try:
            await gate(self._extract(request))
        except AutomationDeniedException as exc:
            return self._denied(request, exc)

        return await handler(request)

    def wrap_tool_call(
        self,
        request: Any,
        handler: Callable[[Any], ToolMessage | Any],
    ) -> ToolMessage | Any:
        gate = self._gates.get(request.tool_call["name"])
        if gate is None:
            return handler(request)

        try:
            _GATE_LOOP.run(gate(self._extract(request)))
        except AutomationDeniedException as exc:
            return self._denied(request, exc)

        return handler(request)

    @staticmethod
    def _denied(request: Any, exc: AutomationDeniedException) -> ToolMessage:
        return ToolMessage(
            content=f"Denied by VSL governance: {exc}",
            tool_call_id=request.tool_call["id"],
            status="error",
        )
