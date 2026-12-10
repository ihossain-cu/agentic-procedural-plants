"""LangGraph wiring for plant reconstruction.

  START -> measure_target -> structure_planner -> structure_search -> foliage_planner -> foliage_search
        -> noise_floor -> evaluate -> critic --(revise)--> evaluate
                                           \\--(done)--> approval --(yes)--> exporter -> END
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Callable, TypedDict

from .nodes import ORDER, AgentSettings, make_nodes, route_after_critic


class PlantState(TypedDict, total=False):
    prompt: str
    target_images: dict[str, str]
    export_name: str
    target_measure: dict
    spec: dict
    iteration: int
    history: Annotated[list[dict], operator.add]
    notes: Annotated[list[str], operator.add]
    best: dict
    floor: float
    repairs: int
    overrules: int
    reverts: int
    search_renders: int
    search_changes: int
    done: bool
    stop_reason: str
    approved: bool
    export_result: dict


def build_graph(llm, tools, settings: AgentSettings | None = None, require_approval: bool = True, checkpointer=None):
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import interrupt

    settings = settings or AgentSettings()
    nodes = make_nodes(llm, tools, settings, interrupt if require_approval else None)
    g = StateGraph(PlantState)
    for name, fn in nodes.items():
        g.add_node(name, fn)
    g.add_edge(START, ORDER[0])
    for a, b in zip(ORDER, ORDER[1:]):
        g.add_edge(a, b)
    g.add_conditional_edges("critic", route_after_critic, ["approval", "evaluate"])
    g.add_conditional_edges("approval", lambda s: "exporter" if s.get("approved") else END, ["exporter", END])
    g.add_edge("exporter", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


async def run_session(graph, inputs: dict, thread_id: str, on_interrupt: Callable[[dict], Any]) -> dict:
    from langgraph.types import Command

    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 100}
    result = await graph.ainvoke(inputs, config)
    while result.get("__interrupt__"):
        result = await graph.ainvoke(Command(resume=on_interrupt(result["__interrupt__"][0].value)), config)
    return result
