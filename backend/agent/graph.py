from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from models.state import AgentState
from agent.conditions import should_continue
from tools.book_slot import book_slot
from tools.get_free_slots import get_free_slots
from tools.casual_response import casual_response

tools = [get_free_slots, book_slot, casual_response]

def create_graph():
    graph = StateGraph(AgentState)
    graph.add_node("agent", lambda s: s)
    graph.add_node("tools", ToolNode(tools))
    graph.set_entry_point("agent")
    graph.add_edge("agent", "tools")
    graph.add_conditional_edges("tools", should_continue, {"continue": "agent", "end": END})
    return graph.compile()
