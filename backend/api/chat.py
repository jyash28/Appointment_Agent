from fastapi import APIRouter, HTTPException
import uuid
from models.schemas import ChatRequest, ChatResponse
from services.session_manager import sessions
from agent.appointment_agent import appointment_agent
from agent.graph import create_graph
from agent.conditions import should_continue, extract_messages
from tools.book_slot import book_slot
from tools.get_free_slots import get_free_slots
from tools.casual_response import casual_response
from langgraph.prebuilt import ToolNode

router = APIRouter()

tools = [get_free_slots, book_slot, casual_response]


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        session_id = request.session_id or str(uuid.uuid4())

        if session_id not in sessions:
            sessions[session_id] = {"state": {"messages": []}, "last_index": 0, "finished": False}

        session = sessions[session_id]

        if session["finished"]:
            return ChatResponse(
                ai_message="Session has ended. Please start a new session.",
                session_id=session_id,
                finished=True,
            )

        # Run agent
        state = session["state"]
        new_state = appointment_agent(state, request.message)

        # Run tools if needed
        graph = create_graph()
        last_message = new_state["messages"][-1]

        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            tool_node = ToolNode(tools)
            tool_result_state = tool_node.invoke(new_state)
            new_state["messages"].extend(tool_result_state["messages"])

        # Update session
        session["state"] = new_state

        # Extract messages
        ai_message, tool_result, new_index = extract_messages(new_state["messages"], session["last_index"])
        session["last_index"] = new_index

        finished = should_continue(new_state) == "end"
        session["finished"] = finished

        return ChatResponse(
            ai_message=(ai_message or "") + (tool_result or ""),
            session_id=session_id,
            finished=finished,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
