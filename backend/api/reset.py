from fastapi import APIRouter
from services.session_manager import sessions

router = APIRouter()

@router.post("/reset")
async def reset_session(session_id: str):
    if session_id in sessions:
        del sessions[session_id]
        return {"message": "Session reset successfully", "session_id": session_id}
    return {"message": "Session not found", "session_id": session_id}
