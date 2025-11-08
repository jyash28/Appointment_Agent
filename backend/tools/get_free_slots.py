from langchain_core.tools import tool
from services.session_manager import initialize_slots, appointments_db

@tool
def get_free_slots(date: str, appointment_type: str = "consultation") -> str:
    """
    Returns free slots in a user-readable format.
    """
    initialize_slots(date)
    free_slots = [s for s in appointments_db[date] if s["available"]]
    if not free_slots:
        return f"Sorry, no available slots on {date}."
    slots_str = ", ".join([f"{s['start_time']}–{s['end_time']}" for s in free_slots])
    return f"Available {appointment_type} slots on {date}: {slots_str}"
