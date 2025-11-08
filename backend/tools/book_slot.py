from langchain_core.tools import tool
import uuid
from services.session_manager import initialize_slots, appointments_db, bookings_db

@tool
def book_slot(date: str, start_time: str, appointment_type: str, patient_name: str, patient_email: str, patient_phone: str, reason: str) -> str:
    """
    Book a slot; patient details are mandatory.
    """
    if not all([patient_name, patient_email, patient_phone, reason]):
        return "Booking failed: All patient details are required."

    initialize_slots(date)
    slot = next((s for s in appointments_db[date] if s["start_time"] == start_time), None)
    if not slot:
        return f"Slot {start_time} does not exist on {date}."
    if not slot["available"]:
        return f"Slot {start_time} on {date} is already booked."

    slot["available"] = False
    booking_id = f"APPT-{uuid.uuid4().hex[:8].upper()}"
    confirmation_code = uuid.uuid4().hex[:6].upper()
    bookings_db[booking_id] = {
        "booking_id": booking_id,
        "status": "confirmed",
        "confirmation_code": confirmation_code,
        "date": date,
        "start_time": start_time,
        "appointment_type": appointment_type,
        "patient": {"name": patient_name, "email": patient_email, "phone": patient_phone},
        "reason": reason,
    }
    return f"Successfully booked {appointment_type} on {date} at {start_time} for {patient_name}. Confirmation code: {confirmation_code}"
