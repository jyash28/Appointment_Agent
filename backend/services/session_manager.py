appointments_db = {}
bookings_db = {}
sessions = {}

def initialize_slots(date: str):
    if date not in appointments_db:
        appointments_db[date] = [
            {"start_time": "09:00", "end_time": "09:30", "available": True},
            {"start_time": "09:30", "end_time": "10:00", "available": True},
            {"start_time": "10:00", "end_time": "10:30", "available": True},
            {"start_time": "14:00", "end_time": "14:30", "available": True},
            {"start_time": "14:30", "end_time": "15:00", "available": True},
        ]
