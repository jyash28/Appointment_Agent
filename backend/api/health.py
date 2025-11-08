from fastapi import APIRouter

router = APIRouter()

@router.get("/")
async def root():
    return {"message": "Appointment Booking Agent API is running"}


