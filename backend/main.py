from fastapi import FastAPI
from api import chat, reset, health

app = FastAPI(title="Appointment Booking Agent API")

# Include routers
app.include_router(chat.router)
app.include_router(reset.router)
app.include_router(health.router)
