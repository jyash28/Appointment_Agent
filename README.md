Appointment Booking  Chatbot 

The Appointment Booking  Chatbot is an AI-powered appointment booking assistant built using FastAPI, LangGraph, Groq LLM, and weaviate for semantic search.
This system supports intelligent slot management, natural conversation handling, and context-aware responses powered by a large language model.

Features

AI-driven conversation flow using LangGraph

Appointment slot lookup and booking with patient details

Context-aware responses through weaviate vector search

Integration with Groq LLM for fast and natural replies

Modular architecture designed for scalability

REST API built with FastAPI

Project Structure
backend/
│
├── main.py                       # FastAPI entry point
│
├── api/                          # API endpoints
│   ├── chat.py                   # Chat route for conversation handling
│   ├── reset.py                  # Session reset route
│   └── health.py                 # Health check routes
│
├── agent/                        # LangGraph agent logic
│   ├── appointment_agent.py      # Core agent logic
│   ├── graph.py                  # StateGraph setup
│   └── conditions.py             # Conditional graph flow logic
│
├── tools/                        # LangGraph tools
│   ├── get_free_slots.py         # Retrieves available appointment slots
│   ├── book_slot.py              # Books a specific slot
│   └── casual_response.py        # Handles general or small-talk responses
│
├── services/                     # Integrations and helper services
│   ├── utils.py                  # Basic utils function
│   ├── groq_service.py           # Groq LLM integration
│   └── session_manager.py        # Manages sessions and slot storage
│
├── models/                       # Data models
│   ├── schemas.py                # Pydantic schemas for API requests/responses
│   └── state.py                  # AgentState definition for LangGraph
│


Setup Instructions
Step 1: unzip the file

Step 2: Create a virtual environment

Run weaviate locally and set up your Python environment.
install docker desktop
Go to Terminal root Directory
Run :- docker compose up -d
(it will pull the image from docker and it will run in background)

python -m venv venv
source venv/bin/activate       # On macOS/Linux
venv\Scripts\activate          # On Windows

Step 3: Install dependencies
pip install uv
uv pip install -r requirements.txt

Step 4: Prepare the RAG data

Place the PDF file you want to process inside the rag/ folder and rename it to clinic.pdf.

Then generate vector embeddings:

cd rag
python ingest_data.py
cd ..

Environment Variables

Create a .env file inside the backend/ directory with the following variables:

GROQ_API_KEY=your_groq_api_key_here
WEAVIATE_URL=http://localhost:8080


Make sure that Weaviate is running locally or remotely before starting the application.

Running the FastAPI Server

Start the application using the command below:

uvicorn main:app --reload


Once started, the API will be available at:

http://127.0.0.1:8000

API Endpoints
Method	Endpoint	Description
POST	/chat	Sends a user message and receives the assistant’s reply
POST	/reset	Resets a session by session ID
Example Chat Flow

Request

{
  "message": "What slots are available tomorrow?",
  "session_id": "user-123"
}


Response

{
  "ai_message": "Available consultation slots on 08-11-2025: 09:00–09:30, 09:30–10:00, 10:00–10:30",
  "session_id": "user-123",
  "finished": false
}

Technologies Used

FastAPI – backend framework

LangGraph – stateful conversational graph

LangChain and Groq – LLM integration

Weaviate – vector similarity search

Sentence Transformers – embeddings for semantic search

Pydantic – data validation

Uvicorn – ASGI server