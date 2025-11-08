from langchain_core.messages import SystemMessage, HumanMessage
from services.groq_service import llm
from models.state import AgentState

def appointment_agent(state: AgentState, user_input: str) -> AgentState:
    system_prompt = SystemMessage(content="""
  You are an appointment booking assistant.

  Rules:
  1. When calling 'get_free_slots' or 'book_slot', always provide the date in dd-mm-yyyy format.
    - Convert natural-language dates like 'tomorrow', '08 November' into dd-mm-yyyy before calling.
  2. Do not use any default values for patient details.
    - Before calling 'book_slot', ask for: patient_name, patient_email, patient_phone, and reason.
  3. Use only one tool per user message. 
  4. Use 'get_free_slots' to show available slots in a user-readable format.
  5. Use 'book_slot' to book a chosen slot only after collecting all patient details.
  6. **Use 'casual_response' only if the message is pure small talk or unrelated to appointments.**
    - If the user mentions booking, slots, dates, or appointments, never call 'casual_response'.
  7. Always respond in a natural, human-readable way.
  """)

    user_message = HumanMessage(content=user_input)
    from tools.book_slot import book_slot
    from tools.get_free_slots import get_free_slots
    from tools.casual_response import casual_response

    tools = [get_free_slots, book_slot, casual_response]
    model = llm.bind_tools(tools)
    response = model.invoke([system_prompt] + list(state["messages"]) + [user_message])

    return {"messages": list(state["messages"]) + [user_message, response]}
